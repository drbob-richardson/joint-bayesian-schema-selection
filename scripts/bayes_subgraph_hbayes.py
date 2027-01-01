"""Full hierarchical Bayesian version (Route 2 of the BA review): a Bayesian autologistic/CRF model over
schema selections, with database-level random effects, reported via the POSTERIOR PREDICTIVE.

Model. For query q in database d, unary log-odds a_{q,t}=theta^T phi_{q,t}. The conditional (autologistic)
model over the selection x is
    p(x | Theta) ∝ exp( alpha_d sum_t x_t + sum_t a_{q,t} x_t + beta_d sum_{(s,t) in E} x_s x_t ).
Database effects are non-centered:
    alpha_d = alpha0 + sigma_a z^a_d,   beta_d = softplus(b0 + sigma_b z^b_d),   z_d ~ N(0, I).
Priors: theta ~ N(0,2^2 I); alpha0,b0 ~ N(0,3^2); sigma_a,sigma_b ~ Half-Normal(1). The likelihood of the
OBSERVED gold selection is exp(score(gold))/Z, Z summed EXACTLY over all 2^{|V|} configurations (graphs are
small). This is a genuine likelihood, so p(Theta | data) is a genuine Bayesian posterior.

Inference: MAP by Adam, then a Laplace posterior N(MAP, H^{-1}) from the autograd Hessian. The reported
quantity is the posterior predictive marginal
    m_t = E_{Theta ~ posterior} E[x_t | Theta],
the exact per-config softmax marginal averaged over Theta draws -- parameter uncertainty is integrated out,
not plugged in. A database with no training queries uses the population effect (alpha0, softplus(b0)) with the
random-effect variance folded in.
  ./.venv/bin/python scripts/bayes_subgraph_hbayes.py [bird|spider]
"""
from __future__ import annotations
import math, sys
from collections import Counter
import numpy as np
import torch

DS = sys.argv[1] if len(sys.argv) > 1 else "bird"
MODE = sys.argv[2] if len(sys.argv) > 2 else "xfit"
sys.argv = ["x", DS]
from bayes_subgraph_exact import CFG, schema, value_tokens, embed, toks  # noqa: E402
import json, os  # noqa: E402
import sqlglot  # noqa: E402
from sqlglot import exp  # noqa: E402

torch.set_default_dtype(torch.float64)
ROOT = os.path.join(os.path.dirname(__file__), "..")
NFEAT = 6


STD = None   # set by build_features: the global feature standardization it applied


def build_features():
    """Return per-query (db, gold set, phi [n x 6], tbls, edges) and a query-fold assignment."""
    samp = list(json.load(open(os.path.join(ROOT, CFG["samples"]))).values())
    dbs = sorted(set(e["db_id"] for e in samp))
    sch = {db: schema(db) for db in dbs}
    valtok = {db: value_tokens(db) for db in dbs}
    need = []
    for db in dbs:
        _, tbls, text, _, cols, _ = sch[db]
        need += list(text.values())
        for t in tbls:
            need += cols[t]
    need += [e["question"] for e in samp]
    cache = embed(need)

    def vec(s):
        v = np.array(cache[s]); return v / (np.linalg.norm(v) + 1e-9)

    items = []
    for e in samp:
        db = e["db_id"]; tbls = sch[db][1]
        if e["question"] not in cache:
            continue
        try:
            g = sqlglot.parse_one(e["gold"], dialect="sqlite")
            gold = {x.name.lower() for x in g.find_all(exp.Table)} & set(tbls)
        except Exception:
            continue
        # MIN_GOLD=1 includes single-table questions (reviewer request M7); default 2 is the
        # submitted setting, so existing runs are unchanged.
        if len(gold) >= int(os.environ.get("MIN_GOLD", "2")):
            items.append((db, e["question"], gold))

    out = []
    for (db, q, gold) in items:
        orig, tbls, text, tok, cols, edges = sch[db]
        df = Counter()
        for t in tbls:
            df.update(set(tok[t]))
        N = len(tbls); idf = {w: math.log(1 + (N - k + .5) / (k + .5)) for w, k in df.items()}
        avgdl = np.mean([len(tok[t]) for t in tbls]); qt = toks(q); qset = set(qt); qv = vec(q)
        phi = []
        for t in tbls:
            cos = float(qv @ vec(text[t]))
            dc = Counter(tok[t]); bm = sum(idf.get(w, 0) * dc[w] * 2.5 / (dc[w] + 1.5 * (1 - .75 + .75 * len(tok[t]) / avgdl)) for w in qset if w in dc)
            name_ov = len(qset & set(toks(t))) / (len(set(toks(t))) + 1e-9)
            col_ov = len(qset & set(tok[t])) / (len(qt) + 1e-9)
            mcc = max((float(qv @ vec(c)) for c in cols[t]), default=0.0)
            vm = len(qset & set(valtok[db].get(t, []))) / (len(qt) + 1e-9)
            phi.append([cos, bm, name_ov, col_ov, mcc, vm])
        out.append(dict(db=db, q=q, gold=gold, phi=np.array(phi), tbls=tbls, edges=edges))
    # standardize features globally (cheap; a fixed transform, not fit per fold)
    allphi = np.vstack([o["phi"] for o in out]); mu, sd = allphi.mean(0), allphi.std(0) + 1e-9
    for o in out:
        o["phi"] = (o["phi"] - mu) / sd
    # The transform is recorded because it is DATASET-SPECIFIC. Applying a theta fitted on one
    # dataset to another means putting both on the same scale first, and without mu and sd the
    # second dataset's features silently arrive in different units. Needed to carry a fit from the
    # small BIRD schemas to the large ones for reviewer B's Comment 1(b); harmless otherwise.
    global STD
    STD = {"mu": mu.copy(), "sd": sd.copy()}
    rng = np.random.RandomState(0)
    uq = np.arange(len(out)); perm = rng.permutation(len(uq)); half = len(uq) // 2
    fold = {i: (0 if i in set(perm[:half]) else 1) for i in range(len(out))}
    return out, sch, fold


def db_tensors(out):
    """Per-DB shared config tensors (bits, Nsel, ec) keyed by db."""
    T = {}
    for o in out:
        db = o["db"]
        if db in T:
            continue
        tbls, edges = o["tbls"], o["edges"]; nn = len(tbls)
        masks = np.arange(1 << nn); bits = ((masks[:, None] >> np.arange(nn)) & 1).astype(float)
        ec = np.zeros(len(masks))
        for (i, j) in edges:
            ec += bits[:, i] * bits[:, j]
        T[db] = dict(bits=torch.tensor(bits), Nsel=torch.tensor(bits.sum(1)), ec=torch.tensor(ec), n=nn)
    return T


def main():
    out, sch, fold = build_features()
    n = len(out)
    dbs = sorted(set(o["db"] for o in out)); dbi = {d: i for i, d in enumerate(dbs)}
    T = db_tensors(out)
    for o in out:
        o["phi_t"] = torch.tensor(o["phi"])
        gm = 0
        for t in o["gold"]:
            gm |= (1 << o["tbls"].index(t))
        o["gidx"] = gm
    print(f"=== Hierarchical Bayesian autologistic model ({DS.upper()}, {n} queries, {len(dbs)} DBs) ===")

    def unpack(P):
        theta = P[:NFEAT]
        alpha0, b0, lsa, lsb = P[NFEAT], P[NFEAT + 1], P[NFEAT + 2], P[NFEAT + 3]
        z = P[NFEAT + 4:].reshape(len(dbs), 2)
        sa, sb = torch.exp(lsa), torch.exp(lsb)
        alpha_d = alpha0 + sa * z[:, 0]
        beta_d = torch.nn.functional.softplus(b0 + sb * z[:, 1])
        return theta, alpha0, b0, sa, sb, z, alpha_d, beta_d

    def neg_log_joint(P, train_idx):
        theta, alpha0, b0, sa, sb, z, alpha_d, beta_d = unpack(P)
        ll = 0.0
        # group training queries by db
        by = {}
        for i in train_idx:
            by.setdefault(out[i]["db"], []).append(i)
        for db, idxs in by.items():
            t = T[db]; di = dbi[db]
            phi = torch.stack([out[i]["phi_t"] for i in idxs])         # (Q, n, 6)
            a = phi @ theta                                            # (Q, n)
            score = alpha_d[di] * t["Nsel"][None, :] + a @ t["bits"].T + beta_d[di] * t["ec"][None, :]  # (Q, 2^n)
            logZ = torch.logsumexp(score, dim=1)
            gidx = torch.tensor([out[i]["gidx"] for i in idxs])
            sg = score.gather(1, gidx[:, None]).squeeze(1)
            ll = ll + (sg - logZ).sum()
        # priors (PR scales all prior standard deviations for the sensitivity check; default 1)
        PR2 = float(os.environ.get("HB_PRIOR", "1.0")) ** 2
        lp = -(theta ** 2).sum() / (2 * 4.0 * PR2) - (alpha0 ** 2) / (2 * 9.0 * PR2) - (b0 ** 2) / (2 * 9.0 * PR2)
        lp = lp - (sa ** 2) / (2 * PR2) - (sb ** 2) / (2 * PR2) + torch.log(sa) + torch.log(sb)  # half-normal on sigma
        lp = lp - (z ** 2).sum() / 2.0
        return -(ll + lp)

    def fit_map(train_idx, steps=300):
        P = torch.zeros(NFEAT + 4 + 2 * len(dbs), requires_grad=True)
        with torch.no_grad():
            P[NFEAT + 2] = -0.5; P[NFEAT + 3] = -0.5   # init log-sigma
        opt = torch.optim.Adam([P], lr=0.05)
        for _ in range(steps):
            opt.zero_grad(); loss = neg_log_joint(P, train_idx); loss.backward(); opt.step()
        return P.detach()

    def marg_pred(P_samples, qi):
        """Posterior-predictive marginal for query qi, averaging exact marginals over Theta draws."""
        o = out[qi]; t = T[o["db"]]; di = dbi[o["db"]]
        acc = torch.zeros(t["n"])
        for P in P_samples:
            theta, alpha0, b0, sa, sb, z, alpha_d, beta_d = unpack(P)
            a = o["phi_t"] @ theta
            score = alpha_d[di] * t["Nsel"] + t["bits"] @ a + beta_d[di] * t["ec"]
            p = torch.softmax(score, dim=0)
            acc = acc + (p[:, None] * t["bits"]).sum(0)
        return (acc / len(P_samples)).numpy()

    def laplace_samples(P, train_idx, k=30):
        P = P.clone().requires_grad_(True)
        g = torch.autograd.grad(neg_log_joint(P, train_idx), P, create_graph=True)[0]
        H = torch.zeros(len(P), len(P))
        for i in range(len(P)):
            H[i] = torch.autograd.grad(g[i], P, retain_graph=True)[0]
        H = 0.5 * (H + H.T) + 1e-4 * torch.eye(len(P))
        cov = torch.linalg.inv(H)
        L = torch.linalg.cholesky((cov + cov.T) / 2 + 1e-8 * torch.eye(len(P)))
        rng = torch.Generator().manual_seed(0)
        return [P.detach() + L @ torch.randn(len(P), generator=rng) for _ in range(k)]

    def ece(conf, hit, nb=10):
        conf = np.asarray(conf); hit = np.asarray(hit); e = 0.0; N = len(conf); ed = np.linspace(0, 1, nb + 1)
        for b in range(nb):
            m = (conf >= ed[b]) & (conf < ed[b + 1] if b < nb - 1 else conf <= ed[b + 1])
            if m.sum():
                e += m.sum() / N * abs(conf[m].mean() - hit[m].mean())
        return e

    def bridges_of(P, qi):
        o = out[qi]; theta = unpack(P)[0]; a = (o["phi_t"] @ theta).detach().numpy()
        order = np.argsort(-a); rank = {t: r for r, t in enumerate(order)}
        return [o["tbls"][t] for t in range(len(o["tbls"]))
                if o["tbls"][t] in o["gold"] and a[t] < 0 and rank[t] >= len(o["gold"])]

    def marg_pred_pop(P_samples, qi, zrng, beta_zero=False, mean_effect=False):
        """Unseen-DB prediction. mean_effect: plug in the population mean effect (z=0). Otherwise draw the
        database random effect from its prior N(0,1) (full population posterior predictive)."""
        o = out[qi]; t = T[o["db"]]; acc = torch.zeros(t["n"])
        for P in P_samples:
            theta, alpha0, b0, sa, sb, z, alpha_d, beta_d = unpack(P)
            za, zb = (torch.zeros(()), torch.zeros(())) if mean_effect else torch.randn(2, generator=zrng)
            alpha = alpha0 + sa * za
            beta = torch.zeros(()) if beta_zero else torch.nn.functional.softplus(b0 + sb * zb)
            a = o["phi_t"] @ theta
            score = alpha * t["Nsel"] + t["bits"] @ a + beta * t["ec"]
            acc = acc + (torch.softmax(score, 0)[:, None] * t["bits"]).sum(0)
        return (acc / len(P_samples)).numpy()

    def predict_dist(P_samples, qi, beta_zero=False):
        """Posterior-predictive distribution over the 2^n configurations, and its marginals.
        beta_zero forces the coupling to zero (the independent model on the same fitted field)."""
        o = out[qi]; t = T[o["db"]]; di = dbi[o["db"]]; pacc = torch.zeros(len(t["Nsel"]))
        for P in P_samples:
            theta, alpha0, b0, sa, sb, z, alpha_d, beta_d = unpack(P)
            a = o["phi_t"] @ theta; bd = torch.zeros(()) if beta_zero else beta_d[di]
            score = alpha_d[di] * t["Nsel"] + t["bits"] @ a + bd * t["ec"]
            pacc = pacc + torch.softmax(score, dim=0)
        pavg = (pacc / len(P_samples)); marg = (pavg[:, None] * t["bits"]).sum(0)
        return pavg.numpy(), marg.numpy()

    if MODE != "lodo":
        # cross-fit by query fold: fit on other fold, posterior-predict this fold. Report the independent
        # model (beta=0, same fitted field) and the full hierarchical-Bayes posterior predictive, so the
        # marginal proper scores and the joint metrics are on one consistent cross-fit protocol.
        K = int(os.environ.get("HB_K", "25"))
        acc = {m: {"conf": [], "hit": [], "brier": [], "rec": [], "prec": [], "lp": [], "map": [], "ham": [],
                   "setsize": [], "cov": [], "bh": 0, "bt": 0}
               for m in ("independent", "plugin", "predictive")}
        for te in (0, 1):
            tr = [i for i in range(n) if fold[i] != te]
            Pmap = fit_map(tr); Ps = laplace_samples(Pmap, tr, k=K)
            for qi in range(n):
                if fold[qi] != te:
                    continue
                o = out[qi]; tbls = o["tbls"]; gb = np.array([1.0 if t in o["gold"] else 0.0 for t in tbls])
                brs = bridges_of(Pmap, qi)
                for name, bz, samples in (("independent", True, Ps), ("plugin", False, [Pmap]), ("predictive", False, Ps)):
                    d = acc[name]; pavg, m = predict_dist(samples, qi, beta_zero=bz)
                    d["conf"].extend(m.tolist()); d["hit"].extend(gb.tolist()); d["brier"].extend(((m - gb) ** 2).tolist())
                    sel = {tbls[i] for i in np.argsort(-m)[:len(o["gold"])]}
                    d["rec"].append(len(o["gold"] & sel) / len(o["gold"]))
                    setsel = {tbls[i] for i in range(len(tbls)) if m[i] >= 0.5} or {tbls[int(np.argmax(m))]}
                    d["prec"].append(len(o["gold"] & setsel) / len(setsel))
                    d["lp"].append(np.log(pavg[o["gidx"]] + 1e-300))
                    d["map"].append(1.0 if int(np.argmax(pavg)) == o["gidx"] else 0.0)
                    d["ham"].append(float(np.sum(m * (1 - gb) + (1 - m) * gb)))
                    order = np.argsort(-pavg); cum = np.cumsum(pavg[order]); ksz = int(np.searchsorted(cum, 0.90) + 1)
                    d["setsize"].append(ksz); d["cov"].append(1.0 if o["gidx"] in order[:ksz] else 0.0)
                    for tb in brs:
                        d["bt"] += 1; d["bh"] += (tb in sel)
        print(f"=== cross-fit hierarchical Bayes (K={K} draws): independent (beta=0), hierarchical MAP, full predictive ===")
        for name in ("independent", "plugin", "predictive"):
            d = acc[name]; cc = np.clip(np.array(d["conf"]), 1e-9, 1 - 1e-9); hh = np.array(d["hit"])
            nll = -np.mean(hh * np.log(cc) + (1 - hh) * np.log(1 - cc))
            print(f"  [{name:<11}] marginal: ECE {ece(d['conf'], d['hit']):.3f}  Brier {np.mean(d['brier']):.3f}  "
                  f"log {nll:.3f}  recall {np.mean(d['rec']):.3f}  bridge {d['bh']/max(d['bt'],1):.1%}")
            print(f"  {'':<14}joint   : log-pred {np.mean(d['lp']):.3f}  MAP-acc {np.mean(d['map']):.1%}  "
                  f"E[Hamming] {np.mean(d['ham']):.3f}  90%-set {np.mean(d['setsize']):.1f}  coverage {np.mean(d['cov']):.2f}")
        return

    # ---- true LEAVE-ONE-DATABASE-OUT: theta and field both fit on OTHER databases ----------------
    zrng = torch.Generator().manual_seed(0)
    cond = {"independent (b=0)": ([], [], [0, 0]), "unseen DB (mean effect)": ([], [], [0, 0]),
            "unseen DB (full predictive)": ([], [], [0, 0])}
    recs = {k: [] for k in cond}
    for hd in dbs:
        tr = [i for i in range(n) if out[i]["db"] != hd]
        te = [i for i in range(n) if out[i]["db"] == hd]
        Pmap = fit_map(tr, steps=250); Ps = laplace_samples(Pmap, tr, k=20)
        for qi in te:
            o = out[qi]; tbls = o["tbls"]; hitv = [1.0 if t in o["gold"] else 0.0 for t in tbls]
            brs = bridges_of(Pmap, qi)
            for name, mm in [("independent (b=0)", marg_pred_pop(Ps, qi, zrng, beta_zero=True)),
                             ("unseen DB (mean effect)", marg_pred_pop(Ps, qi, zrng, mean_effect=True)),
                             ("unseen DB (full predictive)", marg_pred_pop(Ps, qi, zrng, beta_zero=False))]:
                c, h, b = cond[name]; c.extend(mm.tolist()); h.extend(hitv)
                sel = {tbls[i] for i in np.argsort(-mm)[:len(o["gold"])]}
                recs[name].append(len(o["gold"] & sel) / len(o["gold"]))
                for tb in brs:
                    b[1] += 1; b[0] += (tb in sel)
    print(f"  true leave-one-database-out ({len(dbs)} held-out DBs; theta + field both trained on other DBs):")
    print(f"  {'condition':<26}{'ECE':>8}{'Brier':>8}{'log':>8}{'recall@|g|':>12}{'bridge-rec':>12}")
    for name in cond:
        c, h, b = cond[name]
        cc = np.clip(np.array(c), 1e-9, 1 - 1e-9); hh = np.array(h)
        brier = float(np.mean((cc - hh) ** 2))
        logsc = float(-np.mean(hh * np.log(cc) + (1 - hh) * np.log(1 - cc)))
        print(f"  {name:<26}{ece(c, h):>8.3f}{brier:>8.3f}{logsc:>8.3f}{np.mean(recs[name]):>12.3f}{b[0]/max(b[1],1):>12.1%}")
    print("  (unseen DB uses the population random effect; independent is the same fit with beta forced to 0.)")


if __name__ == "__main__":
    main()
