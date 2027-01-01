r"""Marginal calibration and predictive-set coverage on BEAVER, for reviewer B comment 1(d).

B: "evaluate marginal calibration and predictive-set coverage on BEAVER, since calibrated joint
uncertainty is claimed as the method's primary advantage over PageRank diffusion."

The warehouse study reported recall only. This adds the calibration half, which matters more
after the BIRD/Spider finding that calibrated PageRank ties the exact MRF on recall and beats it
on marginal proper scores: if the MRF's case rests on calibrated joint uncertainty, BEAVER is
where that case has to be made, because BEAVER is where diffusion was said to tie it.

Setup follows s2_beaver.py exactly -- same 4 unary features, same cross-fit logistic, same join
graph from dw_join_keys.json, same top-K unary pool with exact enumeration over 2^K. Two things
are added: beta is chosen on the TRAIN fold by joint log-predictive rather than by recall, since
calibration is the question here; and PageRank gets Platt scaling fitted on train, so the two
arms are both probability-valued and the comparison is meaningful.

Reported over all 97 tables, with non-pool tables carrying sigmoid(unary) from the same cross-fit
model, because that is what a deployed selector would actually return. Pool containment is
reported separately, since a gold set outside the pool cannot be covered at any level.

    python scripts/ijdsa_rev_beaver_cal.py

Writes results/beaver_calibration.json.
"""
from __future__ import annotations
import json, math, os, sys
from collections import Counter
import numpy as np
import networkx as nx
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2_beaver import toks, embed            # same tokeniser and embedding cache as the study

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "paper", "2-subgraph-ijdsa", "results")
K = 15
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def ece(conf, hit, nb=10):
    conf = np.asarray(conf); hit = np.asarray(hit); e = 0.0; N = len(conf)
    ed = np.linspace(0, 1, nb + 1)
    for b in range(nb):
        m = (conf >= ed[b]) & (conf < ed[b + 1] if b < nb - 1 else conf <= ed[b + 1])
        if m.sum():
            e += m.sum() / N * abs(conf[m].mean() - hit[m].mean())
    return float(e)


def scores(conf, hit):
    c = np.clip(np.asarray(conf), 1e-9, 1 - 1e-9); h = np.asarray(hit)
    return (ece(conf, hit), float(np.mean((c - h) ** 2)),
            float(-np.mean(h * np.log(c) + (1 - h) * np.log(1 - c))))


def platt(x, y):
    xt = torch.tensor(x, dtype=torch.float64); yt = torch.tensor(y, dtype=torch.float64)
    ab = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        ab[0] = 1.0
    opt = torch.optim.Adam([ab], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(ab[0] * xt + ab[1], yt).backward()
        opt.step()
    a, b = ab.detach().numpy()
    return lambda s: 1.0 / (1.0 + np.exp(-np.clip(a * s + b, -35, 35)))


def build():
    tabs = json.load(open(os.path.join(ROOT, "data", "beaver", "dev_tables.json")))
    dwq = json.load(open(os.path.join(ROOT, "data", "beaver", "dev_dw.json")))
    jk = json.load(open(os.path.join(ROOT, "data", "beaver", "dw_join_keys.json")))
    dw = [k for k, v in tabs.items() if v["db_id"] == "dw"]
    name = {k: tabs[k]["table_name_original"] for k in dw}
    low2key = {tabs[k]["table_name_original"].lower(): k for k in dw}
    text = {k: tabs[k]["table_name_original"] + ": " + ", ".join(tabs[k]["column_names_original"])
            for k in dw}
    tok = {k: toks(text[k]) for k in dw}
    idx = {k: i for i, k in enumerate(dw)}; n = len(dw)
    G = nx.Graph(); G.add_nodes_from(range(n))
    for pair in jk:
        try:
            a, b = pair[0].split(".")[0].lower(), pair[1].split(".")[0].lower()
            if a in low2key and b in low2key and a != b:
                G.add_edge(idx[low2key[a]], idx[low2key[b]])
        except Exception:
            pass
    A = nx.to_numpy_array(G, nodelist=range(n))
    items = []
    for q in dwq:
        gold = {g.replace("dw#sep#", "") for g in q["gold_tables"]}
        gk = {low2key[g.lower()] for g in gold if g.lower() in low2key}
        if len(gk) >= 2:
            items.append((q["question"], gk))
    cache = embed([q for q, _ in items] + [text[k] for k in dw])

    def vec(s):
        v = np.array(cache[s]); return v / (np.linalg.norm(v) + 1e-9)
    TV = {k: vec(text[k]) for k in dw}
    df = Counter()
    for k in dw:
        df.update(set(tok[k]))
    idf = {w: math.log(1 + (n - d + .5) / (d + .5)) for w, d in df.items()}
    avgdl = np.mean([len(tok[k]) for k in dw])
    rows, ys, qof = [], [], []
    for qi, (q, gold) in enumerate(items):
        qv = vec(q); qt = toks(q); qset = set(qt)
        for k in dw:
            dc = Counter(tok[k])
            bm = sum(idf.get(w, 0) * dc[w] * 2.5 /
                     (dc[w] + 1.5 * (1 - .75 + .75 * len(tok[k]) / avgdl)) for w in qset if w in dc)
            rows.append([float(qv @ TV[k]), bm,
                         len(qset & set(toks(name[k]))) / (len(set(toks(name[k]))) + 1e-9),
                         len(qset & set(tok[k])) / (len(qt) + 1e-9)])
            ys.append(1 if k in gold else 0); qof.append(qi)
    X = np.array(rows); y = np.array(ys, float); qof = np.array(qof)
    uq = np.unique(qof); pm = np.random.RandomState(0).permutation(len(uq)); h = len(uq) // 2
    fold = {q: (0 if i in set(pm[:h]) else 1) for i, q in enumerate(uq)}
    qf = np.array([fold[q] for q in qof])
    a = np.zeros(len(y))
    for te in (0, 1):
        tr = qf != te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[qf == te] - mu) / sd
        w = np.zeros(4); b = 0.0
        for _ in range(900):
            p = 1 / (1 + np.exp(-(Xtr @ w + b))); g = p - y[tr]
            w -= 0.3 * (Xtr.T @ g / tr.sum() + 0.01 * w); b -= 0.3 * g.mean()
        a[qf == te] = Xte @ w + b
    av = {qi: a[qof == qi] for qi in uq}
    return dw, items, A, G, av, fold, n


def mrf_pool(av_q, A, beta, n):
    """Exact enumeration over the top-K unary pool. Returns (pool, marginals, joint p, bits)."""
    pool = list(np.argsort(-av_q)[:K]); pidx = {p: j for j, p in enumerate(pool)}
    sub = [(pidx[i], pidx[j]) for i in pool for j in pool if i < j and A[i, j]]
    m = len(pool); masks = np.arange(1 << m)
    bits = ((masks[:, None] >> np.arange(m)) & 1).astype(float)
    score = bits @ av_q[pool]
    for (i, j) in sub:
        score += beta * bits[:, i] * bits[:, j]
    score -= score.max(); p = np.exp(score); p /= p.sum()
    return pool, (p[:, None] * bits).sum(0), p, bits


def main():
    dw, items, A, G, av, fold, n = build()
    print(f"=== BEAVER dw: {n} tables, {G.number_of_edges()} join edges, "
          f"{len(items)} multi-table queries, pool K={K} ===")

    res = {"tables": n, "queries": len(items), "pool_K": K, "arms": {}}
    for arm in ("mrf-pool", "pagerank-platt", "independent"):
        conf, hit, rec, cov, cov_cond, contain, setsz = [], [], [], [], [], [], []
        for te in (0, 1):
            tr_q = [qi for qi in av if fold[qi] != te]
            te_q = [qi for qi in av if fold[qi] == te]

            if arm == "mrf-pool":
                best, best_lp = 0.0, -np.inf
                for b in BETAS:
                    lp = []
                    for qi in tr_q:
                        pool, _, p, bits = mrf_pool(av[qi], A, b, n)
                        gi = [j for j, t in enumerate(pool) if dw[t] in items[qi][1]]
                        if len(gi) == len(items[qi][1]):
                            tgt = sum(1 << j for j in gi)
                            lp.append(np.log(p[tgt] + 1e-300))
                    if lp and np.mean(lp) > best_lp:
                        best, best_lp = b, float(np.mean(lp))
                if te == 0:
                    print(f"    beta chosen on train by joint log-predictive: {best} "
                          f"(train joint-lp {best_lp:.3f})")
            elif arm == "pagerank-platt":
                deg = A.sum(1); P = A / (deg[:, None] + 1e-9)
                def pr(q, alpha=0.30):
                    s = 1 / (1 + np.exp(-np.clip(av[q], -35, 35))); s = s / (s.sum() + 1e-9)
                    r = s.copy()
                    for _ in range(80):
                        r = alpha * (P.T @ r) + (1 - alpha) * s
                    return np.log(r + 1e-12)
                xs = np.concatenate([pr(q) for q in tr_q])
                yy = np.concatenate([[1.0 if dw[i] in items[q][1] else 0.0 for i in range(n)]
                                     for q in tr_q])
                cal = platt(xs, yy)

            for qi in te_q:
                gold = items[qi][1]
                gb = np.array([1.0 if dw[i] in gold else 0.0 for i in range(n)])
                if arm == "mrf-pool":
                    pool, marg, p, bits = mrf_pool(av[qi], A, best, n)
                    m = 1 / (1 + np.exp(-np.clip(av[qi], -35, 35)))
                    for j, t in enumerate(pool):
                        m[t] = marg[j]
                    gi = [j for j, t in enumerate(pool) if dw[t] in gold]
                    ok = len(gi) == len(gold)
                    contain.append(1.0 if ok else 0.0)
                    order = np.argsort(-p); cum = np.cumsum(p[order])
                    kk = int(np.searchsorted(cum, 0.90) + 1)
                    setsz.append(kk)
                    inset = ok and (sum(1 << j for j in gi) in set(order[:kk].tolist()))
                    cov.append(1.0 if inset else 0.0)
                    if ok:
                        cov_cond.append(1.0 if inset else 0.0)
                elif arm == "pagerank-platt":
                    m = np.clip(cal(pr(qi)), 1e-9, 1 - 1e-9)
                else:
                    m = 1 / (1 + np.exp(-np.clip(av[qi], -35, 35)))
                conf.extend(m.tolist()); hit.extend(gb.tolist())
                sel = set(np.argsort(-m)[:len(gold)])
                rec.append(len({i for i in sel if dw[i] in gold}) / len(gold))

        e, br, ll = scores(conf, hit)
        row = dict(ece=e, brier=br, logloss=ll, recall=float(np.mean(rec)))
        if arm == "mrf-pool":
            row.update(pool_containment=float(np.mean(contain)),
                       joint_coverage=float(np.mean(cov)),
                       joint_coverage_given_containment=float(np.mean(cov_cond)),
                       pred_set_size=float(np.mean(setsz)))
        res["arms"][arm] = row
        print(f"\n  {arm}")
        for k2, v in row.items():
            print(f"    {k2:<34}{v:>9.4f}")

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "beaver_calibration.json")
    json.dump(res, open(p, "w"), indent=1)
    print(f"\n  wrote {p}")


if __name__ == "__main__":
    main()
