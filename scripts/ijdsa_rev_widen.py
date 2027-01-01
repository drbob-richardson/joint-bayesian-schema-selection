r"""M10, second half: does posterior uncertainty tell a later stage WHEN to widen?

Reviewer A's M10 asks for exactly this: "compare containment against added context when widening is
triggered by posterior uncertainty versus by a non-probabilistic trigger." Section 19 of the ledger
answered the other half of M10, downstream execution accuracy, and left this open. It needs no LLM.

The question is a budget-allocation question. Given a total table budget spread over queries, is it
better to spend it uniformly, to spend it by schema size, or to spend more of it on the queries the
posterior says it is unsure about? A rule is only interesting if it beats both of the others AT
MATCHED MEAN CONTEXT, which is what the curves below put on a common axis.

Rules, each swept over its own parameter to trace a containment-versus-context curve:

    fixed-k        top-k for every query. The non-adaptive reference.
    fraction       top-ceil(c * |V|). Adapts to SCHEMA SIZE, which is non-probabilistic and
                   available without any model, so this is the honest "non-probabilistic trigger".
    marginal-thr   every table with marginal >= theta, at least one. Adapts to the posterior.
    mass           smallest prefix in marginal order whose cumulative marginal mass >= tau times
                   the posterior expected gold-set size. Adapts to the posterior, and unlike
                   marginal-thr it is scale-free in the number of tables.
    joint-set      union of the tables appearing in the smallest set of CONFIGURATIONS carrying
                   posterior mass >= gamma. This is the object the paper's Table S1 reports, and
                   the reviewer's note that it is "only roughly even with a tuned top-k rule" is
                   the claim being checked.

Reported at matched mean context by linear interpolation along each curve, with the contrast
bootstrapped over DATABASES (the M5 convention). Both the coupled model and the fair independent
baseline are run, so the adaptive rules can be judged on the same footing as the selector.

    python scripts/ijdsa_rev_widen.py [bird|spider]

Writes results/widen_<ds>.json.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model

OUT = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "results")
K = 20


def boot_db(dbv, fn, seed=0, B=20000):
    rng = np.random.default_rng(seed)
    uniq = np.unique(dbv)
    pre = {u: np.where(dbv == u)[0] for u in uniq}
    vals = []
    for _ in range(B):
        idx = np.concatenate([pre[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        v = fn(idx)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 0.9 * B:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def interp(curve, x):
    """Containment at mean-context x, linearly interpolated along a swept curve."""
    xs = np.array([c[0] for c in curve]); ys = np.array([c[1] for c in curve])
    o = np.argsort(xs); xs, ys = xs[o], ys[o]
    if x < xs[0] or x > xs[-1]:
        return float("nan")
    return float(np.interp(x, xs, ys))


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    out, T, fold, dbs, dbi = R.load(ds)
    M = Model(out, T, dbs, dbi)
    print(f"=== M10b: uncertainty-triggered widening | {ds} ===")
    print("    LODO, coupled hierarchical MAP and the fair independent baseline\n")

    # LODO marginals and joint posteriors
    marg, joint = {}, {}
    for hd in dbs:
        tr = [i for i in range(M.n) if out[i]["db"] != hd]
        te = [i for i in range(M.n) if out[i]["db"] == hd]
        if not te:
            continue
        R.BETA_OFF[0] = False
        Pm = M.fit_map(tr, steps=250); Ps = M.laplace_samples(Pm, tr, k=K)
        R.BETA_OFF[0] = True
        Pf = M.fit_map(tr, steps=250); Psf = M.laplace_samples(Pf, tr, k=K)
        R.BETA_OFF[0] = False
        for qi in te:
            zd = torch.randn(K, 2, generator=torch.Generator().manual_seed(1000 + qi))
            pc, mc = M.predict_dist_pop(Ps, qi, zd, beta_zero=False, mean_effect=True)
            pi, mi = M.predict_dist_pop(Psf, qi, zd, beta_zero=True)
            marg[qi] = {"coupled": mc, "indep": mi}
            joint[qi] = {"coupled": pc, "indep": pi}
        print(f"      {hd}: {len(te)} queries", flush=True)

    qs = sorted(marg)
    dbv = np.array([dbi[out[qi]["db"]] for qi in qs])
    gold = {qi: out[qi]["gold"] for qi in qs}
    tbls = {qi: out[qi]["tbls"] for qi in qs}

    def evaluate(pick):
        """pick(qi, arm) -> set of tables. Returns (mean tables, containment) per query."""
        cont, size = [], []
        for qi in qs:
            s = pick(qi)
            cont.append(1.0 if gold[qi] <= s else 0.0)
            size.append(float(len(s)))
        return np.array(size), np.array(cont)

    def top_prefix(m, tb, n):
        return {tb[j] for j in np.argsort(-m)[:max(1, int(n))]}

    results = {}
    for arm in ("indep", "coupled"):
        curves = {}

        # fixed-k
        c = []
        for k in range(1, 15):
            sz, ct = evaluate(lambda qi, k=k: top_prefix(marg[qi][arm], tbls[qi], k))
            c.append((sz.mean(), ct.mean(), sz, ct))
        curves["fixed-k"] = c

        # fraction of schema
        c = []
        for frac in np.arange(0.1, 1.01, 0.05):
            sz, ct = evaluate(lambda qi, f=frac: top_prefix(
                marg[qi][arm], tbls[qi], int(np.ceil(f * len(tbls[qi])))))
            c.append((sz.mean(), ct.mean(), sz, ct))
        curves["fraction"] = c

        # marginal threshold
        c = []
        for th in np.concatenate([np.arange(0.9, 0.0, -0.05), [0.02, 0.01, 0.005]]):
            def pick(qi, th=th):
                m = marg[qi][arm]; tb = tbls[qi]
                s = {tb[j] for j in range(len(tb)) if m[j] >= th}
                return s or {tb[int(np.argmax(m))]}
            sz, ct = evaluate(pick)
            c.append((sz.mean(), ct.mean(), sz, ct))
        curves["marginal-thr"] = c

        # cumulative mass relative to the posterior expected gold size
        c = []
        for tau in np.arange(0.5, 3.01, 0.1):
            def pick(qi, tau=tau):
                m = marg[qi][arm]; tb = tbls[qi]
                o = np.argsort(-m); cum = np.cumsum(m[o])
                need = tau * m.sum()
                k = int(np.searchsorted(cum, need) + 1)
                return {tb[j] for j in o[:max(1, min(k, len(tb)))]}
            sz, ct = evaluate(pick)
            c.append((sz.mean(), ct.mean(), sz, ct))
        curves["mass"] = c

        # joint predictive set, the object Table S1 reports
        c = []
        for g in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999):
            def pick(qi, g=g):
                p = joint[qi][arm]; tb = tbls[qi]
                o = np.argsort(-p); cum = np.cumsum(p[o])
                k = int(np.searchsorted(cum, g) + 1)
                u = set()
                for cfg in o[:k]:
                    u |= {tb[b] for b in range(len(tb)) if (int(cfg) >> b) & 1}
                return u or {tb[int(np.argmax(p))]}
            sz, ct = evaluate(pick)
            c.append((sz.mean(), ct.mean(), sz, ct))
        curves["joint-set"] = c

        results[arm] = curves
        print(f"\n  --- {arm} ---")
        print(f"  {'rule':<14}" + "".join(f"{x:>9.1f}" for x in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)))
        print(f"  {'':14}" + "   containment at matched mean tables retained")
        for nm, cv in curves.items():
            row = [interp([(a, b) for a, b, _, _ in cv], x) for x in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)]
            print(f"  {nm:<14}" + "".join("      ---" if np.isnan(v) else f"{v:>9.4f}" for v in row))

        # the comparison the reviewer asked for: adaptive against non-probabilistic, matched budget
        print(f"\n  paired contrast at matched mean context, bootstrapped over databases:")
        for probe in (2.5, 3.0, 3.5):
            base = min(curves["fixed-k"], key=lambda t: abs(t[0] - probe))
            for nm in ("fraction", "marginal-thr", "mass", "joint-set"):
                cand = min(curves[nm], key=lambda t: abs(t[0] - base[0]))
                if abs(cand[0] - base[0]) > 0.25:
                    continue
                d = cand[3] - base[3]
                lo, hi = boot_db(dbv, lambda j: d[j].mean())
                v = ("RESOLVED" if np.isfinite(lo) and (lo > 0) == (hi > 0)
                     and lo != 0 and hi != 0 else "--")
                print(f"    ctx {base[0]:.2f} vs {cand[0]:.2f}  {nm:<13} - fixed-k  "
                      f"{d.mean():>+8.4f}  [{lo:+.4f}, {hi:+.4f}]  {v}")
            print()

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"widen_{ds}.json")
    json.dump({arm: {nm: [[float(a), float(b)] for a, b, _, _ in cv] for nm, cv in cs.items()}
               for arm, cs in results.items()}, open(p, "w"), indent=1)
    print(f"  wrote {p}")


if __name__ == "__main__":
    main()
