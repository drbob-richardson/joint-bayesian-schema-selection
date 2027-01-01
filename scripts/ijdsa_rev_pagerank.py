r"""Calibrated PageRank diffusion baseline, for reviewer B comment 5.

B: "Including a calibrated PageRank diffusion + logistic/Platt baseline in Tables 1-4 would
test whether exact Ising normalization over 2^|V| subsets outperforms lightweight graph
diffusion in both recall and calibration."

Fair construction, cross-fit on the same folds as every other arm:
  1. fit the INDEPENDENT model (BETA_OFF, so it estimates its own intercept) on the train fold
  2. its per-table marginals are the personalization vector, i.e. the unary relevance
  3. personalized PageRank on the deduplicated, symmetrized foreign-key graph
  4. Platt-scale the PageRank scores to probabilities, with the logistic fitted ON THE TRAIN
     FOLD and applied to the test fold, so the calibration is held out exactly like the model's
  5. the restart probability is chosen on the TRAIN fold by log-loss, never on test

Step 4 is the point. An uncentered PageRank score is not a probability, so comparing it to a
calibrated model on ECE would be meaningless; Platt scaling is the cheapest thing that makes
the comparison fair, and it is what B asked for.

Only MARGINAL metrics are defined for this arm. Diffusion gives no distribution over subsets,
so joint log-predictive, 90% set size and joint coverage do not exist for it and are omitted
rather than faked.

    python scripts/ijdsa_rev_pagerank.py [bird|spider|bird11]

Writes pagerank_<ds>.npz beside the other dumps. Honours DEDUP_EDGES and EMB.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model, marg_scores

OUTDIR = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "reviews", "runs")
ALPHAS = (0.15, 0.30, 0.50, 0.70, 0.85)


def ppr(A, v, alpha, iters=60):
    """Personalized PageRank. A symmetric adjacency, v the restart distribution."""
    deg = A.sum(1, keepdims=True)
    P = np.divide(A, np.where(deg > 0, deg, 1.0))
    x = v.copy()
    for _ in range(iters):
        x = (1 - alpha) * v + alpha * (P.T @ x)
    s = x.sum()
    return x / s if s > 0 else v


def platt(x, y):
    """Two-parameter logistic on a scalar score, fitted by Adam on the training fold."""
    xt = torch.tensor(x, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    ab = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        ab[0] = 1.0
    opt = torch.optim.Adam([ab], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        z = ab[0] * xt + ab[1]
        torch.nn.functional.binary_cross_entropy_with_logits(z, yt).backward()
        opt.step()
    a, b = ab.detach().numpy()
    return lambda s: 1.0 / (1.0 + np.exp(-np.clip(a * s + b, -35, 35)))


def scores_for(M, idxs, Pf):
    """PageRank score per table for each query, at every restart value."""
    out = {al: [] for al in ALPHAS}
    labs = []
    for qi in idxs:
        o = M.out[qi]; tbls = o["tbls"]; n = len(tbls)
        A = np.zeros((n, n))
        for (i, j) in o["edges"]:
            A[i, j] = 1.0; A[j, i] = 1.0
        theta, _, _, _, _, _, alpha_d, _ = M.unpack(Pf)
        a = (o["phi_t"] @ theta).detach().numpy() + float(alpha_d[M.dbi[o["db"]]])
        v = 1.0 / (1.0 + np.exp(-np.clip(a, -35, 35)))
        v = v / v.sum() if v.sum() > 0 else np.full(n, 1.0 / n)
        for al in ALPHAS:
            # log, because the raw stationary mass is heavily skewed and Platt is linear in it
            out[al].append(np.log(ppr(A, v, al) + 1e-12))
        labs.append(np.array([1.0 if t in o["gold"] else 0.0 for t in tbls]))
    return out, labs


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    out, T, fold, dbs, dbi = R.load(ds)
    M = Model(out, T, dbs, dbi)
    print(f"=== calibrated PageRank | {ds} | {M.n} queries | {len(dbs)} DBs "
          f"| DEDUP_EDGES={os.environ.get('DEDUP_EDGES','0')} ===")

    store = {k: [] for k in ("conf", "hit", "tdb", "db", "qrec", "qprec", "qbrier", "qll")}
    for f in (0, 1):
        tr = [i for i in range(M.n) if fold[i] != f]
        te = [i for i in range(M.n) if fold[i] == f]
        R.BETA_OFF[0] = True                      # the fair independent fit, its own intercept
        Pf = M.fit_map(tr)
        R.BETA_OFF[0] = False

        s_tr, y_tr = scores_for(M, tr, Pf)
        s_te, y_te = scores_for(M, te, Pf)
        ycat = np.concatenate(y_tr)

        best, best_ll = None, np.inf
        for al in ALPHAS:
            cal = platt(np.concatenate(s_tr[al]), ycat)
            p = np.clip(cal(np.concatenate(s_tr[al])), 1e-9, 1 - 1e-9)
            ll = -np.mean(ycat * np.log(p) + (1 - ycat) * np.log(1 - p))
            if ll < best_ll:
                best, best_ll = al, ll
        cal = platt(np.concatenate(s_tr[best]), ycat)
        print(f"    fold {f}: restart alpha chosen on train = {best} (train logloss {best_ll:.4f})")

        for qi, sc, gb in zip(te, s_te[best], y_te):
            o = M.out[qi]; tbls = o["tbls"]
            m = np.clip(cal(sc), 1e-9, 1 - 1e-9)
            store["conf"].extend(m.tolist()); store["hit"].extend(gb.tolist())
            store["tdb"].extend([M.dbi[o["db"]]] * len(m))   # per-TABLE cluster label
            sel = {tbls[i] for i in np.argsort(-m)[:len(o["gold"])]}
            store["qrec"].append(len(o["gold"] & sel) / len(o["gold"]))
            ss = {tbls[i] for i in range(len(tbls)) if m[i] >= 0.5} or {tbls[int(np.argmax(m))]}
            store["qprec"].append(len(o["gold"] & ss) / len(ss))
            store["qbrier"].append(float(np.mean((m - gb) ** 2)))
            store["qll"].append(float(-np.mean(gb * np.log(m) + (1 - gb) * np.log(1 - m))))
            store["db"].append(M.dbi[o["db"]])

    e, b, l = marg_scores(store["conf"], store["hit"])
    print(f"\n  {'arm':<24}{'ECE':>7}{'Brier':>8}{'logloss':>9}{'recall':>8}{'prec':>7}")
    print(f"  {'pagerank-platt':<24}{e:>7.3f}{b:>8.3f}{l:>9.3f}"
          f"{np.mean(store['qrec']):>8.3f}{np.mean(store['qprec']):>7.3f}")
    print("  (joint log-pred, 90% set size and joint coverage are undefined for a diffusion\n"
          "   score: it gives no distribution over subsets, so they are omitted not faked)")

    os.makedirs(OUTDIR, exist_ok=True)
    tag = f"{'_bge' if os.environ.get('EMB') == 'bge' else ''}"
    p = os.path.join(OUTDIR, f"pagerank{tag}_{ds}.npz")
    np.savez(p, **{f"pagerank-platt|{k}": np.array(store[k])
                   for k in ("db", "qrec", "qprec", "qbrier", "qll",
                             # per TABLE, so longer than the rest; needed to split a marginal
                             # proper score into calibration and sharpness
                             "conf", "hit", "tdb")})
    print(f"\n  dumped {len(store['qrec'])} queries to {p}")


if __name__ == "__main__":
    main()
