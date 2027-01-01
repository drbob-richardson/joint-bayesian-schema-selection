r"""Database-clustered intervals on the Laplace-vs-NUTS predictive contrasts (reviewer B, comment 3).

ijdsa_rev_nuts_pred.py reports the eight-fold LODO predictive under three draw sets, but it
stores only means and sds over queries. The verdicts everywhere else in this revision use a
DATABASE-CLUSTERED bootstrap, and a paired per-query sd is weaker than that convention: the
per-query contrasts within a held-out database share one posterior draw set, so they are not
independent and the per-query sd understates the uncertainty.

This script does not resample. It reloads the cached NUTS draws from results/nuts_draws_<ds>.npz
and redoes only the (cheap) prediction loop, keeping the per-query vectors and their database
labels, then bootstraps the paired contrasts over databases exactly as ijdsa_rev_analyse.boot
does. fit_map is deterministic (zero init, Adam, no sampling) and the Laplace and zd generators
are seeded, so the arm means printed here must reproduce nuts_predictive_<ds>.json to the digit.
That reproduction is the check that the rescore is faithful; it is asserted, not eyeballed.

    python scripts/ijdsa_rev_nuts_cluster.py [bird|spider]

Writes results/nuts_predictive_<ds>_clustered.json.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
import ijdsa_rev_runs as RUNS
from ijdsa_rev_model import Model
from ijdsa_rev_nuts_pred import hessian, KSMALL, KBIG, OUT

B = 20000
ARMS = ("laplace-20", "laplace-200", "nuts-200")
MODES = ("plugin-mean", "predictive")
KEYS = ("qrec", "qbrier", "qll", "qlp", "qcov", "qprec", "qsz")


def boot(db, fn, seed=0):
    """Database-clustered bootstrap, same convention as ijdsa_rev_analyse.boot."""
    rng = np.random.RandomState(seed)
    uq = np.unique(db)
    idx = {d: np.where(db == d)[0] for d in uq}
    o = np.empty(B)
    for b in range(B):
        o[b] = fn(np.concatenate([idx[d] for d in rng.choice(uq, len(uq), True)]))
    v = o[np.isfinite(o)]
    if len(v) < 0.90 * B:
        return np.nan, np.nan, len(v) / B
    lo, hi = np.percentile(v, [2.5, 97.5])
    return lo, hi, len(v) / B


def verdict(lo, hi, fv=1.0):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"unresolvable({fv:.0%})"
    return "RESOLVED" if (lo > 0 or hi < 0) else "  --    "


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    cache = os.path.join(OUT, f"nuts_draws_{ds}.npz")
    if not os.path.exists(cache):
        sys.exit(f"no draw cache at {cache}; run ijdsa_rev_nuts_pred.py first")
    Z = np.load(cache)
    held_list = list(Z.files)

    out, T, fold, dbs, dbi = R.load(ds)
    M = Model(out, T, dbs, dbi)
    pdim = M.nfeat + 4 + 2 * len(dbs)

    acc = {(a, m): {k: [] for k in RUNS.QK} for a in ARMS for m in MODES}
    print(f"=== clustered intervals on the Laplace-vs-NUTS predictive | {ds} ===")
    print(f"    {len(held_list)} cached folds, bootstrap B={B} over held-out databases\n")

    for held in held_list:
        tr = [i for i in range(M.n) if out[i]["db"] != held]
        te = [i for i in range(M.n) if out[i]["db"] == held]
        MAP = M.fit_map(tr, steps=250)
        cov = torch.linalg.inv(hessian(M, MAP, tr, pdim))
        L = torch.linalg.cholesky((cov + cov.T) / 2 + 1e-8 * torch.eye(pdim))

        rng = torch.Generator().manual_seed(0)
        lap = [MAP + L @ torch.randn(pdim, generator=rng) for _ in range(KBIG)]

        arr = Z[held]
        flat = arr.reshape(-1, pdim)
        idx = np.linspace(0, len(flat) - 1, KBIG).astype(int)
        nuts = [MAP + L @ torch.as_tensor(flat[i], dtype=MAP.dtype) for i in idx]

        sets = {"laplace-20": lap[:KSMALL], "laplace-200": lap, "nuts-200": nuts}
        R.BETA_OFF[0] = False
        for qi in te:
            zd = torch.randn(KBIG, 2, generator=torch.Generator().manual_seed(1000 + qi))
            for a, smp in sets.items():
                for mo in MODES:
                    pavg, m = M.predict_dist_pop(smp, qi, zd, beta_zero=False,
                                                 mean_effect=(mo == "plugin-mean"))
                    RUNS.qmetrics(M, qi, pavg, m, acc[(a, mo)], dbi[out[qi]["db"]])
        print(f"  rescored {held:<26} {len(te)} queries", flush=True)

    # Faithfulness check: the rescore must reproduce the stored arm means exactly.
    ref = json.load(open(os.path.join(OUT, f"nuts_predictive_{ds}.json")))
    bad = []
    for mo in MODES:
        for a in ARMS:
            for k in ("qrec", "qbrier", "qll", "qlp", "qcov"):
                got = float(np.mean(acc[(a, mo)][k]))
                want = ref["arms"][f"{mo}|{a}"][k]
                if abs(got - want) > 1e-9:
                    bad.append(f"{mo}|{a}|{k}: rescore {got:.10f} vs stored {want:.10f}")
    if bad:
        print("\n  RESCORE DOES NOT MATCH THE STORED RUN -- not reporting intervals:")
        for b in bad:
            print("   ", b)
        sys.exit(1)
    print(f"\n  rescore reproduces nuts_predictive_{ds}.json to 1e-9 on all "
          f"{len(ARMS) * len(MODES) * 5} arm/metric cells\n")

    db = np.asarray(acc[(ARMS[0], MODES[0])]["db"])
    ndb = len(np.unique(db))
    print(f"  paired contrasts, database-clustered 95% interval over {ndb} databases")
    print(f"  {'contrast':<44} {'metric':<8} {'mean':>9} {'lo':>9} {'hi':>9}  verdict")
    rows = []
    for mo in MODES:
        for lo_a, hi_a in (("laplace-20", "laplace-200"), ("laplace-200", "nuts-200")):
            for k in ("qrec", "qbrier", "qll", "qlp", "qcov"):
                d = np.asarray(acc[(hi_a, mo)][k], float) - np.asarray(acc[(lo_a, mo)][k], float)
                lo, hi, fv = boot(db, lambda j: d[j].mean())
                name = f"{mo} {hi_a} - {lo_a}"
                print(f"  {name:<44} {k:<8} {d.mean():+9.4f} {lo:+9.4f} {hi:+9.4f}  "
                      f"{verdict(lo, hi, fv)}")
                rows.append(dict(mode=mo, contrast=f"{hi_a}-{lo_a}", metric=k,
                                 mean=float(d.mean()), lo=float(lo), hi=float(hi),
                                 frac_valid=float(fv),
                                 resolved=bool(np.isfinite(lo) and (lo > 0 or hi < 0))))
            print()

    # The arm comparison the paper's ordering rests on: predictive vs plugin-mean, per draw set.
    print("  arm ordering within a draw set (predictive - plugin-mean), same clustering")
    for a in ARMS:
        for k in ("qbrier", "qll", "qlp", "qrec"):
            d = np.asarray(acc[(a, "predictive")][k], float) - \
                np.asarray(acc[(a, "plugin-mean")][k], float)
            lo, hi, fv = boot(db, lambda j: d[j].mean())
            print(f"  {a:<44} {k:<8} {d.mean():+9.4f} {lo:+9.4f} {hi:+9.4f}  "
                  f"{verdict(lo, hi, fv)}")
            rows.append(dict(mode="predictive-minus-plugin", contrast=a, metric=k,
                             mean=float(d.mean()), lo=float(lo), hi=float(hi),
                             frac_valid=float(fv),
                             resolved=bool(np.isfinite(lo) and (lo > 0 or hi < 0))))
        print()

    p = os.path.join(OUT, f"nuts_predictive_{ds}_clustered.json")
    json.dump(dict(dataset=ds, B=B, n_databases=int(ndb), folds=held_list, rows=rows),
              open(p, "w"), indent=1)
    print(f"  wrote {p}")


if __name__ == "__main__":
    main()
