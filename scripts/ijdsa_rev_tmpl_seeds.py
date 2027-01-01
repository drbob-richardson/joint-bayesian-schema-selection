r"""How much does the gold-set-grouped split (B-2) depend on the draw of the split?

Section 11 of the ledger calls the grouped split the most damaging result in the revision, and
the revision's recommended message shift leans on it. It was computed from ONE grouped split,
and until 29 Dec 2026 `grouped_fold` seeded its per-database permutation from `abs(hash(db))`,
which Python randomizes per process. So the committed `tmpl_<ds>.npz` is one arbitrary draw that
cannot even be reproduced, and nothing in the ledger says how far the result moves across draws.

This runs the grouped cross-fit over many seeds and reports, for each contrast, the spread of the
point estimate and how often it resolves. A finding that only appears in some draws of a random
split is not a finding.

    python scripts/ijdsa_rev_tmpl_seeds.py <bird|spider> [n_seeds]

Writes results/tmpl_seeds_<ds>.json. Dumps go to a scratch directory, so the committed
tmpl_<ds>.npz is left alone.
"""
from __future__ import annotations
import json, os, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
import ijdsa_rev_runs as RUNS
from ijdsa_rev_model import Model

OUT = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "results")
B = 20000
BASE = "refit-full"
ARMS = ("independent-asfit", "plugin", "predictive")
METRICS = (("recall@|gold|", "qrec", False), ("joint log-pred", "qlp", False),
           ("marginal Brier", "qbrier", True), ("marginal logloss", "qll", True),
           ("precision(m>.5)", "qprec", False), ("90% set size", "qsz", True),
           ("coverage", "qcov", False))


def boot(db, d, seed=0):
    rng = np.random.RandomState(seed)
    uq = np.unique(db)
    idx = {x: np.where(db == x)[0] for x in uq}
    o = np.empty(B)
    for b in range(B):
        j = np.concatenate([idx[x] for x in rng.choice(uq, len(uq), True)])
        o[b] = d[j].mean()
    v = o[np.isfinite(o)]
    if len(v) < 0.90 * B:
        return np.nan, np.nan
    return tuple(np.percentile(v, [2.5, 97.5]))


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    nseed = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    out, T, fold0, dbs, dbi = R.load(ds)
    M = Model(out, T, dbs, dbi)

    print(f"=== grouped-split stability | {ds} | {nseed} draws of the split ===")
    print("    the committed tmpl dump is ONE such draw, and was drawn with a per-process "
          "randomized seed\n")

    rows = {}
    tmp = tempfile.mkdtemp(prefix="tmplseed_")
    for s in range(nseed):
        f = RUNS.grouped_fold(out, seed=s)
        dump = os.path.join(tmp, f"tmpl_{ds}_{s}.npz")
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            RUNS.run_xfit(M, f, dbi, dump)
        z = np.load(dump)
        db = z[f"{BASE}|db"]
        for arm in ARMS:
            for lab, k, lower in METRICS:
                a, b = z[f"{arm}|{k}"], z[f"{BASE}|{k}"]
                d = (b - a) if lower else (a - b)
                lo, hi = boot(db, d)
                rows.setdefault((arm, lab), []).append(
                    (float(d.mean()), float(lo), float(hi)))
        os.remove(dump)
        print(f"  seed {s:>2} done", flush=True)

    print(f"\n  {'arm':<19}{'metric':<17}{'mean diff':>11}{'min':>10}{'max':>10}"
          f"{'resolved':>10}{'  sign flips':>13}")
    rep = []
    for (arm, lab), v in rows.items():
        m = np.array([x[0] for x in v])
        res = [(np.isfinite(x[1]) and (x[1] > 0 or x[2] < 0)) for x in v]
        nres_pos = sum(1 for x in v if np.isfinite(x[1]) and x[1] > 0)
        nres_neg = sum(1 for x in v if np.isfinite(x[1]) and x[2] < 0)
        flips = (m > 0).any() and (m < 0).any()
        print(f"  {arm:<19}{lab:<17}{m.mean():>+11.4f}{m.min():>+10.4f}{m.max():>+10.4f}"
              f"{sum(res):>7}/{len(v):<2}{'  YES' if flips else '  no':>13}")
        rep.append(dict(arm=arm, metric=lab, mean=float(m.mean()), min=float(m.min()),
                        max=float(m.max()), sd=float(m.std()), n=len(v),
                        n_resolved=int(sum(res)), n_resolved_favour=int(nres_pos),
                        n_resolved_against=int(nres_neg), sign_flips=bool(flips)))

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"tmpl_seeds_{ds}.json")
    json.dump(dict(dataset=ds, n_seeds=nseed, base=BASE, rows=rep), open(p, "w"), indent=1)
    print(f"\n  wrote {p}")
    print("\n  'resolved' counts draws whose clustered 95% interval excludes zero, in EITHER\n"
          "  direction. n_resolved_favour and n_resolved_against split them in the JSON.")


if __name__ == "__main__":
    main()
