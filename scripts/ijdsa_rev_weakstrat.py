r"""Weakly-signalled stratification with DATABASE-clustered intervals (reviewer M5).

Analysis 3 of the manuscript splits containment gains by whether a query contains a
weakly-signalled required table. The submitted version resampled QUERIES, so the
intervals ignored within-database correlation, and the reviewer asked for the same
database-clustered treatment applied to the schema-size strata. This script supplies it.

The setup matches the paragraph exactly: development samples, logistic scores fitted by
query fold (that is what build() returns), coupling chosen on the other databases, and
containment measured at fixed budgets k = 2..5.

Two things are reported per stratum that the query bootstrap could not give:

  DBs   how many databases actually contribute queries to the stratum, which is the real
        sample size once the intervals respect clustering
  95%   percentile interval from BOOT draws resampling DATABASES with replacement, the
        enforced convention in ijdsa_rev_analyse.py

A database-clustered interval on 8 BIRD or 20 Spider databases is wide by construction.
That is the honest width, not a defect of the estimator, and it is the point of the
reviewer's comment.

  ./.venv/bin/python scripts/ijdsa_rev_weakstrat.py [bird|spider]
"""
from __future__ import annotations
import os
import sys
import numpy as np

DS = sys.argv[1] if len(sys.argv) > 1 else "bird"
sys.argv = ["x", DS]
from bayes_subgraph_exact import build, marginals, pick_beta, bridge_flags  # noqa: E402

BUDGETS = (2, 3, 4, 5)
BOOT = int(os.environ.get("BOOT", "20000"))
SEED = int(os.environ.get("SEED", "20261231"))


def clustered_ci(gain, dbv, dbs, rng):
    """Percentile interval resampling whole databases with replacement."""
    by = {d: np.flatnonzero(dbv == d) for d in dbs}
    keep = [d for d in dbs if len(by[d])]
    if not keep:
        return float("nan"), float("nan")
    draws = np.empty(BOOT)
    for b in range(BOOT):
        pick = rng.choice(len(keep), size=len(keep), replace=True)
        idx = np.concatenate([by[keep[j]] for j in pick])
        draws[b] = gain[idx].mean()
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main():
    items, sch, a_by, cos_by, foldq = build()
    dbs = sorted({db for db, _, _ in items})
    print(f"=== Weakly-signalled stratification, database-clustered intervals "
          f"({DS.upper()}, {len(items)} queries, {len(dbs)} DBs) ===")
    print(f"    {BOOT} bootstrap draws, databases resampled with replacement, seed {SEED}\n")

    beta_for = {}
    for d in dbs:
        train = [i for i, (db, _, _) in enumerate(items) if db != d]
        beta_for[d] = pick_beta(items, sch, a_by, train)

    n = len(items)
    dbv = np.array([dbs.index(items[qi][0]) for qi in range(n)])
    weak = np.array([len(bridge_flags(items, sch, a_by, qi)) > 0 for qi in range(n)])

    cont = {(arm, k): np.zeros(n, dtype=float)
            for arm in ("coupled", "independent") for k in BUDGETS}
    for qi, (db, q, gold) in enumerate(items):
        for arm, beta in (("coupled", beta_for[db]), ("independent", 0.0)):
            m = marginals(db, sch, a_by, qi, beta)
            order = sorted(m, key=lambda t: -m[t])
            for k in BUDGETS:
                cont[(arm, k)][qi] = float(set(gold) <= set(order[:k]))

    rng = np.random.default_rng(SEED)
    print(f"  {'stratum':<26}{'DBs':>5}{'n':>6}   "
          + "".join(f"{'k=%d' % k:>30}" for k in BUDGETS))
    for lab, mask in (("weakly signalled table", weak), ("none", ~weak)):
        ndb = len(set(dbv[mask].tolist()))
        row = f"  {lab:<26}{ndb:>5}{int(mask.sum()):>6}   "
        for k in BUDGETS:
            g = cont[("coupled", k)] - cont[("independent", k)]
            gm = g[mask].mean()
            lo, hi = clustered_ci(g[mask], dbv[mask], sorted(set(dbv[mask].tolist())), rng)
            flag = ("*" if np.isfinite(lo) and (lo > 0) == (hi > 0)
                    and lo != 0.0 and hi != 0.0 else " ")
            row += f"{gm:>+9.4f} [{lo:+.4f},{hi:+.4f}]{flag}"
        print(row)

    print("\n  * marks a 95% database-clustered interval that excludes zero.")
    print("  Query-resampled intervals for the same point estimates are in the manuscript's")
    print("  submitted version; the point estimates do not change, only the widths.")


if __name__ == "__main__":
    main()
