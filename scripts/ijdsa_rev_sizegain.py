r"""The seven-table threshold, re-measured in the quantity the claim is actually about.

THE CLAIM UNDER TEST. The abstract said the graph's benefit "grows with schema size, turning
positive at about seven tables", and \S\ref{exp:contain} supports it with a stratified table of the
CONTAINMENT GAIN AT A FIXED BUDGET k=3 under LODO: negative below seven tables, positive and
excluding zero above. Spider is reported flat at zero across its whole range, explained as "that
range does not reach the threshold".

WHY IT HAS TO BE RE-MEASURED. Two reasons, and they point the same way.

  (1) The stratified table was computed on the DEV splits: 639 BIRD queries over 8 databases and
      459 Spider queries over 20. Schema size is a DATABASE-level covariate, so a size stratum
      holds only as many independent clusters as it holds databases. Below seven tables BIRD dev
      has essentially one. An interval resting on one cluster is not an interval.

  (2) The explanation offered for Spider's null is that Spider never reaches the threshold. At 159
      databases Spider reaches fourteen tables with 37 databases at seven or more, so the
      explanation is now testable rather than merely consistent.

The companion `size` command in ijdsa_rev_analyse.py tests a DIFFERENT quantity, the recall
contrast at top-|R|. That is not what the threshold claim is about, so a null there does not settle
it. This script tests containment at a fixed budget, which is.

HOW. Nothing is refitted. Every dump already stores the per-table marginal (`conf`), whether the
table is gold (`hit`) and the schema size (`cv|ntbl`), and the per-table arrays are laid out query
by query, so segmenting them by cumsum(ntbl) recovers each query's own marginals exactly. Top-k
containment is then read off directly, for any arm, at any scale. Verified on load: the per-query
hit count must equal `cv|ngold`, which fails loudly if the layout assumption is ever wrong.

Ties in the marginal are broken by table order with a stable sort, the same rule for every arm, so
a tie cannot favour one of them.

    ./.venv/bin/python scripts/ijdsa_rev_sizegain.py ddl_lodo spider_full bird_full
"""
from __future__ import annotations
import os
import sys

import numpy as np

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "paper", "2-subgraph-ijdsa", "reviews", "runs")
B = 20000
# The strata of the submitted table, kept exactly so the two can be read side by side.
STRATA = (("<= 4", lambda n: n <= 4), ("5-6", lambda n: (n >= 5) & (n <= 6)),
          ("7-9", lambda n: (n >= 7) & (n <= 9)), (">= 10", lambda n: n >= 10))
BASE = {"ddl_lodo": "independent-refit", "ddl": "refit-full", "ddl_grp": "refit-full",
        "unary_ddl_lodo": "independent-refit", "unary_ddl": "refit-full"}
ARM = {"ddl_lodo": "plugin-mean", "ddl": "plugin", "ddl_grp": "plugin",
       "unary_ddl_lodo": "plugin-mean", "unary_ddl": "plugin"}


def contained(conf, hit, ntbl, k):
    """Per query: does the top-k ranking by marginal retain the WHOLE gold set?

    A query missing one gold table cannot be answered, so this is pass/fail, not a rate."""
    off = np.concatenate([[0], np.cumsum(ntbl)]).astype(int)
    out = np.empty(len(ntbl))
    for i in range(len(ntbl)):
        c, h = conf[off[i]:off[i + 1]], hit[off[i]:off[i + 1]].astype(bool)
        keep = np.argsort(-c, kind="stable")[:k]
        sel = np.zeros(len(c), bool); sel[keep] = True
        out[i] = float((h & ~sel).sum() == 0)
    return out


def boot(db, fn, seed=0):
    rng = np.random.RandomState(seed)
    uq = np.unique(db); idx = {d: np.where(db == d)[0] for d in uq}
    o = np.empty(B)
    for b in range(B):
        o[b] = fn(np.concatenate([idx[d] for d in rng.choice(uq, len(uq), True)]))
    v = o[np.isfinite(o)]
    if len(v) < 0.90 * B:
        return np.nan, np.nan
    return tuple(np.percentile(v, [2.5, 97.5]))


def verdict(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "unresolvable"
    return "RESOLVED" if (lo > 0 or hi < 0) else "  --    "


def run(mode, ds, ks=(2, 3, 4, 5)):
    p = os.path.join(RUNS, f"{mode}_{ds}.npz")
    if not os.path.exists(p):
        print(f"  [missing] {os.path.basename(p)}"); return
    z = np.load(p)
    base, arm = BASE[mode], ARM[mode]
    ntbl = z["cv|ntbl"].astype(int); db = z[f"{base}|db"]; ngold = z["cv|ngold"].astype(int)
    # The layout assumption, checked rather than trusted.
    off = np.concatenate([[0], np.cumsum(ntbl)]).astype(int)
    hp = np.array([z[f"{base}|hit"][off[i]:off[i + 1]].sum() for i in range(len(ntbl))])
    assert (hp == ngold).all(), f"{p}: per-table arrays do not segment by cumsum(ntbl)"

    print(f"\n=== {mode} / {ds}  ({len(ntbl)} queries, {len(np.unique(db))} databases, "
          f"schema sizes {ntbl.min()}-{ntbl.max()}) ===")
    print(f"    {arm} minus {base}, containment at a fixed budget\n")
    for k in ks:
        ca = contained(z[f"{arm}|conf"], z[f"{arm}|hit"], ntbl, k)
        cb = contained(z[f"{base}|conf"], z[f"{base}|hit"], ntbl, k)
        d = ca - cb
        print(f"  --- budget k={k} ---")
        print(f"      {'stratum':<9}{'n':>6}{'db':>5}{'binds':>7}"
              f"{'base':>8}{'arm':>8}{'gain':>9}   clustered 95%        verdict")
        for lab, f in STRATA:
            m = f(ntbl)
            if m.sum() < 15:
                print(f"      {lab:<9}{int(m.sum()):>6}   too small"); continue
            ndb = len(np.unique(db[m]))
            binds = int((ntbl[m] > k).sum())   # where the budget can bite at all
            lo, hi = boot(db, lambda j: d[j][m[j]].mean() if m[j].any() else np.nan)
            print(f"      {lab:<9}{int(m.sum()):>6}{ndb:>5}{binds:>7}"
                  f"{cb[m].mean():>8.3f}{ca[m].mean():>8.3f}{d[m].mean():>+9.4f}"
                  f"   [{lo:+.4f}, {hi:+.4f}]    {verdict(lo, hi)}")
        # The claim is that the strata DIFFER, so the verdict has to come from the contrast.
        lo7, hi7 = ntbl < 7, ntbl >= 7
        if lo7.sum() >= 15 and hi7.sum() >= 15:
            lo, hi = boot(db, lambda j: (d[j][hi7[j]].mean() - d[j][lo7[j]].mean())
                          if (hi7[j].any() and lo7[j].any()) else np.nan)
            print(f"      {'THRESHOLD':<9}{'(>=7) - (<7)':>18}"
                  f"{'':>8}{'':>8}{d[hi7].mean() - d[lo7].mean():>+9.4f}"
                  f"   [{lo:+.4f}, {hi:+.4f}]    {verdict(lo, hi)}")
        print()


if __name__ == "__main__":
    md = sys.argv[1] if len(sys.argv) > 1 else "ddl_lodo"
    for d in (sys.argv[2:] or ["spider_full", "bird_full"]):
        run(md, d)
