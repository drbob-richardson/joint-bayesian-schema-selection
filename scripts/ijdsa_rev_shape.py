r"""What SHAPE is a gold table set, and does the model's sufficient statistic reward that shape?

THE HYPOTHESIS. The pair term is beta * T(S) with T(S) = the number of selected foreign-key edges.
Maximum likelihood on an exponential family matches expected sufficient statistics, so the fitted
beta is whatever makes E_p[T(S)] equal the observed mean T(gold). That is the right thing to do
for the FIRST MOMENT OF T and says nothing about whether the configurations carrying the mass are
the right ones.

A SQL join path is normally a tree: you join A-B-C along a path, you rarely need a cycle. An
induced subgraph that is a tree on k nodes has exactly k-1 edges. A dense induced subgraph on k
nodes has more. So if gold sets are trees, then among same-size subsets there exist many with a
HIGHER edge count than the gold one, and an attractive edge-count field is being asked to put its
mass on configurations that are not the extreme of its own statistic. It will overshoot beta
trying, and spend the extra mass on dense wrong subsets.

WHAT THIS SCRIPT MEASURES, per query, using the exact enumeration tensors already built:
  - excess = T(gold) - (|gold| - 1). Zero means the induced gold subgraph is a tree (if connected),
    negative means it is disconnected, positive means it carries cycles.
  - components of the induced gold subgraph, so "tree" is distinguished from "forest".
  - the rank of T(gold) among all subsets of the SAME SIZE, as a percentile. If gold sets were the
    densest subsets of their size this would sit near 100. If they are trees it will not.
  - the same percentile for the model's own MAP selection, for comparison.

FAILURE CONDITION, fixed before running. If gold sets sit near the top of the same-size edge-count
distribution, the statistic is fine and this explanation is wrong; report that and drop it.

    ./.venv/bin/python scripts/ijdsa_rev_shape.py [bird|spider]
"""
from __future__ import annotations
import sys

import numpy as np

import ijdsa_rev_model as R


def components(adj, sel):
    """Number of connected components of the subgraph induced on the selected nodes."""
    idx = np.where(sel)[0]
    if len(idx) == 0:
        return 0
    seen, ncomp = set(), 0
    pos = {t: i for i, t in enumerate(idx)}
    for t in idx:
        if t in seen:
            continue
        ncomp += 1
        stack = [t]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            for v in idx:
                if v not in seen and adj[u, v] > 0:
                    stack.append(v)
    _ = pos
    return ncomp


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    out, T, fold, dbs, dbi = R.load(ds)
    M = R.Model(out, T, dbs, dbi)
    print(f"=== shape of the gold table set | {ds} | {M.n} queries ===\n")

    excess, ncomps, pct_gold, sizes = [], [], [], []
    for qi in range(M.n):
        o = out[qi]; t = T[o["db"]]
        adj = M.adj(o["db"]).numpy()
        bits = t["bits"].numpy(); ec = t["ec"].numpy(); ns = t["Nsel"].numpy()
        g = o["gidx"]
        k = int(ns[g])
        if k < 2:
            continue
        excess.append(int(ec[g]) - (k - 1))
        ncomps.append(components(adj, bits[g] > 0.5))
        same = ec[ns == k]
        # percentile of the gold edge count among subsets of the same size
        pct_gold.append(100.0 * (same < ec[g]).mean() + 50.0 * (same == ec[g]).mean())
        sizes.append(k)

    excess = np.array(excess); ncomps = np.array(ncomps)
    pct_gold = np.array(pct_gold); sizes = np.array(sizes)
    n = len(excess)

    print(f"  {n} multi-table queries\n")
    print("  induced gold subgraph, T(gold) - (|gold| - 1):")
    for v in sorted(set(excess.tolist())):
        c = int((excess == v).sum())
        lab = {0: "  <- tree, if connected", -1: "  <- one edge short"}.get(v, "")
        print(f"      excess {v:>+3}   {c:>5} queries  ({100*c/n:>5.1f}%){lab}")
    print(f"\n      excess <= 0 : {100*(excess <= 0).mean():.1f}%   "
          f"excess == 0 : {100*(excess == 0).mean():.1f}%")

    print(f"\n  connected components of the induced gold subgraph:")
    for v in sorted(set(ncomps.tolist())):
        c = int((ncomps == v).sum())
        print(f"      {v} component(s)  {c:>5} queries  ({100*c/n:>5.1f}%)")
    tree = ((excess == 0) & (ncomps == 1)).mean()
    print(f"\n      exactly a TREE (connected and |gold|-1 edges): {100*tree:.1f}%")

    print(f"\n  percentile of T(gold) among ALL subsets of the same size:")
    print(f"      mean {pct_gold.mean():.1f}   median {np.median(pct_gold):.1f}   "
          f"p10 {np.percentile(pct_gold,10):.1f}   p90 {np.percentile(pct_gold,90):.1f}")
    print(f"      share of queries where the gold set is NOT the densest of its size: "
          f"{100*(pct_gold < 99.0).mean():.1f}%")

    print(f"\n  by gold-set size:")
    print(f"      {'|gold|':>7}{'n':>7}{'mean excess':>13}{'% tree':>9}{'mean pct':>10}")
    for k in sorted(set(sizes.tolist())):
        m = sizes == k
        if m.sum() < 5:
            continue
        print(f"      {k:>7}{int(m.sum()):>7}{excess[m].mean():>+13.2f}"
              f"{100*((excess[m]==0)&(ncomps[m]==1)).mean():>9.1f}{pct_gold[m].mean():>10.1f}")


if __name__ == "__main__":
    main()
