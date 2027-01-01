r"""Recompute the dataset-description statistics of \S\ref{sec:exp-data} at any corpus scale.

WHY THIS EXISTS. The submitted paper describes the corpora with six numbers: the median schema
size, the median gold-set size, how often the gold set IS the whole schema, how often a table has
no foreign key, how often the gold set is connected, and the mean number of edges the gold set
induces. Those numbers carry an argument, not just a description: they are the evidence for the
claim that "on Spider the selection problem the model is asked to solve is close to degenerate",
which is in turn one of the two reasons the paper gives for the coupling buying little there.

Every one of them was computed on the DEV split. The revision reports results at 159 Spider and
72 BIRD databases, so the description has to be recomputed at the same scale or the argument is
being made from one corpus about another.

The statistics are read off the SAME tensors the fits use (R.load), so a schema this script
describes is a schema the model actually saw, filters included.

    DEDUP_EDGES=1 ./.venv/bin/python scripts/ijdsa_rev_corpus.py bird_full

One dataset per process: bayes_subgraph_hbayes freezes its dataset at import.
"""
from __future__ import annotations
import os
import sys

import numpy as np

import ijdsa_rev_model as R


def components(nt, edges, sel):
    """Connected components of the subgraph induced on `sel` (a set of table indices)."""
    if not sel:
        return 0
    nbr = {t: set() for t in range(nt)}
    for (i, j) in edges:
        nbr[i].add(j); nbr[j].add(i)
    seen, ncomp = set(), 0
    for t in sel:
        if t in seen:
            continue
        ncomp += 1
        stack = [t]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            stack.extend(v for v in nbr[u] & sel if v not in seen)
    return ncomp


def main(ds):
    # tensors=False: this script only reads schemas and gold sets, and bird_big cannot be
    # enumerated at all, so asking for the 2^|V| tensors would fail on a dataset it must describe.
    out, _T, _fold, dbs, _dbi = R.load(ds, tensors=False)
    dedup = os.environ.get("DEDUP_EDGES") == "1"

    # ---- database level: one row per database, not per query, or big databases with many
    # ---- queries would drag the median of a DATABASE-level quantity.
    per_db = {}
    for o in out:
        per_db.setdefault(o["db"], o)
    ntbl = np.array([len(o["tbls"]) for o in per_db.values()])

    # A table with no declared foreign key, as a fraction of all tables in the corpus.
    iso = tot = 0
    for o in per_db.values():
        nt = len(o["tbls"])
        deg = [0] * nt
        for (i, j) in o["edges"]:
            deg[i] += 1; deg[j] += 1
        iso += sum(1 for d in deg if d == 0); tot += nt

    # ---- query level
    ngold = np.array([len(o["gold"]) for o in out])
    whole = np.array([len(o["gold"]) == len(o["tbls"]) for o in out])
    conn, tgold = [], []
    for o in out:
        sel = {o["tbls"].index(t) for t in o["gold"]}
        conn.append(components(len(o["tbls"]), o["edges"], sel) == 1)
        tgold.append(sum(1 for (i, j) in o["edges"] if i in sel and j in sel))
    conn = np.array(conn); tgold = np.array(tgold, float)

    print(f"\n=== {ds}  ({len(out)} queries, {len(dbs)} databases, "
          f"DEDUP_EDGES={'1' if dedup else 'off'}) ===")
    print(f"  median schema size (per DATABASE)      {np.median(ntbl):>8.1f}   "
          f"[{ntbl.min()}-{ntbl.max()}]")
    print(f"  median gold-set size (per QUERY)       {np.median(ngold):>8.1f}")
    print(f"  gold set IS the whole schema           {whole.mean():>8.1%}")
    print(f"  tables with no declared foreign key    {iso / tot:>8.1%}   ({iso}/{tot})")
    print(f"  gold set connected in the FK graph     {conn.mean():>8.1%}")
    print(f"  mean edges induced by the gold set     {tgold.mean():>8.2f}")
    # The degeneracy argument is about how much room there is to CHOOSE, so report the ratio
    # the argument actually rests on rather than leaving the reader to divide the medians.
    frac = np.array([len(o["gold"]) / len(o["tbls"]) for o in out])
    print(f"  mean gold fraction |gold|/|schema|     {frac.mean():>8.3f}   "
          f"(median {np.median(frac):.3f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "spider")
