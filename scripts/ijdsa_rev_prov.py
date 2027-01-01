r"""Recover the DEDUP_EDGES setting of a dump that predates provenance stamping.

WHY THIS EXISTS. dump_meta() stamps git SHA, model flags and env into every dump written after
commit 4eeedc2, so provenance is self-describing from then on. Dumps written before it carry no
`meta` block, and one of the settings they silently differ on is DEDUP_EDGES, which changes the
EDGE SET and so changes the coupling itself. Comparing a dedup-on dump against a dedup-off one is
not a modelling result, it is a bookkeeping error, and it is invisible in the summary tables.

HOW IT WORKS. The edge count per database is recoverable from the schema both ways: raw (one edge
per foreign-key COLUMN pair, the submitted behaviour) and deduplicated (one edge per table pair).
A dump records nedge per query in cv|nedge, constant within a database. Matching each database's
(ntbl, nedge) signature against both computations says which setting produced it. Databases whose
signature is consistent with both are reported as ambiguous and carry no weight either way; the
verdict rests on the databases that only one setting can explain.

This reads schemas only. It never builds features, touches the embedding cache, or fits anything.

    DUMPS=<path>[,<path>...] ./.venv/bin/python scripts/ijdsa_rev_prov.py <dataset>

Known settings as of this writing, recovered with this tool:
    xfit_bird, unary_bird, every spider and spider_full dump ....... DEDUP off
    ddl_bird, ddl_bird11 and their LODO twins ...................... DEDUP=1
The BIRD `ddl` family is dedup-on because the 11-database M6 extension required it: without the
fix european_football_2 contributes 29 edges for 5 distinct table pairs (Match references Player
from 22 columns) and alone reversed the structural claim. See the commit message of 9cf8a8d.
Anything compared against the BIRD `ddl` family must therefore be run with DEDUP_EDGES=1.
"""
from __future__ import annotations
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    ds = sys.argv[1]
    sys.argv = ["x", ds]              # the pipeline reads its dataset from argv at import time
    import bayes_subgraph_exact as H

    samp = list(json.load(open(os.path.join(H.ROOT, H.CFG["samples"]))).values())
    dbs = sorted({e["db_id"] for e in samp})
    raw, ded, nt = {}, {}, {}
    for db in dbs:
        os.environ.pop("DEDUP_EDGES", None)
        r = H.schema(db)
        os.environ["DEDUP_EDGES"] = "1"
        d = H.schema(db)
        raw[db], ded[db], nt[db] = len(r[5]), len(d[5]), len(r[1])
    os.environ.pop("DEDUP_EDGES", None)

    diff = [db for db in dbs if raw[db] != ded[db]]
    print(f"{ds}: {len(dbs)} databases; {len(diff)} carry duplicate foreign-key pairs")
    for db in sorted(diff, key=lambda d: ded[d] - raw[d])[:12]:
        print(f"    {db:<34} raw {raw[db]:>3}  dedup {ded[db]:>3}")

    for path in [p for p in os.environ.get("DUMPS", "").split(",") if p]:
        tag = os.path.basename(path)
        if not os.path.exists(path):
            print(f"  [missing]   {tag}")
            continue
        z = np.load(path, allow_pickle=True)
        armk = [k for k in z.files if k.endswith("|db")]
        if not armk or "cv|nedge" not in z.files:
            print(f"  [no covars] {tag}")
            continue
        if "meta" in z.files:                      # stamped dumps need no inference
            m = z["meta"].item()
            m = json.loads(m) if isinstance(m, str) else m
            print(f"  {tag:<30} STAMPED: DEDUP_EDGES="
                  f"{m.get('env', {}).get('DEDUP_EDGES')!r}  git={m.get('git')}")
            continue
        dbi = z[armk[0]]
        ne = z["cv|nedge"].astype(int)
        ntb = z["cv|ntbl"].astype(int)
        okr = okd = amb = 0
        for i in np.unique(dbi):
            m = dbi == i
            sig = (int(ntb[m][0]), int(ne[m][0]))
            cr = any((nt[d], raw[d]) == sig for d in dbs)
            cd = any((nt[d], ded[d]) == sig for d in dbs)
            if cr and not cd:
                okr += 1
            elif cd and not cr:
                okd += 1
            else:
                amb += 1
        verdict = ("DEDUP=1" if okd and not okr else
                   "DEDUP off" if okr and not okd else "INDETERMINATE")
        print(f"  {tag:<30} raw-only {okr:>3}  dedup-only {okd:>3}  ambiguous {amb:>3}"
              f"   =>  {verdict}")


if __name__ == "__main__":
    main()
