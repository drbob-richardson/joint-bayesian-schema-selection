r"""Database inventory for reviewer B comment 1(a).

B: "provide a complete table listing all retained and excluded BIRD/Spider databases with
|V|, |E|, and query counts."

Reports, per database, the number of tables, the number of distinct undirected foreign-key
links, and the number of multi-table questions. Marks each database retained or excluded by the
|V| <= 14 enumeration bound. Edge counts follow each family's own DEDUP_EDGES setting, which is
on for the BIRD families and off for Spider, so the numbers match the fits reported in the paper.

One dataset per process, because bayes_subgraph_exact freezes its dataset at import.

    ./.venv/bin/python scripts/ijdsa_rev_inventory.py <bird|spider|bird_full|spider_full|bird_big>

Writes paper/2-subgraph-ijdsa/results/inventory_<ds>.json.
"""
from __future__ import annotations
import json, os, sys
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

DS = sys.argv[1] if len(sys.argv) > 1 else "bird"
if DS in ("bird_full", "bird_big"):
    os.environ.setdefault("DDL", "1")
    os.environ.setdefault("DEDUP_EDGES", "1")
elif DS == "spider_full":
    os.environ.setdefault("DDL", "1")
sys.argv = ["x", DS]

import sqlglot                                    # noqa: E402
from sqlglot import exp                           # noqa: E402
import bayes_subgraph_exact as BX                 # noqa: E402

MAXV = 14
samp = list(json.load(open(os.path.join(ROOT, BX.CFG["samples"]))).values())

rows, skipped = [], Counter()
for db in sorted(set(e["db_id"] for e in samp)):
    try:
        orig, tbls, text, tok, cols, edges = BX.schema(db)
    except SystemExit:
        skipped["no schema"] += 1
        continue
    n_multi = 0
    for e in samp:
        if e["db_id"] != db:
            continue
        try:
            g = sqlglot.parse_one(e["gold"], dialect="sqlite")
            gold = {x.name.lower() for x in g.find_all(exp.Table)} & set(tbls)
        except Exception:
            continue
        if len(gold) >= 2:
            n_multi += 1
    rows.append({"db": db, "V": len(tbls), "E": len(edges), "queries": n_multi,
                 "retained": len(tbls) <= MAXV})

out = {"dataset": DS, "max_tables_retained": MAXV,
       "dedup_edges": os.environ.get("DEDUP_EDGES", "0") == "1",
       "databases": rows, "skipped": dict(skipped)}
d = os.path.join(ROOT, "paper", "2-subgraph-ijdsa", "results")
json.dump(out, open(os.path.join(d, f"inventory_{DS}.json"), "w"), indent=1)

ret = [r for r in rows if r["retained"]]
exc = [r for r in rows if not r["retained"]]
print(f"{DS}: {len(rows)} databases, dedup_edges={out['dedup_edges']}")
for name, grp in (("retained (|V|<=14)", ret), ("excluded (|V|>14)", exc)):
    if not grp:
        print(f"  {name}: none"); continue
    V = sorted(r["V"] for r in grp); E = sorted(r["E"] for r in grp)
    print(f"  {name}: {len(grp)} dbs, {sum(r['queries'] for r in grp)} multi-table queries, "
          f"|V| {V[0]}-{V[-1]} (median {V[len(V)//2]}), |E| {E[0]}-{E[-1]} (median {E[len(E)//2]})")
for r in exc:
    print(f"    excluded  {r['db']:28} |V|={r['V']:3}  |E|={r['E']:3}  q={r['queries']:5}")
