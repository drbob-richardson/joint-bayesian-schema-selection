#!/usr/bin/env python
"""Worked example: why a joint model finds a table that scores badly on its own.

Runs on a toy schema, so it needs no benchmark data. It reproduces the example in
Section 3 of the paper.

The question is "which customers bought electronics?". It names customers and products,
so both score well on text alone. Answering it also needs `transactions`, the table that
records who bought what, which shares almost no words with the question. A model that
scores each table separately ranks `transactions` below the irrelevant `suppliers`.

Coupling on the foreign-key graph fixes this. `transactions` has two links into the
required set, so as the coupling beta grows its inclusion probability rises faster than
that of any table with only one link.

    python examples/quickstart.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "scripts"))
from bayes_subgraph_exact import posterior  # noqa: E402

# Toy schema. The unary score a_t is the log odds of including table t on text alone,
# so sigmoid(a_t) is what an independent selector would report.
TABLES = ["customers", "products", "transactions", "suppliers"]
SCORES = np.array([1.20, 1.00, -1.15, -1.00])

# Foreign keys, as index pairs into TABLES. `transactions` joins the two required tables;
# `suppliers` hangs off `products` alone.
EDGES = [(0, 2), (1, 2), (1, 3)]

REQUIRED = {"customers", "products", "transactions"}


def show(beta):
    bits, p = posterior("demo", SCORES, EDGES, beta)
    marg = (p[:, None] * bits).sum(0)

    print(f"\n=== beta = {beta:.2f} ===")
    print("  marginal inclusion probability")
    for t, m in sorted(zip(TABLES, marg), key=lambda kv: -kv[1]):
        flag = "  <- required" if t in REQUIRED else ""
        print(f"    {t:<14} {m:5.3f}{flag}")

    order = np.argsort(-p)[:4]
    print("  most probable table sets")
    for k in order:
        chosen = {t for t, b in zip(TABLES, bits[k]) if b}
        name = ", ".join(sorted(chosen)) if chosen else "(empty)"
        mark = "  == the required set" if chosen == REQUIRED else ""
        print(f"    {p[k]:5.3f}  {{{name}}}{mark}")

    best = {t for t, b in zip(TABLES, bits[np.argmax(p)]) if b}
    return best == REQUIRED


if __name__ == "__main__":
    print(__doc__.split("\n\n")[0])

    independent_ok = show(0.0)
    coupled_ok = show(0.8)

    print("\n--- summary")
    print(f"  independent (beta = 0) recovers the required set: {independent_ok}")
    print(f"  coupled     (beta = 0.8) recovers the required set: {coupled_ok}")
    print(
        "\n  `transactions` has two links into the required set and a deficit of 1.15, so its\n"
        "  conditional inclusion probability crosses one half at beta = 1.15 / 2 = 0.575.\n"
        "  `suppliers` has a margin of 1.00 and one link, so it stays below threshold until\n"
        "  beta = 1.00. Any coupling between those two values recovers the required set, which\n"
        "  is the stability window of Proposition 1."
    )
