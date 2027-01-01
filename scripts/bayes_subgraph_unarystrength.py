r"""Does the structural benefit survive a STRONGER unary field?

The review objected that the baselines (cosine, independent logistic, shortest path,
PageRank) do not establish competitiveness against a modern schema linker, and asked what
happens when the unary evidence comes from a stronger model. We cannot run a specific
published linker inside this study, so we ask the sharper and more general version of the
question: hold everything else fixed and vary the STRENGTH of the unary field, then watch
what the coupling is still worth.

The unary logit for each table is replaced by a synthetic field of controlled quality,

    a_synth = kappa * (2*gold - 1) + noise,

so that kappa = 0 is an uninformative linker and large kappa is a near-perfect one. Every
other component -- the foreign-key graph, the exact enumeration, the coupling fitted
leave-one-database-out -- is untouched. We report gold-set containment at a fixed table
budget, the deployable metric of the companion script.

The prediction, and the reason this matters beyond answering a referee: structure and a
strong unary channel are substitutes, not complements. A linker good enough to identify
the gold tables on its own leaves the graph nothing to add, so the coupling's benefit
should be largest for a weak field and vanish as the field strengthens. If instead the
benefit were constant in kappa, the claim that structure supplies information the unary
field lacks would be much stronger than anything we could support.

  ./.venv/bin/python scripts/bayes_subgraph_unarystrength.py [bird|spider]
"""
from __future__ import annotations
import os
import sys
import numpy as np

DS = sys.argv[1] if len(sys.argv) > 1 else "bird"
sys.argv = ["x", DS]
from bayes_subgraph_exact import build, marginals, pick_beta  # noqa: E402

KAPPAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
BUDGETS = (3, 4, 5)
# SEEDS=n averages each kappa over n independent noise draws and reports the half-range. One
# draw per kappa (the default) shows the trend but leaves visible blips, so the revision
# reports SEEDS=5.
#
# NOTE: the RNG is now reseeded per kappa, so every row sees the SAME noise draw. That is
# common random numbers across the curve and it lowers the variance of the comparison between
# rows, which is the comparison the plot is about. The pre-revision script drew from one
# sequential stream instead, giving each kappa different noise, so SEEDS=1 here does not
# reproduce the pre-revision numbers digit for digit. The trend is unchanged.
SEEDS = int(os.environ.get("SEEDS", "1"))


def main():
    items, sch, a_by, cos_by, foldq = build()
    dbs = sorted({db for db, _, _ in items})
    print(f"=== Structural benefit against unary strength ({DS.upper()}, "
          f"{len(items)} queries, {len(dbs)} DBs, leave-one-database-out) ===\n")

    # the real field, for reference: how strong is the linker we actually use?
    auc_real = []
    for qi, (db, q, gold) in enumerate(items):
        a = a_by[qi]
        pos = [v for t, v in a.items() if t in gold]
        neg = [v for t, v in a.items() if t not in gold]
        if pos and neg:
            auc_real.append(np.mean([[1.0 if p > n else 0.5 if p == n else 0.0
                                      for n in neg] for p in pos]))
    print(f"  the study's own unary field has mean per-query AUC {np.mean(auc_real):.3f}\n")

    hdr = f"  {'kappa':>7}{'field AUC':>11}   " + "".join(f"{'k=%d gain' % k:>12}" for k in BUDGETS)
    if SEEDS > 1:
        hdr += f"      (mean of {SEEDS} draws, +/- half-range)"
    print(hdr)
    for kap in KAPPAS:
        per_seed_auc, per_seed_gain = [], {k: [] for k in BUDGETS}
        for seed in range(SEEDS):
            rng = np.random.RandomState(1000 * seed)
            # synthetic field of controlled quality, replacing the learned unary
            synth, aucs = {}, []
            for qi, (db, q, gold) in enumerate(items):
                tbls = list(a_by[qi])
                z = {t: kap * (1.0 if t in gold else -1.0) + rng.randn() for t in tbls}
                synth[qi] = z
                pos = [v for t, v in z.items() if t in gold]
                neg = [v for t, v in z.items() if t not in gold]
                if pos and neg:
                    aucs.append(np.mean([[1.0 if p > n else 0.5 if p == n else 0.0
                                          for n in neg] for p in pos]))

            beta_for = {}
            for d in dbs:
                train = [i for i, (db, _, _) in enumerate(items) if db != d]
                beta_for[d] = pick_beta(items, sch, synth, train)

            gains = {k: [] for k in BUDGETS}
            for qi, (db, q, gold) in enumerate(items):
                mc = marginals(db, sch, synth, qi, beta_for[db])
                mi = marginals(db, sch, synth, qi, 0.0)
                oc = sorted(mc, key=lambda t: -mc[t])
                oi = sorted(mi, key=lambda t: -mi[t])
                for k in BUDGETS:
                    gains[k].append(float(set(gold) <= set(oc[:k])) -
                                    float(set(gold) <= set(oi[:k])))
            per_seed_auc.append(np.mean(aucs))
            for k in BUDGETS:
                per_seed_gain[k].append(np.mean(gains[k]))

        cells = []
        for k in BUDGETS:
            v = np.array(per_seed_gain[k])
            cells.append(f"{v.mean():>+12.4f}" if SEEDS == 1
                         else f"{v.mean():>+9.4f}+-{(v.max() - v.min()) / 2:.4f}")
        print(f"  {kap:>7.2f}{np.mean(per_seed_auc):>11.3f}   " + "".join(cells))

    print("\n  Positive entries mean the coupling adds containment at a FIXED table budget,")
    print("  i.e. at exactly matched context cost.  A decreasing column is the substitution")
    print("  effect: the better the unary field, the less the graph has left to contribute.")


if __name__ == "__main__":
    main()
