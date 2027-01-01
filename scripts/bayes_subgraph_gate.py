r"""A deployable gate: use the graph only on queries where it has something to do.

MOTIVATION, from the paper's own heterogeneity result.  Coupling adds $+0.137$ containment
at budget 3 on the 39% of BIRD queries containing a weakly-signalled gold table, and costs
$-0.028$ on the other 61%.  The pooled $+0.036$ is the blend.  That stratification is an
ORACLE one -- it needs the gold set -- so it explains where the gain lives without being
usable.  A gate that could detect the condition from observable quantities would convert it
into an operational gain.

THE GATE, specified from the mechanism rather than searched.  Coupling helps when a table
with weak unary evidence sits next to tables with strong unary evidence, because that is the
configuration in which the graph can lift a table the unary field would drop.  Everything in
that sentence is observable at prediction time:

    opportunity(q, k) = 1  iff  there exists a table t with
                                  rank(t) >= k        (the unary field would drop it)
                                  sigmoid(a_t) < tau  (its own evidence is weak)
                              and a foreign-key neighbour u with rank(u) < k
                                                       (something strong is adjacent)

The gate then uses the coupled posterior when opportunity fires and the independent model
otherwise.  This is the deployable analogue of `bridge_flags`, which is the same predicate
evaluated on the GOLD set instead of on the ranking.

PRE-REGISTERED PREDICTION.  The gate fires on a minority of queries; on those it should
capture a material part of the $+0.137$, and by leaving the rest to the independent model it
should avoid most of the $-0.028$.  The pooled gain should therefore EXCEED the ungated
$+0.036$ on BIRD.  On Spider, where only 10% of queries have a weakly-signalled gold table
and containment is already 0.978, it should do nothing either way.

FAILURE CONDITIONS, stated in advance.  If the gate's pooled gain does not exceed the
ungated coupled model, the gate adds complexity for nothing and should be dropped.  If it
fires on nearly every query or nearly none, it is not discriminating and the threshold is
doing no work.  Both outcomes are reported.

Everything is leave-one-database-out: tau and the coupling are fitted on other databases and
applied to a database never seen.

    ./.venv/bin/python scripts/bayes_subgraph_gate.py [bird|spider]
"""
from __future__ import annotations
import sys
import numpy as np

DS = sys.argv[1] if len(sys.argv) > 1 else "bird"
sys.argv = ["x", DS]
from bayes_subgraph_exact import build, marginals, pick_beta, bridge_flags, sigmoid  # noqa: E402

TAUS = [0.2, 0.3, 0.4, 0.5]
K_EVAL = 3


def opportunity(db, sch, a_by, qi, k, tau):
    """Observable predicate: a weak table ranked out, adjacent to a strong table ranked in."""
    orig, tbls, text, tok, cols, edges = sch[db]
    a = a_by[qi]
    order = sorted(tbls, key=lambda t: -a[t])
    rank = {t: r for r, t in enumerate(order)}
    idx = {t: i for i, t in enumerate(tbls)}
    nbr = {i: set() for i in range(len(tbls))}
    for x, y in edges:
        nbr[x].add(y); nbr[y].add(x)
    for t in tbls:
        if rank[t] >= k and sigmoid(a[t]) < tau:
            for u in nbr[idx[t]]:
                if rank[tbls[u]] < k:
                    return True
    return False


def main():
    items, sch, a_by, cos_by, foldq = build()
    dbs = sorted({db for db, _, _ in items})
    print(f"=== Query-adaptive gate, leave-one-database-out "
          f"({DS.upper()}, {len(items)} queries, {len(dbs)} DBs, budget k={K_EVAL})\n")

    beta_for = {}
    for d in dbs:
        tr = [i for i, (db, _, _) in enumerate(items) if db != d]
        beta_for[d] = pick_beta(items, sch, a_by, tr)

    # per-query containment under each fixed policy, computed once
    cc, ci, opp = {}, {}, {}
    for qi, (db, q, gold) in enumerate(items):
        mc = marginals(db, sch, a_by, qi, beta_for[db])
        mi = marginals(db, sch, a_by, qi, 0.0)
        cc[qi] = float(set(gold) <= set(sorted(mc, key=lambda t: -mc[t])[:K_EVAL]))
        ci[qi] = float(set(gold) <= set(sorted(mi, key=lambda t: -mi[t])[:K_EVAL]))
        for tau in TAUS:
            opp[(qi, tau)] = opportunity(db, sch, a_by, qi, K_EVAL, tau)

    # fit tau leave-one-database-out on the gated pooled containment
    gated = np.zeros(len(items)); fired = np.zeros(len(items))
    for d in dbs:
        tr = [i for i, (db, _, _) in enumerate(items) if db != d]
        best, btau = -1.0, TAUS[0]
        for tau in TAUS:
            v = np.mean([cc[i] if opp[(i, tau)] else ci[i] for i in tr])
            if v > best:
                best, btau = v, tau
        for i, (db, _, _) in enumerate(items):
            if db != d:
                continue
            gated[i] = cc[i] if opp[(i, btau)] else ci[i]
            fired[i] = float(opp[(i, btau)])

    C = np.array([cc[i] for i in range(len(items))])
    I = np.array([ci[i] for i in range(len(items))])
    rng = np.random.RandomState(0)

    def ci95(d):
        bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(4000)])
        return np.percentile(bs, [2.5, 97.5])

    print(f"  gate fires on {100*fired.mean():.1f}% of queries")
    print(f"\n  {'policy':<28}{'containment':>13}{'vs independent':>17}{'95% CI':>22}")
    for nm, v in (("independent", I), ("coupled always", C), ("gated", gated)):
        d = v - I
        if nm == "independent":
            print(f"  {nm:<28}{v.mean():>13.4f}{'--':>17}{'':>22}")
        else:
            lo, hi = ci95(d)
            print(f"  {nm:<28}{v.mean():>13.4f}{d.mean():>+17.4f}  [{lo:>+8.4f},{hi:>+8.4f}]")
    d = gated - C
    lo, hi = ci95(d)
    verdict = "gate BEATS always-couple" if lo > 0 else (
        "gate WORSE" if hi < 0 else "gate not distinguishable from always-couple")
    print(f"\n  gated minus coupled-always: {d.mean():+.4f}  [{lo:+.4f},{hi:+.4f}]   {verdict}")

    # is the observable gate tracking the oracle predicate it is meant to proxy?
    orc = np.array([len(bridge_flags(items, sch, a_by, qi)) > 0 for qi in range(len(items))], float)
    if fired.std() > 0:
        print(f"\n  agreement with the oracle predicate: {100*np.mean(fired == orc):.1f}%"
              f"   (oracle fires on {100*orc.mean():.1f}%, gate on {100*fired.mean():.1f}%)")
        tp = np.sum((fired == 1) & (orc == 1))
        print(f"  of queries where the gate fires, {100*tp/max(fired.sum(),1):.1f}% truly have a "
              f"weakly-signalled gold table")


if __name__ == "__main__":
    main()
