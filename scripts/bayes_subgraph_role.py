r"""Role-aware structure: are JUNCTION tables the thing the graph is actually recovering?

PRE-REGISTERED.  Hypothesis, decisive comparison and failure condition fixed before running.

THE MECHANISM THE PAPER ALREADY IDENTIFIED.  Coupling gains +0.137 at budget 3 on the ~39% of BIRD
queries containing a WEAKLY-SIGNALLED gold table -- one the unary field ranks out and assigns
P < 1/2 -- and costs -0.028 on the rest.  The paper explains where the gain lives but not why those
tables are weakly signalled in the first place.

A normalized schema gives a specific answer.  A many-to-many relation is realized by a JUNCTION
table whose columns are almost all foreign keys: `student_course(student_id, course_id)`.  Such a
table has, by construction, almost no descriptive text for a question to match, so its unary evidence
is weak no matter how good the embedding is, while it sits between two tables that ARE well matched.
That is exactly the bridge configuration the coupling exploits.  If the story is right, junction
tables should be over-represented among weakly-signalled gold tables, and telling the model which
tables are junctions should help.

THE MODIFICATION.  A role covariate computed from the schema alone,

    r_t = 1  iff  deg_FK(t) >= 2  and  keylike(t) >= 2/3,

where keylike is the fraction of columns whose names end in id/key/code, entering the unary field as
sum_t (a_t + gamma r_t) x_t with gamma fitted leave-one-database-out alongside beta.  A path-aware
variant is run alongside: an extra term for 2-paths t - j - u whose midpoint j is a junction, which
is the configuration in which a junction should be pulled in.

PRE-REGISTERED PREDICTIONS, both stated before running.
  (P1) DESCRIPTIVE.  Junction tables are over-represented among weakly-signalled gold tables
       relative to their share of all gold tables.  This is a check on the mechanism and needs no
       model; it can fail on its own and would undercut the story even if (P2) succeeded.
  (P2) PREDICTIVE.  The role term improves containment over plain coupling, concentrated on the
       weakly-signalled stratum.

FAILURE CONDITION.  A related test is already a recorded null: registry #20 put raw FK DEGREE in the
unary and got -0.0055 [-0.0146,+0.0036].  The prior is therefore not favourable, and the bar is that
the role term must beat plain coupling with an interval excluding zero.  If it does not, this is
reported as a second null of the same kind and the paper says the schema-side role information the
graph carries is already in the edges.  We do not then try a third variant.

    UNARY_FOLDS=database ./.venv/bin/python scripts/bayes_subgraph_role.py [bird|spider]
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

os.environ.setdefault("UNARY_FOLDS", "database")
DS = sys.argv[1] if len(sys.argv) > 1 else "bird"
sys.argv = ["x", DS]

from bayes_subgraph_exact import (BETAS, TAU, build, bridge_flags,  # noqa: E402
                                  sigmoid)

GAMMAS = [0.0, 0.25, 0.5, 1.0, 1.5]
KS = (2, 3, 4)


def keylike(c: str) -> bool:
    n = re.sub(r"[^a-z0-9]", "", c.lower())
    return n.endswith("id") or n.endswith("key") or n.endswith("code") or n == "id"


def roles(sch, db):
    """r_t: high foreign-key degree and mostly key-like columns -- a junction table."""
    orig, tbls, text, tok, cols, edges = sch[db]
    deg = {i: 0 for i in range(len(tbls))}
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    r = np.zeros(len(tbls))
    for i, t in enumerate(tbls):
        cc = cols[t]
        if not cc:
            continue
        frac = sum(keylike(c) for c in cc) / len(cc)
        r[i] = 1.0 if (deg[i] >= 2 and frac >= 2.0 / 3.0) else 0.0
    return r


def enum(n):
    M = 1 << n
    bits = ((np.arange(M)[:, None] >> np.arange(n)) & 1).astype(float)
    return bits, bits.sum(1).astype(int)


def marg(av, edges, bits, pops, beta, path2=None, delta=0.0):
    e = bits @ av
    for (i, j) in edges:
        e = e + beta * bits[:, i] * bits[:, j]
    if path2 is not None and delta != 0.0:
        for (i, j, k) in path2:
            e = e + delta * bits[:, i] * bits[:, j] * bits[:, k]
    e = e - e.max()
    w = np.exp(e)
    w[pops == 0] = 0.0
    return (w[:, None] * bits).sum(0) / max(w.sum(), 1e-300)


def main():
    items, sch, a_by, cos_by, foldq = build()
    dbs = sorted({db for db, _, _ in items})
    print(f"=== Role-aware structure, true LODO ({DS.upper()}, {len(items)} queries, "
          f"{len(dbs)} DBs)\n")

    R = {db: roles(sch, db) for db in dbs}
    njunc = sum(int(R[db].sum()) for db in dbs)
    ntab = sum(len(sch[db][1]) for db in dbs)
    print(f"  {njunc} junction tables out of {ntab} ({100*njunc/ntab:.1f}%)\n")

    # ---------------- P1: descriptive check, no model involved
    gold_all, gold_weak, junc_all, junc_weak = 0, 0, 0, 0
    for qi, (db, q, gold) in enumerate(items):
        tbls = sch[db][1]
        idx = {t: i for i, t in enumerate(tbls)}
        weak = set(bridge_flags(items, sch, a_by, qi))
        for t in gold:
            if t not in idx:
                continue
            gold_all += 1
            isj = R[db][idx[t]] > 0
            junc_all += int(isj)
            if t in weak:
                gold_weak += 1
                junc_weak += int(isj)
    p_all = junc_all / max(gold_all, 1)
    p_weak = junc_weak / max(gold_weak, 1)
    print("  (P1) is the junction story right?")
    print(f"    junction share of ALL gold tables          {p_all:.3f}  ({junc_all}/{gold_all})")
    print(f"    junction share of WEAKLY-SIGNALLED gold    {p_weak:.3f}  ({junc_weak}/{gold_weak})")
    print(f"    enrichment {p_weak/max(p_all,1e-9):.2f}x   "
          f"{'SUPPORTS the mechanism' if p_weak > p_all else 'DOES NOT support the mechanism'}")

    # ---------------- P2: predictive
    pre = {}
    for qi, (db, q, gold) in enumerate(items):
        tbls = sch[db][1]
        n = len(tbls)
        if n > 14:
            continue
        idx = {t: i for i, t in enumerate(tbls)}
        av = np.array([a_by[qi][t] for t in tbls])
        ed = [(idx[tbls[a]], idx[tbls[b]]) for a, b in sch[db][5]
              if tbls[a] in idx and tbls[b] in idx]
        nbr = {i: set() for i in range(n)}
        for a, b in ed:
            nbr[a].add(b); nbr[b].add(a)
        p2 = []
        for j in range(n):
            if R[db][j] <= 0:
                continue
            ns = sorted(nbr[j])
            for x in range(len(ns)):
                for yy in range(x + 1, len(ns)):
                    p2.append((ns[x], j, ns[yy]))
        bits, pops = enum(n)
        weak = set(bridge_flags(items, sch, a_by, qi))
        pre[qi] = (db, av, ed, p2, bits, pops, R[db],
                   {idx[t] for t in gold if t in idx}, len(weak) > 0)
    use = sorted(pre)
    print(f"\n  {len(use)} of {len(items)} queries enumerable; "
          f"{sum(pre[q][8] for q in use)} have a weakly-signalled gold table\n")

    def run(gamma_on, delta_on):
        """Select beta (and gamma, delta) leave-one-database-out; return per-query containment."""
        out = {k: np.zeros(len(use)) for k in KS}
        for d in dbs:
            tr = [qi for qi in use if pre[qi][0] != d]
            te = [qi for qi in use if pre[qi][0] == d]
            if not te:
                continue
            best, bp = -1.0, (0.0, 0.0, 0.0)
            for b in BETAS:
                for g in (GAMMAS if gamma_on else [0.0]):
                    for dl in ((0.0, 0.5, 1.0) if delta_on else [0.0]):
                        rs = []
                        for qi in tr:
                            _, av, ed, p2, bits, pops, rr, gi, _ = pre[qi]
                            m = marg(av + g * rr, ed, bits, pops, b, p2, dl)
                            o = np.argsort(-m)[: max(len(gi), 1)]
                            rs.append(len(gi & set(o.tolist())) / max(len(gi), 1))
                        if np.mean(rs) > best:
                            best, bp = np.mean(rs), (b, g, dl)
            b, g, dl = bp
            for qi in te:
                _, av, ed, p2, bits, pops, rr, gi, _ = pre[qi]
                m = marg(av + g * rr, ed, bits, pops, b, p2, dl)
                o = np.argsort(-m)
                for k in KS:
                    out[k][use.index(qi)] = float(gi <= set(o[:k].tolist()))
        return out

    arms = {"coupled (plain)": run(False, False),
            "coupled + role": run(True, False),
            "coupled + role + 2-path": run(True, True)}
    ind = {k: np.array([float(pre[qi][7] <= set(np.argsort(
        -marg(pre[qi][1], [], pre[qi][4], pre[qi][5], 0.0))[:k].tolist()))
        for qi in use]) for k in KS}

    rng = np.random.RandomState(0)

    def ci(d):
        bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(4000)])
        return np.percentile(bs, [2.5, 97.5])

    print("  (P2) containment; the decisive column is the gain over PLAIN COUPLING\n")
    print(f"  {'arm':<26}" + "".join(f"{'k='+str(k):>9}" for k in KS)
          + f"{'vs plain @k=3':>15}{'95% CI':>22}")
    print(f"  {'independent':<26}" + "".join(f"{ind[k].mean():>9.3f}" for k in KS))
    base = arms["coupled (plain)"][3]
    for nm, a in arms.items():
        row = "".join(f"{a[k].mean():>9.3f}" for k in KS)
        if nm == "coupled (plain)":
            print(f"  {nm:<26}{row}{'--':>15}")
        else:
            d = a[3] - base
            lo, hi = ci(d)
            print(f"  {nm:<26}{row}{d.mean():>+15.4f}  [{lo:>+7.4f},{hi:>+7.4f}]")

    wk = np.array([pre[qi][8] for qi in use])
    print(f"\n  restricted to the {wk.sum()} queries with a weakly-signalled gold table:")
    for nm, a in arms.items():
        if nm == "coupled (plain)":
            print(f"    {nm:<26}{a[3][wk].mean():.3f}")
        else:
            d = (a[3] - base)[wk]
            lo, hi = ci(d)
            print(f"    {nm:<26}{a[3][wk].mean():.3f}   vs plain {d.mean():+.4f} "
                  f"[{lo:+.4f},{hi:+.4f}]")

    d = arms["coupled + role"][3] - base
    lo, hi = ci(d)
    print(f"\n  VERDICT  role term vs plain coupling {d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]   "
          f"{'PASS' if lo > 0 else 'NULL: report as a second null of the same kind as #20'}")


if __name__ == "__main__":
    main()
