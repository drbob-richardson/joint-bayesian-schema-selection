r"""Table 9 at full scale: the size prior under the hierarchical prediction rules, with intervals
that resample DATABASES.

    DDL=1 LODO_FOLDS=12 LODO_STEPS=600 ./.venv/bin/python scripts/ijdsa_rev_cardfull.py spider_full
    DDL=1 DEDUP_EDGES=1 LODO_FOLDS=12 LODO_STEPS=600 \
        ./.venv/bin/python scripts/ijdsa_rev_cardfull.py bird_full

WHAT IS WRONG WITH TABLE 9, in the reviewers' words and in ours.

  B3 "Several analyses switch without justification to query-level bootstrap intervals, which
      understate uncertainty on BIRD's 8 schemas."  Table 9's intervals resample QUERIES. Schema
      size and coupling are database-level, so a query-level interval counts 639 observations
      where there are 8 independent clusters. The caption admits this; it does not fix it.

  M1  "Please report Tables 4 and 6 for the hierarchical MAP and the full posterior predictive."
      We did that for the FIXED-budget table. Table 9 is the VARIABLE-budget table and was left
      on a single coupling chosen by a recall grid search, not on either hierarchical rule.

  B4  "An uncentered +beta T(S) term can still bias selection toward densely connected
      distractors. A centered interaction would separate topological utility from size bias."
      We tested centering at a FIXED budget only. The size question lives at variable budget, so
      the test belonged here.

All three are the same defect seen from three sides: Table 9 was the one major table still
computed on the DEVELOPMENT samples (8 BIRD, 20 Spider databases) with a non-hierarchical
coupling and query-level intervals. This script recomputes it on the full benchmarks (72 BIRD,
159 Spider) under leave-databases-out, with every arm taken from the hierarchy, and with
database-clustered intervals.

THE MODEL. Equation (8): log p(S | a, G) = sum_{t in S} a_t + beta T(S) + c(|S|) - log Z_c, with
Z_c over non-empty subsets. c is the add-one-smoothed log pmf of gold-set sizes over the TRAINING
databases of each fold, so it never sees the held-out database. The scalar intercept is removed
when c is present, because alpha|S| is absorbed into an unrestricted c. See ijdsa_rev_model.SIZEC.

THE ARMS. Six, paired query by query on common random numbers, exactly as run_lodo pairs its four:

  independent      beta held at 0 DURING FITTING (the fair baseline), no size prior
  independent+c    the same fit, with the size prior
  coupled          hierarchical MAP, random effects at the population mean (the plug-in rule)
  coupled+c        the same, with the size prior
  predictive+c     the full posterior predictive, with the size prior          <- M1
  centered+c       centered interaction, plug-in rule, with the size prior     <- B4

CORRECTNESS CHECK. With the size prior off, `independent` and `coupled` are definitionally the
`independent-refit` and `plugin-mean` arms of ijdsa_rev_runs.py's lodo mode. Run with the same
LODO_FOLDS and seeds they must agree to floating point, and --check verifies that against the
stored dump rather than trusting the claim.

THE COMPARISON. For each target mean number of retained tables, each arm's threshold is tuned by
bisection on its own pooled out-of-fold marginals to hit that target. The tuning reads predicted
counts only, never the gold sets, so it cannot leak the answer; it is still retrospective, and a
threshold that hits the target here is not guaranteed to hit it on a future database.
"""
from __future__ import annotations
import collections
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model
from ijdsa_rev_runs import _db_folds

OUTDIR = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "reviews", "runs")
KMAX = 14
B = 20000
SEED = 20261231
ARMS = ("independent", "independent+c", "coupled", "coupled+c", "predictive+c", "centered+c")
# The targets of the submitted Table 9, kept so the two can be read side by side.
TARGETS = {"spider": (2.0, 2.5, 3.0, 4.0), "bird": (3.0, 4.0, 5.0, 6.0)}


def size_logpmf(sizes, kmax=KMAX, smooth=1.0):
    """Add-one smoothed log pmf of |gold| over 1..kmax. Index 0 is driven to -inf: the empty set
    carries no size probability and is excluded from Z_c."""
    c = np.full(kmax + 1, float(smooth))
    for s in sizes:
        if 1 <= s <= kmax:
            c[s] += 1.0
    c[0] = 1e-12
    return np.log(c / c.sum())


def fit_arms(ds):
    """Leave-databases-out. Returns per-query marginals for every arm, flat, query by query."""
    out, T, fold, dbs, dbi = R.load(ds)
    # The value-match zeroing lives in ijdsa_rev_runs.main(), not in R.load(), so a script that
    # loads directly gets the FULL feature set and its fits quietly disagree with every stored
    # DDL run. spider_full and bird_full have no database files, so their value-match column is
    # already zero and this is a no-op there; on the development samples it is not, which is
    # exactly where --check compares.
    if os.environ.get("DDL") == "1":
        for o in out:
            o["phi"][:, 5] = 0.0
            o["phi_t"] = torch.tensor(o["phi"])
        print("  [ddl] value-match feature (column 5) zeroed")
    M = Model(out, T, dbs, dbi)
    K = int(os.environ.get("HB_K", "20"))
    ST = int(os.environ.get("LODO_STEPS", "250"))
    NF = int(os.environ.get("LODO_FOLDS", "0"))
    groups = _db_folds(M, dbs, NF)[0] if NF > 0 else [[d] for d in dbs]
    print(f"=== Table 9 at full scale ({ds}, {M.n} queries, {len(dbs)} databases, "
          f"{len(groups)} folds, K={K}, steps={ST})", flush=True)

    conf = {a: [] for a in ARMS}
    hit, ntbl, qdb, qi_out = [], [], [], []
    for gi, grp in enumerate(groups):
        t0 = time.time()
        gs = set(grp)
        tr = [i for i in range(M.n) if M.out[i]["db"] not in gs]
        te = [i for i in range(M.n) if M.out[i]["db"] in gs]
        if not te:
            continue
        # c(.) from the TRAINING databases of this fold only.
        clog = torch.tensor(size_logpmf([len(M.out[i]["gold"]) for i in tr]))

        R.CENTERED[0] = False
        R.BETA_OFF[0] = False
        Pm = M.fit_map(tr, steps=ST); Ps = M.laplace_samples(Pm, tr, k=K)
        R.BETA_OFF[0] = True
        Pf = M.fit_map(tr, steps=ST); Psf = M.laplace_samples(Pf, tr, k=K)
        R.BETA_OFF[0] = False
        R.CENTERED[0] = True
        Pc = M.fit_map(tr, steps=ST); Psc = M.laplace_samples(Pc, tr, k=K)
        R.CENTERED[0] = False

        for qi in te:
            # Same generator seed as run_lodo, so the arms here are paired on the same draws the
            # stored lodo dump used and --check can compare them directly.
            zd = torch.randn(K, 2, generator=torch.Generator().manual_seed(1000 + qi))
            o = M.out[qi]
            spec = (("independent", Psf, True, False, None, False),
                    ("independent+c", Psf, True, False, clog, False),
                    ("coupled", Ps, False, True, None, False),
                    ("coupled+c", Ps, False, True, clog, False),
                    ("predictive+c", Ps, False, False, clog, False),
                    ("centered+c", Psc, False, True, clog, True))
            for nm, smp, bz, me, cl, cen in spec:
                R.SIZEC[0] = cl
                R.CENTERED[0] = cen
                _, m = M.predict_dist_pop(smp, qi, zd, beta_zero=bz, mean_effect=me)
                R.SIZEC[0] = None
                R.CENTERED[0] = False
                conf[nm].append(m)
            hit.append(np.array([1.0 if t in o["gold"] else 0.0 for t in o["tbls"]]))
            ntbl.append(len(o["tbls"]))
            qdb.append(dbi[o["db"]])
            qi_out.append(qi)
        print(f"    fold {gi + 1}/{len(groups)}  {len(grp):>3} dbs held out, n_test {len(te):>4}"
              f"  [{time.time() - t0:.0f}s]", flush=True)

    d = {f"{a}|conf": np.concatenate(conf[a]) for a in ARMS}
    d.update(hit=np.concatenate(hit), ntbl=np.array(ntbl), db=np.array(qdb),
             qi=np.array(qi_out))
    return d


# ---------------------------------------------------------------- analysis
def segments(ntbl):
    off = np.concatenate([[0], np.cumsum(ntbl)]).astype(int)
    return [(off[i], off[i + 1]) for i in range(len(ntbl))]


def at_target(conf, segs, target):
    """Per-query containment with the threshold tuned to retain `target` tables on average.

    Bisection reads the predicted counts only. Returns (containment per query, achieved mean)."""
    lo, hi = 1e-4, 1.0 - 1e-4
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        sz = np.mean([float((conf[s:e] >= mid).sum()) for s, e in segs])
        if sz > target:
            lo = mid
        else:
            hi = mid
    thr = 0.5 * (lo + hi)
    return thr, np.array([float((conf[s:e] >= thr).sum()) for s, e in segs])


def contained(conf, hits, segs, thr):
    """Pass/fail per query: does the selected set hold EVERY required table?"""
    out = np.empty(len(segs))
    for i, (s, e) in enumerate(segs):
        sel = conf[s:e] >= thr
        out[i] = float(((hits[s:e] > 0) & ~sel).sum() == 0)
    return out


def boot_cluster(d, db, seed=SEED):
    """Database-clustered paired bootstrap of the mean of the per-query differences d."""
    rng = np.random.RandomState(seed)
    uq = np.unique(db)
    idx = {x: np.where(db == x)[0] for x in uq}
    o = np.empty(B)
    for b in range(B):
        o[b] = d[np.concatenate([idx[x] for x in rng.choice(uq, len(uq), True)])].mean()
    return tuple(np.percentile(o, [2.5, 97.5]))


def boot_query(d, seed=SEED):
    """The interval Table 9 reports now, for the side-by-side that shows what changed."""
    rng = np.random.RandomState(seed)
    o = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(B)])
    return tuple(np.percentile(o, [2.5, 97.5]))


def verdict(lo, hi):
    return "resolved" if (lo > 0 or hi < 0) else "includes zero"


def analyse(d, ds):
    segs = segments(d["ntbl"])
    hits, db = d["hit"], d["db"]
    tg = TARGETS["bird" if ds.startswith("bird") else "spider"]
    print(f"\n  {len(segs)} queries over {len(np.unique(db))} databases\n")

    cont = {}
    for a in ARMS:
        c = d[f"{a}|conf"]
        for t in tg:
            thr, sz = at_target(c, segs, t)
            cont[(a, t)] = (contained(c, hits, segs, thr), float(sz.mean()))

    print("  CONTAINMENT at matched mean retained tables")
    print(f"  {'target':>7}" + "".join(f"{a:>15}" for a in ARMS))
    for t in tg:
        print(f"  {t:>7.1f}" + "".join(f"{cont[(a, t)][0].mean():>15.3f}" for a in ARMS))
    print(f"\n  {'target':>7}" + "".join(f"{'mean|S|':>15}" for a in ARMS))
    for t in tg:
        print(f"  {t:>7.1f}" + "".join(f"{cont[(a, t)][1]:>15.2f}" for a in ARMS))

    pairs = (("coupled+c", "independent+c", "does the GRAPH add anything once a size prior exists?"),
             ("independent+c", "independent", "does the SIZE PRIOR alone help?"),
             ("predictive+c", "coupled+c", "M1: full predictive against the plug-in rule"),
             ("centered+c", "coupled+c", "B4: centering against the uncentered interaction"))
    for hi_, lo_, title in pairs:
        print(f"\n  {hi_} MINUS {lo_}")
        print(f"  {title}")
        print(f"  {'target':>7}{'diff':>10}{'95% by DATABASE':>28}{'':>4}"
              f"{'95% by query (old rule)':>28}")
        for t in tg:
            diff = cont[(hi_, t)][0] - cont[(lo_, t)][0]
            a, b_ = boot_cluster(diff, db)
            c_, e_ = boot_query(diff)
            print(f"  {t:>7.1f}{diff.mean():>+10.4f}   [{a:>+7.4f},{b_:>+7.4f}] "
                  f"{verdict(a, b_):<14}   [{c_:>+7.4f},{e_:>+7.4f}] {verdict(c_, e_)}")


def check(d, ds):
    """`independent` and `coupled` with the size prior off must BE the stored lodo arms."""
    p = next((q for q in (os.path.join(OUTDIR, f"ddl_lodo_{ds}.npz"),
                          os.path.join(OUTDIR, f"lodo_{ds}.npz")) if os.path.exists(q)), None)
    if p is None:
        print(f"\n  [check] no stored lodo dump for {ds}, skipped")
        return
    print(f"\n  [check] against {os.path.basename(p)}")
    z = np.load(p, allow_pickle=True)
    ok = True
    for mine, theirs in (("independent", "independent-refit"), ("coupled", "plugin-mean")):
        a, b_ = d[f"{mine}|conf"], z[f"{theirs}|conf"]
        if a.shape != b_.shape:
            print(f"  [check] {mine} vs {theirs}: SHAPE {a.shape} vs {b_.shape}")
            ok = False
            continue
        # TOL. Both runs solve the same problem with the same deterministic Adam schedule from
        # the same zero initialisation, so in exact arithmetic they would agree bit for bit. They
        # do not, because BLAS reduction order is not reproducible across processes, and 600 Adam
        # steps on a 328-long parameter vector compound that into the fit. The drift then reaches
        # the marginals through softplus(beta) and a softmax over 2^n.
        #
        # The profile is what matters, not the maximum. On spider_full the median gap is 1e-09 and
        # the 90th percentile 1e-07, with a thin tail near 1.7e-04 confined to roughly one fold's
        # worth of tables: one fold's MAP landed a hair differently, not a systematic shift (mean
        # signed gap +2e-06). The paper reports three decimals, so 1e-3 is the line that separates
        # "the same marginal" from a real disagreement, which would show up far sooner.
        dv = np.abs(a - b_)
        m = float(dv.max())
        print(f"  [check] {mine:<14} vs {theirs:<20} "
              f"p50 {np.percentile(dv, 50):.1e}  p90 {np.percentile(dv, 90):.1e}  "
              f"max {m:.1e}  {'OK' if m < 1e-3 else 'MISMATCH'}")
        ok &= m < 1e-3
    print(f"  [check] {'arms reproduce the stored lodo run' if ok else 'ARMS DO NOT REPRODUCE'}")


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "spider_full"
    dump = os.path.join(OUTDIR, f"cardfull_{ds}.npz")
    if os.path.exists(dump) and "--refit" not in sys.argv:
        print(f"reusing {dump} (pass --refit to recompute)")
        d = dict(np.load(dump, allow_pickle=True))
    else:
        d = fit_arms(ds)
        env = {k: os.environ.get(k) for k in ("DDL", "DEDUP_EDGES", "LODO_FOLDS", "LODO_STEPS",
                                              "HB_K", "MIN_GOLD")}
        np.savez(dump, **d, meta=np.array([json.dumps({"ds": ds, "env": env, "arms": ARMS})]))
        print(f"  dumped {len(d['ntbl'])} queries to {dump}")
    check(d, ds)
    analyse(d, ds)


if __name__ == "__main__":
    main()
