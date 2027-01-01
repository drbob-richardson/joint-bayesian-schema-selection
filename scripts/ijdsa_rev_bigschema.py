r"""Reviewer B's Comment 1(b): the schemas exact enumeration cannot reach.

THE COMMENT. The |V| <= 14 truncation "creates an awkward empirical gap". The paper argues schema
linking matters on large schemas and then evaluates on small ones. The submitted answer was the
97-table BEAVER warehouse: one warehouse, few queries, and no gold sets of the kind BIRD provides.

WHAT THIS DOES. Fits the hierarchical model on the 72 BIRD databases whose schemas CAN be
enumerated, then predicts the 8 BIRD databases whose schemas cannot: `books` at 15 tables through
`works_cycles` at 65, 1,748 multi-table questions. The two sets are disjoint by construction (the
opposite size filter in build_bird_big.py), so every database predicted here is unseen, and this is
simultaneously an out-of-domain test and a large-schema test.

Prediction uses the candidate restriction of \S\ref{sec:candidate}: rank tables by the unary field,
take the top `seeds`, close under foreign-key adjacency, cap the pool, and enumerate the joint
posterior EXACTLY over the induced subgraph on the pool while forcing everything outside it to zero.
The closure is the part that matters: a structurally supported table has weak unary evidence by
construction, so a pool chosen on evidence alone forecloses the one case the coupling exists for.

THREE THINGS THIS REPORTS THAT A POOLED GAIN WOULD HIDE.

  Pool recall. The fraction of gold tables inside the pool is a CEILING on what any method scoring
  within the pool can retrieve. Reported first, because a gain measured under a ceiling that the
  baseline also faces is still a gain, but a reader is entitled to know the ceiling.

  The connectivity stratification. Only 40.4% of gold sets in these schemas are connected in the
  foreign-key graph, against 82.6% in the small ones, and 42.9% of tables declare no foreign key at
  all. \S\ref{exp:condition} predicts coupling helps on the connected stratum and hurts otherwise.
  That prediction was made on the small schemas and is tested here where it bites hardest, which is
  the sharper use of this dataset than a pooled average.

  Containment at a budget, not just recall, since a budget is what a context window imposes.

FEATURE SCALING. build_features standardizes phi with the mean and standard deviation of its OWN
dataset, so a theta fitted on bird_full lands in the wrong units on bird_big. The fit records its
transform and the prediction step un-standardizes with bird_big's and re-standardizes with
bird_full's. Without this the transfer is silently wrong rather than loudly broken.

    ./.venv/bin/python scripts/ijdsa_rev_bigschema.py fit
    DEDUP_EDGES=1 ./.venv/bin/python scripts/ijdsa_rev_bigschema.py predict

Two processes because bayes_subgraph_hbayes freezes its dataset at import; the fit writes
data/bigschema_fit.npz and the prediction reads it.
"""
from __future__ import annotations
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model, link

FIT = os.path.join(R.ROOT, "data", "bigschema_fit.npz")
SEEDS = int(os.environ.get("SEEDS", "8"))
CAP = int(os.environ.get("CAP", "16"))
K_DRAWS = int(os.environ.get("HB_K", "20"))
STEPS = int(os.environ.get("MAP_STEPS", "600"))


def _std_of(mod):
    s = getattr(mod, "STD", None)
    if s is None:
        raise SystemExit("build_features did not record STD; is bayes_subgraph_hbayes current?")
    return np.asarray(s["mu"], float), np.asarray(s["sd"], float)


# ------------------------------------------------------------------ fit
def cmd_fit():
    if os.environ.get("DDL") != "1" or os.environ.get("DEDUP_EDGES") != "1":
        raise SystemExit("fit must run with DDL=1 DEDUP_EDGES=1 to match the BIRD ddl family")
    out, T, _fold, dbs, dbi = R.load("bird_full")
    mu, sd = _std_of(sys.modules["bayes_subgraph_hbayes"])
    M = Model(out, T, dbs, dbi)
    idx = list(range(len(out)))
    print(f"=== fit | bird_full | {len(out)} queries | {len(dbs)} DBs | steps {STEPS} ===")
    R.BETA_OFF[0] = False
    Pm = M.fit_map(idx, steps=STEPS)
    Ps = M.laplace_samples(Pm, idx, k=K_DRAWS)
    # The beta=0 baseline is REFIT, not the coupled fit with beta switched off afterwards. That is
    # reviewer A's M3 and it is the only fair comparison: the independent model gets to choose its
    # own intercept rather than inheriting one that was compensating for a coupling.
    R.BETA_OFF[0] = True
    Pf = M.fit_map(idx, steps=STEPS)
    Psf = M.laplace_samples(Pf, idx, k=K_DRAWS)
    R.BETA_OFF[0] = False
    np.savez(FIT, Ps=np.stack([p.numpy() for p in Ps]),
             Psf=np.stack([p.numpy() for p in Psf]),
             mu=mu, sd=sd, nfeat=M.nfeat, ndb=len(dbs))
    th, a0, b0, sa, sb = M.unpack(Pm)[:5]
    print(f"  alpha0 {float(a0):+.4f}  b0 {float(b0):+.4f}  sigma_a {float(sa):.4f} "
          f" sigma_b {float(sb):.4f}  beta_pop {float(link(b0)):.4f}")
    print(f"  wrote {FIT}")


# ------------------------------------------------------------------ predict
def pool_of(a, edges, nt):
    """Top-`SEEDS` by unary field, closed under foreign-key adjacency, capped at `CAP`.

    Seeds are kept whatever the cap. Closure members compete for the remaining slots by unary rank,
    so the cap never evicts a seed in favour of its own neighbour."""
    order = np.argsort(-a)
    seeds = [int(t) for t in order[:min(SEEDS, nt)]]
    sset = set(seeds)
    nb = set()
    for (i, j) in edges:
        if i in sset and j not in sset:
            nb.add(int(j))
        if j in sset and i not in sset:
            nb.add(int(i))
    room = max(0, CAP - len(sset))
    extra = [int(t) for t in order if t in nb][:room]
    return sorted(sset | set(extra))


def marg_on_pool(P_np, nfeat, phi, edges, nt, pool, beta_zero):
    """Exact joint posterior over the 2^|pool| configurations, everything outside the pool at zero.

    Returns marginals on the FULL table index, so a table the pool never admitted gets 0, which is
    what the restriction asserts about it."""
    m = len(pool)
    pidx = {p: j for j, p in enumerate(pool)}
    bits = ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1).astype(float)
    nsel = bits.sum(1)
    sub = [(pidx[i], pidx[j]) for (i, j) in edges if i in pidx and j in pidx]
    ec = np.zeros(len(bits))
    for (i, j) in sub:
        ec += bits[:, i] * bits[:, j]
    marg = np.zeros(nt)
    acc = np.zeros(len(bits))
    for P in P_np:
        Pt = torch.tensor(P)
        theta = Pt[:nfeat]; alpha0, b0 = Pt[nfeat], Pt[nfeat + 1]
        # An unseen database has no z_d, so the random effect sits at its population mean. This is
        # the `plugin-mean` arm the paper advocates out of domain.
        alpha = float(alpha0)
        beta = 0.0 if beta_zero else float(link(b0))
        a = phi[pool] @ theta[:nfeat].numpy()
        score = alpha * nsel + bits @ a + beta * ec
        score = score - score.max()
        p = np.exp(score); p /= p.sum()
        acc += p
    p = acc / len(P_np)
    mp = (p[:, None] * bits).sum(0)
    for j, t in enumerate(pool):
        marg[t] = mp[j]
    return marg


def cmd_predict():
    if os.environ.get("DEDUP_EDGES") != "1":
        raise SystemExit("predict must run with DEDUP_EDGES=1 to match the fit")
    if not os.path.exists(FIT):
        raise SystemExit(f"missing {FIT}; run the fit step first")
    Z = np.load(FIT)
    Ps, Psf, nfeat = Z["Ps"], Z["Psf"], int(Z["nfeat"])
    mu_f, sd_f = Z["mu"], Z["sd"]
    out, _T, _fold, dbs, _dbi = R.load("bird_big", tensors=False)
    mu_b, sd_b = _std_of(sys.modules["bayes_subgraph_hbayes"])

    print(f"=== predict | bird_big | {len(out)} queries | {len(dbs)} DBs "
          f"| seeds {SEEDS} cap {CAP} | draws {len(Ps)} ===")
    print(f"  re-scaling features from bird_big's standardization to bird_full's "
          f"(max |mu| shift {np.abs(mu_b - mu_f).max():.3f})")

    rows = []
    for qi, o in enumerate(out):
        nt = len(o["tbls"])
        raw = o["phi"] * sd_b + mu_b              # undo bird_big's transform
        phi = (raw - mu_f) / sd_f                 # apply the fit's transform
        gidx = {o["tbls"].index(t) for t in o["gold"]}
        # The pool is chosen on the FAIR baseline's unary field, so both arms see the same pool and
        # a difference between them cannot come from one of them having been given a better pool.
        a0 = phi @ np.stack([P[:nfeat] for P in Psf]).mean(0)
        pool = pool_of(a0, o["edges"], nt)
        mc = marg_on_pool(Ps, nfeat, phi, o["edges"], nt, pool, False)
        mi = marg_on_pool(Psf, nfeat, phi, o["edges"], nt, pool, True)
        ncomp = _ncomp(nt, o["edges"], gidx)
        rows.append(dict(db=o["db"], nt=nt, ng=len(gidx), pool=len(pool),
                         inpool=len(gidx & set(pool)) / len(gidx),
                         conn=(ncomp == 1),
                         rec_c=_recall(mc, gidx), rec_i=_recall(mi, gidx),
                         mc=mc, mi=mi, gidx=gidx))
        if (qi + 1) % 400 == 0:
            print(f"    {qi + 1}/{len(out)}")
    _report(rows)


def _ncomp(nt, edges, sel):
    if not sel:
        return 0
    nbr = {t: set() for t in range(nt)}
    for (i, j) in edges:
        nbr[i].add(j); nbr[j].add(i)
    seen, n = set(), 0
    for t in sel:
        if t in seen:
            continue
        n += 1; stack = [t]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u); stack.extend(v for v in nbr[u] & sel if v not in seen)
    return n


def _recall(m, gidx):
    k = len(gidx)
    top = set(np.argsort(-m)[:k].tolist())
    return len(top & gidx) / k


def _contain(m, gidx, k):
    return float(gidx <= set(np.argsort(-m)[:k].tolist()))


def _boot(db, vals, n=20000, seed=0):
    rng = np.random.RandomState(seed)
    uq = np.unique(db); idx = {d: np.where(db == d)[0] for d in uq}
    o = np.empty(n)
    for b in range(n):
        j = np.concatenate([idx[d] for d in rng.choice(uq, len(uq), True)])
        o[b] = np.nanmean(vals[j])
    v = o[np.isfinite(o)]
    if len(v) < 0.9 * n:
        return np.nan, np.nan
    return tuple(np.percentile(v, [2.5, 97.5]))


def _vd(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "unresolvable"
    return "RESOLVED" if (lo > 0 or hi < 0) else "  --    "


def _report(rows):
    db = np.array([r["db"] for r in rows])
    print(f"\n  POOL. {SEEDS} seeds, FK closure, cap {CAP}. Mean pool "
          f"{np.mean([r['pool'] for r in rows]):.1f} tables of a mean "
          f"{np.mean([r['nt'] for r in rows]):.1f}-table schema; "
          f"{np.mean([r['inpool'] for r in rows]):.1%} of gold tables fall inside it, which is the "
          f"ceiling on\n        recall for BOTH arms.")
    d = np.array([r["rec_c"] - r["rec_i"] for r in rows])
    rc = np.array([r["rec_c"] for r in rows]); ri = np.array([r["rec_i"] for r in rows])
    print(f"\n  {'stratum':<22}{'n':>6}{'db':>4}{'indep':>8}{'coupled':>9}{'gain':>9}"
          f"   clustered 95%        verdict")
    conn = np.array([r["conn"] for r in rows])
    for lab, m in (("all queries", np.ones(len(rows), bool)),
                   ("gold connected", conn), ("gold disconnected", ~conn)):
        if m.sum() < 15:
            print(f"  {lab:<22}{int(m.sum()):>6}  too small"); continue
        lo, hi = _boot(db, np.where(m, d, np.nan))
        print(f"  {lab:<22}{int(m.sum()):>6}{len(np.unique(db[m])):>4}{ri[m].mean():>8.3f}"
              f"{rc[m].mean():>9.3f}{d[m].mean():>+9.4f}   [{lo:+.4f}, {hi:+.4f}]    {_vd(lo, hi)}")
    # The CLAIM is that the two strata differ, so the verdict has to come from their difference
    # rather than from one resolving while the other does not.
    if conn.sum() >= 15 and (~conn).sum() >= 15:
        a = np.where(conn, d, np.nan)
        b = np.where(~conn, d, np.nan)
        rng = np.random.RandomState(0); uq = np.unique(db)
        idx = {x: np.where(db == x)[0] for x in uq}
        o = np.empty(20000)
        for t in range(20000):
            j = np.concatenate([idx[x] for x in rng.choice(uq, len(uq), True)])
            o[t] = np.nanmean(a[j]) - np.nanmean(b[j])
        v = o[np.isfinite(o)]
        lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) >= 0.9 * len(o)
                  else (np.nan, np.nan))
        print(f"  {'CONDITION (conn - disc)':<22}{'':>6}{'':>4}{'':>8}{'':>9}"
              f"{np.nanmean(a) - np.nanmean(b):>+9.4f}   [{lo:+.4f}, {hi:+.4f}]    {_vd(lo, hi)}")

    print(f"\n  CONTAINMENT at a fixed budget (whole gold set retained)")
    print(f"  {'budget':<10}{'indep':>8}{'coupled':>9}{'gain':>9}   clustered 95%        verdict")
    for k in (5, 8, 10, 12, 16):
        cc = np.array([_contain(r["mc"], r["gidx"], k) for r in rows])
        ci = np.array([_contain(r["mi"], r["gidx"], k) for r in rows])
        lo, hi = _boot(db, cc - ci)
        print(f"  k={k:<8}{ci.mean():>8.3f}{cc.mean():>9.3f}{(cc - ci).mean():>+9.4f}"
              f"   [{lo:+.4f}, {hi:+.4f}]    {_vd(lo, hi)}")

    print(f"\n  PER DATABASE (recall gain)")
    for d_ in sorted(set(db.tolist())):
        m = db == d_
        print(f"    {d_:<26}{int(m.sum()):>5} q  {rows[int(np.where(m)[0][0])]['nt']:>3} tbl"
              f"  indep {ri[m].mean():.3f}  coupled {rc[m].mean():.3f}  {d[m].mean():+.4f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predict"
    {"fit": cmd_fit, "predict": cmd_predict}[cmd]()
