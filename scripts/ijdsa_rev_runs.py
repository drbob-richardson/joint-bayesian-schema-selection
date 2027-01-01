"""IJDSA revision runs (round-1 reviews). Claim-integrity and reviewer-requested experiments.

    ./.venv/bin/python scripts/ijdsa_rev_runs.py <mode> <bird|spider|bird11|spider_full|bird_full>

SCALE. `spider_full` (159 databases) and `bird_full` (72) answer reviewer A's M6. Both are
DDL-only by necessity, so both must be run with DDL=1 and compared against `ddl` on their dev-split
counterpart, never against `xfit`. Both also need more Adam steps than the submitted 300/250 to
converge: see MAP_STEPS and LODO_STEPS below.

modes
  xfit    cross-fit protocol. Arms: independent-asfit (the SUBMITTED baseline, beta zeroed on the
          coupled fit), refit-full (the FAIR baseline, beta held at 0 during fitting), plugin
          (hierarchical MAP), predictive (full posterior predictive). Dumps conditioning covariates.
  lodo    the same under true leave-one-database-out.
  sweep   beta swept on a grid with the intercept REFIT at every point, plus the Jensen gap of the
          softplus random-effect parameterisation.
  recal   beta selected on an inner split of the training fold, and post-hoc affine/temperature
          recalibration of the marginals. Neither touches the test fold.
  unary   M8. A STRONG independent baseline that gets graph-derived NODE features (degree,
          articulation, 2-hop size) but no coupling, against the coupled model. Tests whether the
          gain is about joint structure or merely about graph information.
  ddl     reviewer B's DDL-only ablation: the value-match feature zeroed, everything else equal.

env
  MIN_GOLD=1   include single-table questions (M7). Default 2 = the submitted setting.
  HB_K         Laplace draws (default 25 xfit / 20 lodo).
  MAP_STEPS    Adam steps for the cross-fit MAP fits. Default 300 = the submitted setting.
  LODO_STEPS   the same under leave-database-out. Default 250 = the submitted setting.
  LODO_FOLDS=k hold k databases out at a time. Unset keeps true leave-ONE-database-out, which at
               159 databases would be 159 refits; 12 was used for the scale-up runs.

Dumps land in paper/2-subgraph-ijdsa/reviews/runs/<mode>[_sg1]_<dataset>.npz.
Analyse with scripts/ijdsa_rev_analyse.py.
"""
from __future__ import annotations
import collections
import json
import os, sys, time, zlib
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model, ece, marg_scores

OUTDIR = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "reviews", "runs")


# ---------------------------------------------------------------- graph helpers
def articulation(nn, edges):
    """Tarjan articulation points of the schema graph."""
    adj = {i: [] for i in range(nn)}
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)
    disc, low, par = [-1] * nn, [0] * nn, [-1] * nn
    out, timer = set(), [0]
    for s in range(nn):
        if disc[s] != -1:
            continue
        stack = [(s, iter(adj[s]))]
        disc[s] = low[s] = timer[0]; timer[0] += 1; kids = 0
        while stack:
            v, it = stack[-1]
            adv = next(it, None)
            if adv is None:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[v])
                    if par[u] != -1 and low[v] >= disc[u]:
                        out.add(u)
                continue
            if disc[adv] == -1:
                par[adv] = v
                if v == s:
                    kids += 1
                disc[adv] = low[adv] = timer[0]; timer[0] += 1
                stack.append((adv, iter(adj[adv])))
            elif adv != par[v]:
                low[v] = min(low[v], disc[adv])
        if kids > 1:
            out.add(s)
    return out


def node_features(o):
    """Graph-derived UNARY features: no coupling, but full knowledge of the FK graph."""
    tbls, edges, nn = o["tbls"], o["edges"], len(o["tbls"])
    deg = np.zeros(nn); adj = {i: set() for i in range(nn)}
    for i, j in edges:
        deg[i] += 1; deg[j] += 1; adj[i].add(j); adj[j].add(i)
    art = articulation(nn, edges)
    twohop = np.array([len(adj[i] | {w for v in adj[i] for w in adj[v]} - {i}) for i in range(nn)])
    return np.column_stack([deg, deg / max(deg.max(), 1.0),
                            np.array([1.0 if i in art else 0.0 for i in range(nn)]),
                            twohop / max(twohop.max(), 1.0)])


def xenc_feature(out, ds):
    """Cross-encoder unary score per (question, table), z-scored like the other features.

    Reviewer A's M8 asks for a cross-encoder in the style of RESDSQL. Scores come from
    scripts/ijdsa_rev_xenc.py (ms-marco-MiniLM-L-6-v2, zero-shot) and are cached in
    data/xenc_<ds>.json. build_features standardizes phi globally, so this column is
    standardized the same way to keep the prior on theta comparable across features.
    """
    import json
    path = os.path.join(R.ROOT, "data", f"xenc_{ds}.json")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run: python scripts/ijdsa_rev_xenc.py {ds}")
    cache = json.load(open(path))["scores"]
    cols = []
    for o in out:
        k = f'{o["db"]}||{o["q"]}'
        v = cache.get(k)
        if v is None or len(v) != len(o["tbls"]):
            raise SystemExit(f"xenc cache does not align for {k!r}")
        cols.append(np.array(v, dtype=float))
    allv = np.concatenate(cols)
    mu, sd = allv.mean(), allv.std() + 1e-9
    return [(c - mu) / sd for c in cols]


def grouped_fold(out, seed=0):
    """Cross-fit folds grouped so no gold table subset appears in both train and test.

    REPRODUCIBILITY FIX, 29 Dec 2026. This used to seed the per-database permutation from
    `abs(hash(db))`, and Python randomizes str hashing per process, so every invocation drew a
    DIFFERENT grouped split and `tmpl_<ds>.npz` recorded one arbitrary draw. The dumps committed
    on 28 Dec cannot be reproduced. The seed is now crc32 of the database name mixed with an
    explicit `seed`, which is stable across processes, and TMPL_SEED selects the draw so the
    split-to-split spread can be measured rather than assumed (scripts/ijdsa_rev_tmpl_seeds.py).

    Reviewer B comment 2: the submitted DS cross-fit splits queries within a database at
    random, "allowing near-duplicate schema-selection signatures to appear in both training
    and test folds". B names grouping by SQL template or by gold table subset. build_features
    keeps the gold set but not the SQL string, so the key here is (database, gold set), which
    is the stricter of the two for this model's purpose: the gold set IS what is predicted.

    Grouping is done WITHIN each database, not globally. A first attempt permuted all groups
    together and put 5 of Spider's 20 databases entirely in one fold, which silently turned
    17% of the Spider queries into leave-one-database-out and made the degradation look like
    evidence about the model when it was evidence about the split. Balancing per database
    keeps every database with two or more groups present in both folds, so the protocol stays
    database-seen and the only thing that changes is the leakage B asked about.
    """
    by_db = {}
    for i, o in enumerate(out):
        by_db.setdefault(o["db"], {}).setdefault(frozenset(o["gold"]), []).append(i)
    fold, ngroups, unsplittable = {}, 0, []
    for db in sorted(by_db):
        groups = by_db[db]
        keys = sorted(groups, key=lambda k: sorted(k))
        ngroups += len(keys)
        if len(keys) < 2:
            unsplittable.append((db, sum(len(v) for v in groups.values())))
        s = (zlib.crc32(db.encode()) ^ (seed * 2654435761)) % (2 ** 31)
        perm = np.random.RandomState(s).permutation(len(keys))
        load = [0, 0]
        for gi in perm:
            k = keys[gi]; f = 0 if load[0] <= load[1] else 1
            for i in groups[k]:
                fold[i] = f
            load[f] += len(groups[k])
    nb = sum(1 for db in by_db
             if len({fold[i] for i, o in enumerate(out) if o["db"] == db}) == 2)
    print(f"  [tmpl] {ngroups} (db, gold-set) groups over {len(out)} queries, grouped WITHIN "
          f"database; {nb}/{len(by_db)} databases in both folds")
    if unsplittable:
        print(f"         {len(unsplittable)} database(s) have a single gold-set group and "
              f"cannot be split: {unsplittable}")
    return fold


def covars(M, qi, mbase, Pf):
    o = M.out[qi]; tbls, edges = o["tbls"], o["edges"]
    gs = {k for k, t in enumerate(tbls) if t in o["gold"]}
    goldspan = sum(1 for (i, j) in edges if i in gs and j in gs)          # ORACLE
    B = max(int((mbase >= 0.5).sum()), 1)
    rk = {t: r for r, t in enumerate(np.argsort(-mbase))}
    gate = sum(1 for (i, j) in edges if (rk[i] < B <= rk[j]) or (rk[j] < B <= rk[i]))  # PRED-TIME
    a = (o["phi_t"] @ M.unpack(Pf)[0]).detach().numpy()
    return dict(qi=qi, ntbl=len(tbls), nedge=len(edges), ngold=len(o["gold"]),
                goldspan=goldspan, gate=gate, budget=B, minunary=float(np.min(a[sorted(gs)])))


def qmetrics(M, qi, pavg, m, store, dbi_v):
    o = M.out[qi]; tbls = o["tbls"]
    gb = np.array([1.0 if t in o["gold"] else 0.0 for t in tbls])
    mc = np.clip(m, 1e-9, 1 - 1e-9)
    store["conf"].extend(m.tolist()); store["hit"].extend(gb.tolist())
    # Per-TABLE database label. conf/hit are per table while db is per query, so a clustered
    # interval on anything derived from conf/hit needs its own cluster vector.
    store["tdb"].extend([dbi_v] * len(tbls))
    sel = {tbls[i] for i in np.argsort(-m)[:len(o["gold"])]}
    store["qrec"].append(len(o["gold"] & sel) / len(o["gold"]))
    ss = {tbls[i] for i in range(len(tbls)) if m[i] >= 0.5} or {tbls[int(np.argmax(m))]}
    store["qprec"].append(len(o["gold"] & ss) / len(ss))
    store["qbrier"].append(float(np.mean((mc - gb) ** 2)))
    store["qll"].append(float(-np.mean(gb * np.log(mc) + (1 - gb) * np.log(1 - mc))))
    store["qlp"].append(float(np.log(pavg[o["gidx"]] + 1e-300)))
    # The two joint columns of Table 4 that only existed at development scale. MAP accuracy is
    # whether the single most probable SUBSET is the gold subset. Expected Hamming loss needs no
    # sum over configurations: E|x_t - g_t| = g_t(1 - m_t) + (1 - g_t)m_t summed over tables is
    # exact for any joint whose marginals are m, so it is read off the marginals.
    store["qmap"].append(1.0 if int(np.argmax(pavg)) == o["gidx"] else 0.0)
    store["qham"].append(float(np.sum(gb * (1.0 - m) + (1.0 - gb) * m)))
    order = np.argsort(-pavg); cum = np.cumsum(pavg[order])
    k = int(np.searchsorted(cum, 0.90) + 1)
    store["qsz"].append(k); store["qcov"].append(1.0 if o["gidx"] in order[:k] else 0.0)
    store["db"].append(dbi_v)


QK = ("conf", "hit", "tdb", "db", "qrec", "qprec", "qbrier", "qll", "qlp", "qsz", "qcov",
      "qmap", "qham")
DUMPK = ("db", "qrec", "qprec", "qbrier", "qll", "qlp", "qsz", "qcov", "qmap", "qham",
         # conf/hit/tdb are PER TABLE, so these arrays are longer than the rest. They are
         # needed for any decomposition of a marginal proper score into calibration and
         # sharpness, which per-query aggregates cannot recover.
         "conf", "hit", "tdb")


def dump_meta():
    """Provenance stamped into every dump: code state and the flags that change the model.

    Three times in one session a comparison was made between a dump written today and one written
    three weeks earlier under different code or a different feature set, and each time it was
    caught by hand only after the numbers had been quoted. A dump that cannot say when and how it
    was produced cannot be safely compared with another, so every dump now says.
    """
    import subprocess
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=R.ROOT,
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        sha = "unknown"
    flags = {"CENTERED": R.CENTERED[0], "SIGNED": R.SIGNED[0], "LINK": R.LINK[0],
             "PAIRSTAT": R.PAIRSTAT[0], "CONN": R.CONN[0], "ETYPE": R.ETYPE[0],
             "DBCOV": R.DBCOV[0], "ETA": R.ETA[0], "BPRIOR": R.BPRIOR[0],
             "B0MEAN": R.B0MEAN[0], "SBPRIOR": R.SBPRIOR[0]}
    env = {k: os.environ.get(k) for k in
           ("DDL", "TMPL", "CONN", "CENTERED", "DBCOV", "EMB", "MIN_GOLD", "PROTO", "XENC",
            "DEDUP_EDGES", "HB_K", "HB_PRIOR", "LODO_FOLDS", "LODO_STEPS", "MAP_STEPS",
            "TMPL_SEED")}
    return np.array([json.dumps({"git": sha, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                 time.gmtime()),
                                 "flags": flags, "env": env}, sort_keys=True)])


def report(name, s):
    e, b, l = marg_scores(s["conf"], s["hit"])
    print(f"  {name:<22}{e:>7.3f}{b:>8.3f}{l:>9.3f}{np.mean(s['qrec']):>8.3f}"
          f"{np.mean(s['qprec']):>7.3f}{np.mean(s['qlp']):>10.3f}{np.mean(s['qsz']):>9.1f}"
          f"{np.mean(s['qcov']):>7.2f}")


def header():
    print(f"  {'arm':<22}{'ECE':>7}{'Brier':>8}{'logloss':>9}{'recall':>8}{'prec':>7}"
          f"{'joint-lp':>10}{'90%-set':>9}{'cov':>7}")


# ---------------------------------------------------------------- modes
def run_xfit(M, fold, dbi, dump, nfeat=None):
    K = int(os.environ.get("HB_K", "25"))
    ARMS = ("independent-asfit", "refit-full", "plugin", "predictive")
    acc = {a: {k: [] for k in QK} for a in ARMS}
    cv = {k: [] for k in ("qi", "ntbl", "nedge", "ngold", "goldspan", "gate", "budget", "minunary")}
    for te in (0, 1):
        tr = [i for i in range(M.n) if fold[i] != te]
        # MAP_STEPS, the cross-fit twin of LODO_STEPS. 300 (fit_map's default) is the submitted
        # setting and converges at 8-20 databases. At 72 (bird_full) it leaves |grad| near 10 and
        # the refit arm's Hessian indefinite, so laplace_samples raises rather than hand back
        # meaningless draws; 600 brings |grad| to 1.1 with a positive-definite Hessian. Past 900
        # Adam oscillates and |grad| climbs again, so this is converge-then-stop, not more-is-better.
        ST = int(os.environ.get("MAP_STEPS", "300"))
        R.BETA_OFF[0] = False
        Pm = M.fit_map(tr, steps=ST); Ps = M.laplace_samples(Pm, tr, k=K)
        R.BETA_OFF[0] = True
        Pf = M.fit_map(tr, steps=ST); Psf = M.laplace_samples(Pf, tr, k=K)
        R.BETA_OFF[0] = False
        print(f"    fold {te}: mean alpha_d coupled {M.unpack(Pm)[6].mean():+.3f}"
              f"  refit {M.unpack(Pf)[6].mean():+.3f}", flush=True)
        for qi in range(M.n):
            if fold[qi] != te:
                continue
            mb = None
            for nm, smp, bz, off in (("independent-asfit", Ps, True, False),
                                     ("refit-full", Psf, True, True),
                                     ("plugin", [Pm], False, False),
                                     ("predictive", Ps, False, False)):
                R.BETA_OFF[0] = off
                pavg, m = M.predict_dist(smp, qi, beta_zero=bz)
                R.BETA_OFF[0] = False
                if nm == "refit-full":
                    mb = m
                qmetrics(M, qi, pavg, m, acc[nm], dbi[M.out[qi]["db"]])
            c = covars(M, qi, mb, Pf)
            for k in cv:
                cv[k].append(c[k])
    print(f"\n  cross-fit (K={K}):"); header()
    for a in ARMS:
        report(a, acc[a])
    np.savez(dump, **{f"{a}|{k}": np.array(acc[a][k]) for a in ARMS for k in DUMPK},
             **{f"cv|{k}": np.array(cv[k]) for k in cv}, meta=dump_meta())
    print(f"  dumped {M.n} queries to {dump}")


def _marg_brier(M, P, idx):
    """Marginal Brier of a single fit over a query list. The selection criterion."""
    se, cnt = 0.0, 0
    for qi in idx:
        o = M.out[qi]
        _, m = M.predict_dist([P], qi)
        y = np.array([1.0 if t in o["gold"] else 0.0 for t in o["tbls"]])
        se += float(((m - y) ** 2).sum()); cnt += len(y)
    return se / max(cnt, 1)


def run_select(M, fold, dbi, dump, knobs):
    """Cross-fit with a scalar knob chosen on an INNER split of each training fold.

    This is the honest version of the section 5.3 protocol, generalised. The knob never sees the
    outer test fold: inside each training fold the queries are halved, the knob is chosen by
    marginal Brier on the held-back half, and the model is then REFIT on the whole training fold
    at the chosen value. Reporting a knob tuned on the test fold would be the exact leakage
    reviewer B's comment 2 objects to elsewhere, so the inner split is the point of this mode.

    The beta = 0 baseline arms are refit at the SAME chosen knob, so the comparison stays paired."""
    K = int(os.environ.get("HB_K", "25"))
    ARMS = ("independent-asfit", "refit-full", "plugin", "predictive")
    acc = {a: {k: [] for k in QK} for a in ARMS}
    cv = {k: [] for k in ("qi", "ntbl", "nedge", "ngold", "goldspan", "gate", "budget", "minunary")}
    chosen = []
    for te in (0, 1):
        tr = [i for i in range(M.n) if fold[i] != te]
        rng = np.random.RandomState(1000 + te)
        perm = rng.permutation(len(tr))
        iva = [tr[i] for i in perm[: len(perm) // 2]]
        itr = [tr[i] for i in perm[len(perm) // 2:]]
        # Coordinate-wise selection: sweep each knob in turn, holding the others at their
        # current value. One pass. Cheaper than a product grid and sufficient here, since the
        # two prior knobs act on different parameters (the level of beta, and its spread).
        picked = []
        for knob, grid, label in knobs:
            scores = []
            for g in grid:
                knob[0] = g
                Pi = M.fit_map(itr)
                scores.append(_marg_brier(M, Pi, iva))
                print(f"    fold {te}  {label}={g:<7} inner-val marginal Brier {scores[-1]:.5f}",
                      flush=True)
            knob[0] = grid[int(np.argmin(scores))]
            picked.append(f"{label}={knob[0]}")
        chosen.append(" ".join(picked))
        print(f"    fold {te}  CHOSEN {' '.join(picked)}", flush=True)
        R.BETA_OFF[0] = False
        Pm = M.fit_map(tr); Ps = M.laplace_samples(Pm, tr, k=K)
        R.BETA_OFF[0] = True
        Pf = M.fit_map(tr); Psf = M.laplace_samples(Pf, tr, k=K)
        R.BETA_OFF[0] = False
        for qi in range(M.n):
            if fold[qi] != te:
                continue
            mb = None
            for nm, smp, bz, off in (("independent-asfit", Ps, True, False),
                                     ("refit-full", Psf, True, True),
                                     ("plugin", [Pm], False, False),
                                     ("predictive", Ps, False, False)):
                R.BETA_OFF[0] = off
                pavg, m = M.predict_dist(smp, qi, beta_zero=bz)
                R.BETA_OFF[0] = False
                if nm == "refit-full":
                    mb = m
                qmetrics(M, qi, pavg, m, acc[nm], dbi[M.out[qi]["db"]])
            c = covars(M, qi, mb, Pf)
            for k in cv:
                cv[k].append(c[k])
    print(f"\n  cross-fit, knobs chosen per fold on an inner split "
          f"(chosen: {chosen}, K={K}):")
    header()
    for a in ARMS:
        report(a, acc[a])
    np.savez(dump, **{f"{a}|{k}": np.array(acc[a][k]) for a in ARMS for k in DUMPK},
             **{f"cv|{k}": np.array(cv[k]) for k in cv}, meta=dump_meta(),
             chosen=np.array(chosen, dtype=object).astype(str))
    print(f"  dumped {M.n} queries to {dump}")


def _pop_brier(M, P_samples, idx, K):
    """Marginal Brier scored with the UNSEEN-DATABASE predictive, the deployment arm."""
    se, cnt = 0.0, 0
    for qi in idx:
        o = M.out[qi]
        zd = torch.randn(K, 2, generator=torch.Generator().manual_seed(1000 + qi))
        _, m = M.predict_dist_pop(P_samples, qi, zd)
        y = np.array([1.0 if t in o["gold"] else 0.0 for t in o["tbls"]])
        se += float(((m - y) ** 2).sum()); cnt += len(y)
    return se / max(cnt, 1)


def run_select_lodo(M, dbs, dbi, dump, knobs):
    """LODO with the knob chosen on an inner DATABASE holdout inside each training set.

    The outer question is generalisation to an unseen database, so the inner criterion is the same
    thing: for each held-out database, one of the remaining databases is held back, the knob is
    chosen by marginal Brier from the unseen-database predictive on it, and the model is refit on
    all training databases at the chosen value. The test database never enters selection.

    The inner fit uses fewer steps than the outer one; it ranks the grid, it is not reported."""
    K = int(os.environ.get("HB_K", "20"))
    KS = 8
    ARMS = ("independent-asfit", "independent-refit", "plugin-mean", "predictive")
    acc = {a: {k: [] for k in QK} for a in ARMS}
    cv = {k: [] for k in ("qi", "ntbl", "nedge", "ngold", "goldspan", "gate", "budget", "minunary")}
    chosen = []
    for hi, hd in enumerate(dbs):
        tr = [i for i in range(M.n) if M.out[i]["db"] != hd]
        te = [i for i in range(M.n) if M.out[i]["db"] == hd]
        if not te:
            continue
        inner = dbs[(hi + 1) % len(dbs)]
        if inner == hd:
            inner = dbs[(hi + 2) % len(dbs)]
        itr = [i for i in tr if M.out[i]["db"] != inner]
        iva = [i for i in tr if M.out[i]["db"] == inner]
        picked = []
        for knob, grid, label in knobs:
            scores = []
            for g in grid:
                knob[0] = g
                Pi = M.fit_map(itr, steps=150)
                # Rank grid points with the MAP repeated KS times rather than Laplace draws. What
                # these knobs move out of domain is the average over the RANDOM EFFECT z_d drawn
                # from its prior, which is where the Jensen gap lives; parameter uncertainty is
                # second order for ranking and a 150-step fit's Hessian is not trustworthy.
                Si = [Pi] * KS
                scores.append(_pop_brier(M, Si, iva, KS))
            knob[0] = grid[int(np.argmin(scores))]
            picked.append(f"{label}={knob[0]}")
        chosen.append(" ".join(picked))
        R.BETA_OFF[0] = False
        Pm = M.fit_map(tr, steps=250); Ps = M.laplace_samples(Pm, tr, k=K)
        R.BETA_OFF[0] = True
        Pf = M.fit_map(tr, steps=250); Psf = M.laplace_samples(Pf, tr, k=K)
        R.BETA_OFF[0] = False
        print(f"    held out {hd:<26} inner {inner:<22} {' '.join(picked):<28} "
              f"n_test {len(te):>4}", flush=True)
        for qi in te:
            zd = torch.randn(K, 2, generator=torch.Generator().manual_seed(1000 + qi))
            mb = None
            for nm, smp, bz, me in (("independent-asfit", Ps, True, False),
                                    ("independent-refit", Psf, True, False),
                                    ("plugin-mean", Ps, False, True),
                                    ("predictive", Ps, False, False)):
                pavg, m = M.predict_dist_pop(smp, qi, zd, beta_zero=bz, mean_effect=me)
                if nm == "independent-refit":
                    mb = m
                qmetrics(M, qi, pavg, m, acc[nm], dbi[M.out[qi]["db"]])
            c = covars(M, qi, mb, Pf)
            for k in cv:
                cv[k].append(c[k])
    print(f"\n  LODO, knobs chosen per fold on an inner database holdout "
          f"(chosen: {chosen}):")
    header()
    for a in ARMS:
        report(a, acc[a])
    np.savez(dump, **{f"{a}|{k}": np.array(acc[a][k]) for a in ARMS for k in DUMPK},
             **{f"cv|{k}": np.array(cv[k]) for k in cv}, meta=dump_meta(),
             chosen=np.array(chosen, dtype=object).astype(str))
    print(f"  dumped {len(cv['qi'])} queries to {dump}")


def _db_folds(M, dbs, nfold):
    """Partition databases into nfold groups, balanced by QUERY COUNT.

    Leave-one-database-out is 159 fits on the full Spider corpus, which is hours. Leave-MANY-out
    answers the same question, generalisation to a database never seen in training, at 1/nfold the
    cost: every query still gets its prediction from a model fitted without its database, and the
    database-clustered bootstrap still runs over all the databases. Folds are balanced greedily by
    query count because four of the databases hold a fifth of the queries, and an unbalanced
    partition would make one fold's training set much smaller than the others'.
    """
    cnt = collections.Counter(o["db"] for o in M.out)
    order = sorted(dbs, key=lambda d: -cnt[d])
    folds = [[] for _ in range(nfold)]
    load = [0] * nfold
    for d in order:
        j = min(range(nfold), key=lambda k: load[k])
        folds[j].append(d); load[j] += cnt[d]
    return folds, load


def run_lodo(M, dbs, dbi, dump):
    K = int(os.environ.get("HB_K", "20"))
    # LODO_FOLDS=k holds out k databases at a time instead of one. Unset keeps true LODO.
    NF = int(os.environ.get("LODO_FOLDS", "0"))
    if NF > 0:
        groups, load = _db_folds(M, dbs, NF)
        print(f"  [lodo] LEAVE-MANY-DATABASES-OUT: {len(dbs)} databases in {NF} folds of "
              f"{[len(g) for g in groups]} databases ({load} queries). Each query is still "
              f"predicted by a model fitted WITHOUT its database.", flush=True)
    else:
        groups = [[d] for d in dbs]
    ARMS = ("independent-asfit", "independent-refit", "plugin-mean", "predictive")
    acc = {a: {k: [] for k in QK} for a in ARMS}
    cv = {k: [] for k in ("qi", "ntbl", "nedge", "ngold", "goldspan", "gate", "budget", "minunary")}
    for grp in groups:
        hd = grp[0] if len(grp) == 1 else f"{len(grp)} dbs"
        gs = set(grp)
        tr = [i for i in range(M.n) if M.out[i]["db"] not in gs]
        te = [i for i in range(M.n) if M.out[i]["db"] in gs]
        if not te:
            continue
        R.BETA_OFF[0] = False
        # LODO_STEPS: 250 is the submitted setting and is enough at 8-20 databases. At 159 the
        # parameter vector is 328 long and 250 Adam steps leaves |grad| at 12.8 with two negative
        # Hessian eigenvalues, so the Laplace draws would be meaningless; 600 reaches |grad| 3.6
        # with a positive-definite Hessian. The jitter guard in laplace_samples catches this, but
        # the fix is to converge, not to jitter past it.
        ST = int(os.environ.get("LODO_STEPS", "250"))
        Pm = M.fit_map(tr, steps=ST); Ps = M.laplace_samples(Pm, tr, k=K)
        R.BETA_OFF[0] = True
        Pf = M.fit_map(tr, steps=ST); Psf = M.laplace_samples(Pf, tr, k=K)
        R.BETA_OFF[0] = False
        print(f"    held out {hd:<26} n_test {len(te):>4}  alpha_d coupled "
              f"{M.unpack(Pm)[6].mean():+.3f}  refit {M.unpack(Pf)[6].mean():+.3f}", flush=True)
        for qi in te:
            zd = torch.randn(K, 2, generator=torch.Generator().manual_seed(1000 + qi))
            mb = None
            for nm, smp, bz, me in (("independent-asfit", Ps, True, False),
                                    ("independent-refit", Psf, True, False),
                                    ("plugin-mean", Ps, False, True),
                                    ("predictive", Ps, False, False)):
                pavg, m = M.predict_dist_pop(smp, qi, zd, beta_zero=bz, mean_effect=me)
                if nm == "independent-refit":
                    mb = m
                qmetrics(M, qi, pavg, m, acc[nm], dbi[M.out[qi]["db"]])
            c = covars(M, qi, mb, Pf)
            for k in cv:
                cv[k].append(c[k])
    print(f"\n  leave-one-database-out ({len(dbs)} DBs, K={K}):"); header()
    for a in ARMS:
        report(a, acc[a])
    np.savez(dump, **{f"{a}|{k}": np.array(acc[a][k]) for a in ARMS for k in DUMPK},
             **{f"cv|{k}": np.array(cv[k]) for k in cv}, meta=dump_meta())
    print(f"  dumped {len(cv['qi'])} queries to {dump}")


def run_sweep(M, fold, dump):
    GRID = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.2, 1.6, 2.2]
    R.BETA_FIX[0] = None; R.BETA_OFF[0] = False
    Pall = M.fit_map(list(range(M.n)))
    _, _, b0, _, sb, _, _, beta_d = M.unpack(Pall)
    zz = torch.randn(400000, generator=torch.Generator().manual_seed(0))
    pm = torch.nn.functional.softplus(b0).item()
    pe = torch.nn.functional.softplus(b0 + sb * zz).mean().item()
    print(f"\n  [A] softplus random-effect parameterisation (fit on all queries)")
    print(f"      b0 {b0.item():+.4f}  sigma_b {sb.item():.4f}")
    print(f"      softplus(b0)                  = {pm:.4f}   <- plug-in / population mean")
    print(f"      E_z[softplus(b0 + sigma_b z)] = {pe:.4f}   <- what the predictive averages")
    print(f"      Jensen gap = {pe - pm:+.4f}  ({100*(pe/max(pm,1e-9)-1):+.1f}% stronger coupling)")
    print(f"      fitted beta_d: mean {beta_d.mean():.4f} min {beta_d.min():.4f} max {beta_d.max():.4f}")
    print(f"\n  [B] beta sweep, intercept refit at every grid point")
    print(f"      {'beta':>6}{'ECE':>9}{'Brier':>9}{'logloss':>10}{'joint-lp':>11}{'recall':>9}"
          f"{'90%-set':>9}{'cov':>7}")
    rows = []
    for bv in GRID:
        s = {k: [] for k in QK}
        for te in (0, 1):
            tr = [i for i in range(M.n) if fold[i] != te]
            R.BETA_FIX[0] = bv
            Pm = M.fit_map(tr)
            for qi in range(M.n):
                if fold[qi] == te:
                    pavg, m = M.predict_dist([Pm], qi)
                    qmetrics(M, qi, pavg, m, s, 0)
        e, b, l = marg_scores(s["conf"], s["hit"])
        rows.append((bv, e, b, l, np.mean(s["qlp"]), np.mean(s["qrec"]),
                     np.mean(s["qsz"]), np.mean(s["qcov"])))
        print(f"      {bv:>6.2f}{e:>9.4f}{b:>9.4f}{l:>10.4f}{np.mean(s['qlp']):>11.4f}"
              f"{np.mean(s['qrec']):>9.4f}{np.mean(s['qsz']):>9.1f}{np.mean(s['qcov']):>7.2f}",
              flush=True)
    R.BETA_FIX[0] = None
    r = np.array(rows)
    print(f"\n      beta minimising ECE           : {r[np.argmin(r[:,1]),0]:.2f}")
    print(f"      beta minimising Brier         : {r[np.argmin(r[:,2]),0]:.2f}")
    print(f"      beta minimising logloss       : {r[np.argmin(r[:,3]),0]:.2f}")
    print(f"      beta maximising joint log-pred: {r[np.argmax(r[:,4]),0]:.2f}")
    print(f"      beta maximising recall        : {r[np.argmax(r[:,5]),0]:.2f}")
    np.savez(dump, rows=r, jensen=np.array([b0.item(), sb.item(), pm, pe,
                                            float(beta_d.mean())]))
    print(f"  dumped sweep to {dump}")


def run_recal(M, fold, dbi, dump):
    GRID = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.2]
    EPS = 1e-6
    rng0 = np.random.RandomState(0)

    def lg(p):
        p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))

    def fit_cal(m, y, mode):
        x = torch.tensor(lg(m)); t = torch.tensor(y)
        a = torch.zeros((), requires_grad=True); b = torch.zeros((), requires_grad=True)
        opt = torch.optim.Adam([a] if mode == "temp" else [a, b], lr=0.05)
        for _ in range(600):
            opt.zero_grad()
            z = torch.exp(a) * x + (0.0 if mode == "temp" else b)
            torch.nn.functional.binary_cross_entropy_with_logits(z, t).backward(); opt.step()
        return float(torch.exp(a)), (0.0 if mode == "temp" else float(b))

    def apply_cal(m, ab):
        return 1.0 / (1.0 + np.exp(-(ab[0] * lg(m) + ab[1])))

    ARMS = {"beta0": 0.0, "fitted": None, "beta0.7": 0.7}
    res = {}
    for an, bv in ARMS.items():
        st = {k: [] for k in ("br_raw", "ll_raw", "br_tmp", "ll_tmp", "br_aff", "ll_aff",
                              "rc", "lp", "db", "chosen")}
        eces = []
        for te in (0, 1):
            tr = [i for i in range(M.n) if fold[i] != te]
            tea = [i for i in range(M.n) if fold[i] == te]
            perm = rng0.permutation(len(tr)); half = len(tr) // 2
            itr = [tr[i] for i in perm[:half]]; iva = [tr[i] for i in perm[half:]]
            # choose beta on the inner split when the arm is "select by marginal Brier"
            use = bv
            R.BETA_FIX[0] = bv
            Pi = M.fit_map(itr)
            Mv, Yv = [], []
            for qi in iva:
                o = M.out[qi]
                _, m = M.predict_dist([Pi], qi)
                Mv.append(m); Yv.append([1.0 if t in o["gold"] else 0.0 for t in o["tbls"]])
            mv = np.concatenate(Mv); yv = np.concatenate([np.array(y) for y in Yv])
            ab_t = fit_cal(mv, yv, "temp"); ab_a = fit_cal(mv, yv, "affine")
            R.BETA_FIX[0] = use
            Pm = M.fit_map(tr)
            R.BETA_FIX[0] = None
            C = {"raw": [[], []], "tmp": [[], []], "aff": [[], []]}
            for qi in tea:
                o = M.out[qi]
                pavg, m = M.predict_dist([Pm], qi)
                gb = np.array([1.0 if t in o["gold"] else 0.0 for t in o["tbls"]])
                for tag, mm in (("raw", m), ("tmp", apply_cal(m, ab_t)), ("aff", apply_cal(m, ab_a))):
                    mc = np.clip(mm, EPS, 1 - EPS)
                    st[f"br_{tag}"].append(float(np.mean((mc - gb) ** 2)))
                    st[f"ll_{tag}"].append(float(-np.mean(gb*np.log(mc) + (1-gb)*np.log(1-mc))))
                    C[tag][0].extend(mc.tolist()); C[tag][1].extend(gb.tolist())
                st["rc"].append(float(gb[np.argsort(-m)[:len(o["gold"])]].sum() / len(o["gold"])))
                st["lp"].append(float(np.log(pavg[o["gidx"]] + 1e-300)))
                st["db"].append(dbi[o["db"]]); st["chosen"].append(-1.0 if bv is None else bv)
            eces.append([ece(*C[t]) for t in ("raw", "tmp", "aff")])
            print(f"    [{an}] fold {te}: temp slope {ab_t[0]:.3f} | affine slope {ab_a[0]:.3f} "
                  f"shift {ab_a[1]:+.3f}", flush=True)
        res[an] = {k: np.array(v) for k, v in st.items()}
        res[an]["ece"] = np.array(eces).mean(0)
    print(f"\n  {'arm':<9}{'cal':<8}{'Brier':>9}{'logloss':>10}{'ECE':>8}{'recall':>9}{'joint-lp':>10}")
    for a in ARMS:
        d = res[a]
        for i, (c, bk, lk) in enumerate((("raw","br_raw","ll_raw"), ("temp","br_tmp","ll_tmp"),
                                         ("affine","br_aff","ll_aff"))):
            print(f"  {a:<9}{c:<8}{d[bk].mean():>9.4f}{d[lk].mean():>10.4f}{d['ece'][i]:>8.4f}"
                  f"{d['rc'].mean():>9.4f}{d['lp'].mean():>10.4f}")
    np.savez(dump, **{f"{a}|{k}": v for a, d in res.items() for k, v in d.items()})
    print(f"  dumped recal to {dump}")


FEATURE_ENV = ("DDL", "DEDUP_EDGES", "EMB", "MIN_GOLD", "TMPL", "TMPL_SEED",
               "CONN", "CENTERED", "DBCOV", "PROTO", "LODO_FOLDS", "XENC")


def guard_overwrite(dump):
    """Refuse to overwrite a dump that was produced under DIFFERENT result-affecting settings.

    WHY. The dump name does not encode every setting. DDL=1 in particular leaves the tag alone, so
    `DDL=1 ... unary bird` writes to unary_bird.npz, the same file the full-feature M8 run writes,
    and the older dump is gone with no trace. That has now cost two separate re-runs: once on
    unary_spider, where a ten-feature model at 20 databases was compared against a nine-feature one
    at 159, and once on unary_bird. Provenance stamping makes the mismatch DETECTABLE afterwards;
    this makes the destruction not happen in the first place.

    Only settings that change the result are compared. Step counts (MAP_STEPS, LODO_STEPS) and
    draw counts (HB_K) are deliberately excluded: they are convergence settings, and a fit that has
    converged is the same fit. Dumps with no meta block predate stamping and cannot be checked, so
    they are reported and allowed through; recover their settings with ijdsa_rev_prov.py.

    OVERWRITE=1 proceeds anyway, which is the right thing when the replacement is intentional.
    """
    if os.environ.get("OVERWRITE") == "1" or not os.path.exists(dump):
        return
    try:
        z = np.load(dump, allow_pickle=True)
        if "meta" not in z.files:
            print(f"  [guard] {os.path.basename(dump)} exists but predates provenance stamping;"
                  f" cannot verify what it holds. Overwriting.")
            return
        m = z["meta"].item()
        old = (json.loads(m) if isinstance(m, str) else m).get("env", {})
    except Exception as e:                       # a corrupt dump should not block a fresh run
        print(f"  [guard] could not read provenance of {os.path.basename(dump)} ({e}). Overwriting.")
        return
    cur = {k: os.environ.get(k) for k in FEATURE_ENV}
    diff = {k: (old.get(k), cur[k]) for k in FEATURE_ENV if old.get(k) != cur[k]}
    if not diff:
        return
    lines = "\n".join(f"      {k:<12} on disk {o!r:<8} now {n!r}" for k, (o, n) in sorted(diff.items()))
    raise SystemExit(
        f"\n  REFUSING TO OVERWRITE {os.path.basename(dump)}\n"
        f"  It was written under different result-affecting settings:\n{lines}\n\n"
        f"  Writing here would destroy a dump that is not reproducible from this command. Either\n"
        f"  rename the existing file, or set OVERWRITE=1 if replacing it is what you intend.\n")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "xfit"
    ds = sys.argv[2] if len(sys.argv) > 2 else "bird"
    out, T, fold, dbs, dbi = R.load(ds)
    # EMB=bge swaps the encoder (reviewer B comment 5), so it must not share a dump name with
    # the OpenAI-embedding runs. An earlier version did and silently overwrote xfit_bird.npz.
    tag = (f"{mode}{'_sg1' if os.environ.get('MIN_GOLD') == '1' else ''}"
           f"{'_bge' if os.environ.get('EMB') == 'bge' else ''}"
           f"{'_conn' if os.environ.get('CONN') == '1' and mode != 'conn' else ''}"
           f"{'_ctr' if os.environ.get('CENTERED') == '1' and mode != 'centered' else ''}"
           f"{'_grp' if os.environ.get('TMPL') == '1' and mode != 'tmpl' else ''}"
           f"{'_xe' if os.environ.get('XENC') == '1' and mode != 'xenc' else ''}_{ds}")
    os.makedirs(OUTDIR, exist_ok=True)
    dump = os.path.join(OUTDIR, f"{tag}.npz")
    nfeat = R.NFEAT

    # DDL=1 applies the value-match zeroing to ANY mode, so the DDL-only feature set can be
    # combined with tmpl/centered/lodo. Needed because bird11 has no database files for three
    # of its schemas and so must always run DDL-only; a matched comparison at 8 databases
    # therefore needs DDL-only there too.
    if mode == "ddl" or os.environ.get("DDL") == "1":  # reviewer B: DDL only, value-match removed
        for o in out:
            o["phi"][:, 5] = 0.0
            o["phi_t"] = torch.tensor(o["phi"])
        print("  [ddl] value-match feature (column 5) zeroed")
    if mode == "tmpl" or os.environ.get("TMPL") == "1":
        # B-2: cross-fit grouped by gold set, no leakage across folds. TMPL=1 applies the grouped
        # fold to ANY mode, so a prior selection can be validated under the honest protocol.
        fold = grouped_fold(out, seed=int(os.environ.get("TMPL_SEED", "0")))
    if mode == "centered" or os.environ.get("CENTERED") == "1":
        # CENTERED=1 applies the centring to ANY mode so it can compose with a prior selection.
        R.CENTERED[0] = True
        print("  [centered] pair term is beta*sum (x_s - mu_s)(x_t - mu_t), mu = sigmoid(a + alpha_d);"
              "\n             beta=0 arms are untouched (the offset is proportional to beta), so the"
              "\n             independent baseline is identical to the uncentered run by construction")
    if mode == "signed":       # the softplus question: may beta_d be negative?
        R.SIGNED[0] = True
        print("  [signed] beta_d = b0 + sigma_b z, no softplus, so coupling may be NEGATIVE."
              "\n           The submitted model can only abstain (beta -> 0) on a schema whose"
              "\n           edges are uninformative; this one can repel. Watch the per-database"
              "\n           beta_d signs in the summary, and note that Prop 2 and Prop 3 need"
              "\n           beta >= 0, so they hold only where the fitted beta_d stays positive.")
    if mode == "conn" or os.environ.get("CONN") == "1":
        # CONN=1 applies the connectivity potential to ANY mode, so it can be combined with the
        # grouped split (tmpl) or the DDL feature set, exactly as DDL=1 already can.
        R.CONN[0] = True
        print("  [conn] energy gains -gamma*(components(S)-1), a reward for the selection being"
              "\n         CONNECTED. This is a GLOBAL term, so the model is no longer an"
              "\n         autologistic field and Propositions 2 and 3 do not cover it. Exact"
              "\n         enumeration is unaffected; no diffusion kernel can represent it.")
    if mode in ("dbcov", "dbcova") or os.environ.get("DBCOV") in ("1", "alpha", "both"):
        R.DBCOV[0] = ("alpha" if mode == "dbcova" or os.environ.get("DBCOV") == "alpha"
                      else "both")
        print("  [dbcov] alpha_d and beta_d are each regressed on [log n_tables, edge density]."
              "\n          A held-out database has no fitted z_d but its schema statistics ARE"
              "\n          observable, so the fixed part transfers. This is the mixed-model"
              "\n          answer to leave-one-database-out prediction.")
    if mode == "ecn":          # hub pull: weight each edge by 1/sqrt(deg_s deg_t)
        R.PAIRSTAT[0] = "ecn"
        print("  [ecn] pair statistic is sum 1/sqrt(deg_s deg_t) over selected edges, so a hub"
              "\n        table's many edges no longer dominate the count.")
    if mode == "etype":        # two couplings, split by endpoint degree
        R.ETYPE[0] = True
        print(f"  [etype] pair term is beta_d*ec + b2*echub, so hub edges (an endpoint of degree"
              f"\n          >= {R.HUBDEG[0]}) get beta_d + b2 and the rest get beta_d.")
    if mode == "explink":      # A-M2: a log-normal prior on beta_d
        R.LINK[0] = "exp"
        print("  [explink] beta_d = exp(b0 + sigma_b z), so beta_d is LOG-NORMAL across"
              "\n            databases. This is the alternative reviewer A's M2 names.")
    # M8 has two separate ways to strengthen the independent arm, and the sharpest form of the
    # comment is both at once: a real reranker AND the graph-derived node features. They used to be
    # `mode ==` branches, so only one could ever apply. XENC=1 now works on any mode the way DDL=1
    # does, and nfeat ACCUMULATES rather than being assigned, so stacking them is counted right.
    if mode == "xenc" or os.environ.get("XENC") == "1":
        for o, col in zip(out, xenc_feature(out, ds)):
            o["phi"] = np.column_stack([o["phi"], col])
            o["phi_t"] = torch.tensor(o["phi"])
        nfeat += 1
        print(f"  [xenc] appended the cross-encoder score as unary feature {nfeat}; "
              f"nfeat -> {nfeat}")
    if mode == "unary":        # M8: give the INDEPENDENT model graph node features
        for o in out:
            o["phi"] = np.column_stack([o["phi"], node_features(o)])
            o["phi_t"] = torch.tensor(o["phi"])
        nfeat += 4
        print(f"  [unary] appended 4 graph node features (degree, norm-degree, articulation, "
              f"2-hop); nfeat -> {nfeat}")

    # PROTO=lodo runs the unary/ddl feature variants under leave-one-database-out instead of
    # the cross-fit, so each variant can be checked in both protocols.
    proto = os.environ.get("PROTO", "xfit")
    # 'bprior' and 'eta' belong here too: they sweep a prior setting and support PROTO=lodo via
    # their own branch below, so without the rename a LODO sweep writes to the CROSS-FIT dump name.
    # Their existing dumps predate provenance stamping, so guard_overwrite would wave that through
    # and the cross-fit sweep would be gone.
    if mode in ('unary', 'ddl', 'xenc', 'centered', 'signed', 'conn', 'ecn', 'etype', 'explink',
                'b0mean', 'sbprior', 'priorfix', 'dbcov', 'dbcova',
                'bprior', 'eta') and proto == "lodo":
        dump = os.path.join(OUTDIR, f"{tag.replace('_' + ds, '')}_lodo_{ds}.npz")

    # Guarded HERE, not where `dump` is first built: the line above rewrites it for PROTO=lodo,
    # and guarding the pre-rewrite name checks a file this run will never touch.
    guard_overwrite(dump)

    M = Model(out, T, dbs, dbi, nfeat=nfeat)
    print(f"=== {mode} | {ds} | {M.n} queries | {len(dbs)} DBs | nfeat {nfeat} "
          f"| MIN_GOLD={os.environ.get('MIN_GOLD','2')} | proto {proto} ===")
    if mode in ('unary', 'ddl', 'xenc', 'centered', 'signed', 'conn', 'ecn', 'etype', 'explink',
                'dbcov', 'dbcova') and proto == "lodo":
        run_lodo(M, dbs, dbi, dump)   # b0mean/sbprior are NOT here: they have their own
                                      # branch below that routes to run_select_lodo instead.
    elif mode in ("xfit", "ddl", "unary", "xenc", "centered", "signed", "tmpl",
                  "conn", "ecn", "etype", "explink", "dbcov", "dbcova"):
        run_xfit(M, fold, dbi, dump, nfeat)
    elif mode == "lodo":
        run_lodo(M, dbs, dbi, dump)
    elif mode in ("b0mean", "sbprior", "priorfix", "eta", "bprior"):
        lodo = proto == "lodo"
        B0G = ([-2.971, -2.252, -1.508, -0.870, -0.433, 0.0] if not lodo
               else [-2.252, -1.508, -0.870, 0.0])
        SBG = [0.1, 0.2, 0.35, 0.5, 0.7, 1.0] if not lodo else [0.1, 0.2, 0.35, 1.0]
        knobs = {"b0mean": [(R.B0MEAN, B0G, "b0mean")],
                 "sbprior": [(R.SBPRIOR, SBG, "sbprior")],
                 # priorfix recentres the LEVEL of beta and then shrinks its SPREAD. The two act
                 # on different parameters, so one coordinate pass is enough.
                 "priorfix": [(R.B0MEAN, B0G, "b0mean"), (R.SBPRIOR, SBG, "sbprior")],
                 "eta": [(R.ETA, [0.2, 0.35, 0.5, 0.7, 0.85, 1.0], "eta")],
                 "bprior": [(R.BPRIOR, [0.1, 0.2, 0.35, 0.5, 0.7, 1.0], "bprior")]}[mode]
        if lodo:
            run_select_lodo(M, dbs, dbi, dump, knobs)
        else:
            run_select(M, fold, dbi, dump, knobs)
    elif mode == "sweep":
        run_sweep(M, fold, dump)
    elif mode == "recal":
        run_recal(M, fold, dbi, dump)
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
