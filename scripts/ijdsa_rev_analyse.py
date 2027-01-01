"""Analysis of the IJDSA revision dumps. Reads paper/2-subgraph-ijdsa/reviews/runs/*.npz.

    ./.venv/bin/python scripts/ijdsa_rev_analyse.py <command> [dataset ...]

commands
  main          headline contrasts, every arm against the FAIR refit baseline
  conditions    stratified contrasts and INTERACTION tests (the connectedness condition)
  size          the "about seven tables" crossover
  sweep         beta sweep table and the Jensen gap
  recal         nested beta selection and post-hoc recalibration
  circularity   numerical proof that the weak-gold recovery metric is definitional
  all           all of the above

Statistical conventions, applied everywhere and deliberately strict
-------------------------------------------------------------------
1. The resampling unit is the DATABASE, not the query. Queries within a database share a schema,
   a graph and a random effect, so query-level resampling understates uncertainty. The submitted
   paper used query-level resampling; reviewer M5 asked for this.
2. 20,000 bootstrap draws. Databases are drawn with replacement and EVERY query in a drawn
   database is carried.
3. A contrast is "RESOLVED" only when the 95% interval EXCLUDES zero. An interval whose bound sits
   exactly at 0.0000 is NOT resolved. (An earlier analysis used (lo>0)==(hi>0), which wrongly
   passed such intervals.)
4. In a stratified analysis a bootstrap draw can contain no queries from a stratum, giving a NaN
   mean. Those draws are DROPPED, and if fewer than 90% of draws are usable the cell is reported
   "unresolvable" rather than given a verdict. (An earlier analysis let NaN bounds read as
   resolved, which produced false positives on the small strata.)
5. Verdicts are reported for a stratified claim only via the INTERACTION (difference between
   strata). One stratum reaching significance while the other does not is not evidence of a
   condition.
"""
from __future__ import annotations
import os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "paper", "2-subgraph-ijdsa", "reviews", "runs")
B = 20000
BASE = {"xfit": "refit-full", "ddl": "refit-full", "unary": "refit-full",
        "xenc": "refit-full", "centered": "refit-full", "tmpl": "refit-full",
        "signed": "refit-full", "signed_lodo": "independent-refit",
        "eta": "refit-full", "bprior": "refit-full",
        "b0mean": "refit-full", "b0mean_lodo": "independent-refit",
        "priorfix": "refit-full", "priorfix_lodo": "independent-refit",
        "priorfix_grp": "refit-full",
        "dbcov": "refit-full", "dbcov_lodo": "independent-refit",
        "dbcova": "refit-full", "dbcova_lodo": "independent-refit",
        "ddl_grp": "refit-full",
        "unary_ddl": "refit-full", "unary_ddl_lodo": "independent-refit",
        # M8 at full strength: cross-encoder AND graph node features in the independent arm.
        "unary_xe": "refit-full", "unary_xe_lodo": "independent-refit",
        "b0mean_ctr": "refit-full", "priorfix_ctr": "refit-full",
        "sbprior": "refit-full", "sbprior_lodo": "independent-refit",
        "conn": "refit-full", "conn_lodo": "independent-refit",
        "tmpl_conn": "refit-full",
        "ecn": "refit-full", "ecn_lodo": "independent-refit",
        "etype": "refit-full", "etype_lodo": "independent-refit",
        "explink": "refit-full", "explink_lodo": "independent-refit",
        "centered_lodo": "independent-refit", "unary_lodo": "independent-refit",
        "ddl_lodo": "independent-refit", "xenc_lodo": "independent-refit",
        "lodo": "independent-refit"}
ARMS = {"xfit": ("independent-asfit", "plugin", "predictive"),
        "ddl": ("independent-asfit", "plugin", "predictive"),
        "unary": ("independent-asfit", "plugin", "predictive"),
        "xenc": ("independent-asfit", "plugin", "predictive"),
        "centered": ("independent-asfit", "plugin", "predictive"),
        "signed": ("independent-asfit", "plugin", "predictive"),
        "signed_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "eta": ("independent-asfit", "plugin", "predictive"),
        "b0mean": ("independent-asfit", "plugin", "predictive"),
        "priorfix": ("independent-asfit", "plugin", "predictive"),
        "priorfix_grp": ("independent-asfit", "plugin", "predictive"),
        "dbcov": ("independent-asfit", "plugin", "predictive"),
        "dbcov_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "dbcova": ("independent-asfit", "plugin", "predictive"),
        "ddl_grp": ("independent-asfit", "plugin", "predictive"),
        "unary_ddl": ("independent-asfit", "plugin", "predictive"),
        "unary_xe": ("independent-asfit", "plugin", "predictive"),
        "unary_xe_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "unary_ddl_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "dbcova_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "priorfix_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "b0mean_ctr": ("independent-asfit", "plugin", "predictive"),
        "priorfix_ctr": ("independent-asfit", "plugin", "predictive"),
        "b0mean_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "sbprior": ("independent-asfit", "plugin", "predictive"),
        "sbprior_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "bprior": ("independent-asfit", "plugin", "predictive"),
        "conn": ("independent-asfit", "plugin", "predictive"),
        "tmpl_conn": ("independent-asfit", "plugin", "predictive"),
        "conn_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "ecn": ("independent-asfit", "plugin", "predictive"),
        "ecn_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "etype": ("independent-asfit", "plugin", "predictive"),
        "etype_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "explink": ("independent-asfit", "plugin", "predictive"),
        "explink_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "tmpl": ("independent-asfit", "plugin", "predictive"),
        "centered_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "unary_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "ddl_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "xenc_lodo": ("independent-asfit", "plugin-mean", "predictive"),
        "lodo": ("independent-asfit", "plugin-mean", "predictive")}
METRICS = (("recall@|gold|", "qrec", False), ("joint log-pred", "qlp", False),
           ("marginal Brier", "qbrier", True), ("marginal logloss", "qll", True),
           ("precision(m>.5)", "qprec", False), ("90% set size", "qsz", True),
           ("coverage", "qcov", False),
           # Present only in dumps written after these were added to qmetrics; cmd_main skips
           # them where absent.
           ("exact-subgraph MAP", "qmap", False), ("Hamming loss", "qham", True))


def path(mode, ds, sg1=False):
    return os.path.join(RUNS, f"{mode}{'_sg1' if sg1 else ''}_{ds}.npz")


def boot(db, fn, seed=0):
    """Database-clustered bootstrap. Returns (lo, hi, frac_valid); NaN draws dropped."""
    rng = np.random.RandomState(seed)
    uq = np.unique(db); idx = {d: np.where(db == d)[0] for d in uq}
    o = np.empty(B)
    for b in range(B):
        o[b] = fn(np.concatenate([idx[d] for d in rng.choice(uq, len(uq), True)]))
    v = o[np.isfinite(o)]
    if len(v) < 0.90 * B:
        return np.nan, np.nan, len(v) / B
    lo, hi = np.percentile(v, [2.5, 97.5])
    return lo, hi, len(v) / B


def verdict(lo, hi, fv=1.0):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"unresolvable({fv:.0%})"
    return "RESOLVED" if (lo > 0 or hi < 0) else "  --    "


def smean(d, j, m):
    s = d[j][m[j]]
    return s.mean() if len(s) else np.nan


def _load(mode, ds, sg1=False):
    p = path(mode, ds, sg1)
    if not os.path.exists(p):
        print(f"  [missing] {os.path.basename(p)}")
        return None
    return np.load(p)


# ---------------------------------------------------------------- commands
def cmd_main(datasets, modes=("xfit", "lodo", "unary", "ddl", "xenc",
                              "centered",
                              "unary_lodo", "ddl_lodo", "xenc_lodo",
                              "centered_lodo", "tmpl"), sg1=False):
    for mode in modes:
        for ds in datasets:
            z = _load(mode, ds, sg1)
            if z is None:
                continue
            base = BASE[mode]
            db = z[f"{base}|db"]
            print(f"\n=== {mode}{' (single-table incl.)' if sg1 else ''} / {ds} "
                  f"({len(db)} queries, {len(np.unique(db))} DBs) vs {base} ===")
            print(f"  {'arm':<19}{'metric':<17}{'base':>9}{'arm':>9}{'diff':>10}"
                  f"   clustered 95%        verdict")
            for arm in ARMS[mode]:
                if f"{arm}|qrec" not in z:
                    continue
                for lab, k, lower_better in METRICS:
                    # qmap and qham were added to the dump later, so a dump written before that
                    # simply does not carry them. Skip rather than crash, so one old dump in a
                    # batch does not stop the whole comparison.
                    if f"{arm}|{k}" not in z or f"{base}|{k}" not in z:
                        continue
                    a, b = z[f"{arm}|{k}"], z[f"{base}|{k}"]
                    d = (b - a) if lower_better else (a - b)   # positive = arm better
                    lo, hi, fv = boot(db, lambda j: d[j].mean())
                    print(f"  {arm:<19}{lab:<17}{b.mean():>9.4f}{a.mean():>9.4f}{d.mean():>+10.4f}"
                          f"   [{lo:+.4f}, {hi:+.4f}]    {verdict(lo, hi, fv)}")
                print()


def cmd_conditions(datasets, modes=("xfit", "lodo")):
    print("\nCONDITION: the gold table set induces at least one foreign-key edge.")
    print("Predicted a priori by the pair term beta * sum_{(s,t) in E} x_s x_t: a configuration")
    print("inducing no edge gets no coupling bonus, so coupling moves mass AWAY from a")
    print("disconnected gold set. Verdicts are on the INTERACTION (see convention 5).\n")
    print(f"  {'protocol':<9}{'dataset':<8}{'arm':<11}{'metric':<16}{'spans':>9}{'no-span':>10}"
          f"{'interaction':>12}   clustered 95%        verdict")
    print("  " + "-" * 104)
    npos = nres = ntot = 0
    for mode in modes:
        for ds in datasets:
            z = _load(mode, ds)
            if z is None:
                continue
            base = BASE[mode]; db = z[f"{base}|db"]; g = z["cv|goldspan"] > 0
            for arm in ARMS[mode][1:]:
                for lab, k in (("recall", "qrec"), ("joint log-pred", "qlp")):
                    d = z[f"{arm}|{k}"] - z[f"{base}|{k}"]
                    li, hi, fv = boot(db, lambda j: smean(d, j, g) - smean(d, j, ~g))
                    obs = d[g].mean() - d[~g].mean()
                    v = verdict(li, hi, fv)
                    ntot += 1; npos += obs > 0; nres += v.strip() == "RESOLVED"
                    print(f"  {mode:<9}{ds:<8}{arm.split('-')[0]:<11}{lab:<16}"
                          f"{d[g].mean():>+9.4f}{d[~g].mean():>+10.4f}{obs:>+12.4f}"
                          f"   [{li:+.4f}, {hi:+.4f}]    {v}")
    print("  " + "-" * 104)
    print(f"  interaction positive in {npos}/{ntot} cells, resolved in {nres}/{ntot}")
    for mode in modes:
        for ds in datasets:
            z = _load(mode, ds)
            if z is None:
                continue
            g = z["cv|goldspan"] > 0
            dbv = z[f"{BASE[mode]}|db"]
            print(f"  {mode:<6}{ds:<8} disconnected-gold stratum: {int((~g).sum()):>3}/{len(g)}"
                  f" queries in {len(np.unique(dbv[~g]))} of {len(np.unique(dbv))} DBs")
    print("\n  Within the CONNECTED stratum, hierarchical MAP vs the fair baseline:")
    print(f"  {'protocol':<9}{'dataset':<8}{'metric':<17}{'n':>6}{'diff':>10}"
          f"   clustered 95%        verdict")
    for mode in modes:
        for ds in datasets:
            z = _load(mode, ds)
            if z is None:
                continue
            base = BASE[mode]; db = z[f"{base}|db"]; g = z["cv|goldspan"] > 0
            # Key off the PROTOCOL suffix, not an exact mode name: ddl/ddl_grp are cross-fit
            # dumps that carry "plugin", so an equality test on "xfit" picks a missing key.
            arm = "plugin-mean" if mode.endswith("lodo") else "plugin"
            for lab, k in (("recall@|gold|", "qrec"), ("joint log-pred", "qlp")):
                d = z[f"{arm}|{k}"] - z[f"{base}|{k}"]
                lo, hi, fv = boot(db, lambda j: smean(d, j, g))
                print(f"  {mode:<9}{ds:<8}{lab:<17}{int(g.sum()):>6}{d[g].mean():>+10.4f}"
                      f"   [{lo:+.4f}, {hi:+.4f}]    {verdict(lo, hi, fv)}")
    print("\n  NOTE: this condition is ORACLE (needs the gold set). The prediction-time proxy is")
    print("  cv|gate (an FK edge crossing the predicted budget boundary), which is much weaker.")


def cmd_size(datasets):
    print('\nABSTRACT CLAIM: "the benefit grows with schema size, turning positive at about seven')
    print("tables\". Recall contrast, hierarchical MAP minus fair baseline.")
    print("CAVEAT: schema size is a DATABASE-level covariate, constant within a database, so a")
    print("database-clustered interval on a fine size stratum has only a few clusters and is")
    print("often not estimable. The cumulative (>= k) form pools more databases.\n")
    # ddl / ddl_lodo carry the bird11 extension, which is the only run with more than two
    # databases on each side of seven tables. Without it the stratum below the threshold has
    # ONE database on BIRD and the strata above it have ONE each on Spider.
    for mode in ("xfit", "lodo", "ddl", "ddl_lodo"):
        for ds in datasets:
            z = _load(mode, ds)
            if z is None:
                continue
            base = BASE[mode]; db = z[f"{base}|db"]; nt = z["cv|ntbl"]
            arm = "plugin-mean" if mode.endswith("lodo") else "plugin"
            d = z[f"{arm}|qrec"] - z[f"{base}|qrec"]
            print(f"  --- {mode} / {ds} (schema sizes {nt.min()}-{nt.max()}) ---")
            for lab, m in (("< 7 tables", nt < 7), (">= 7 tables", nt >= 7)):
                if m.sum() < 15:
                    print(f"      {lab:<14} n={int(m.sum())} too small"); continue
                # The clustered sample size is the number of DATABASES, not queries. On a
                # database-level covariate that is the number the interval actually rests on.
                ndb = len(set(db[m].tolist()))
                lo, hi, fv = boot(db, lambda j: smean(d, j, m))
                print(f"      {lab:<14} n={int(m.sum()):>4} ({ndb:>2} db)  diff {d[m].mean():>+8.4f}"
                      f"  [{lo:+.4f},{hi:+.4f}]  {verdict(lo, hi, fv)}")
            # Convention 5: the CLAIM is that the two strata differ, so the verdict has to come
            # from the interaction. One stratum resolving while the other does not is not it.
            lo7 = nt < 7; hi7 = nt >= 7
            if lo7.sum() >= 15 and hi7.sum() >= 15:
                lo, hi, fv = boot(db, lambda j: smean(d, j, hi7) - smean(d, j, lo7))
                print(f"      {'INTERACTION':<14} (>=7) - (<7)        "
                      f"{d[hi7].mean() - d[lo7].mean():>+8.4f}"
                      f"  [{lo:+.4f},{hi:+.4f}]  {verdict(lo, hi, fv)}")
            print()


def cmd_sweep(datasets):
    for ds in datasets:
        z = _load("sweep", ds)
        if z is None:
            continue
        b0, sb, pm, pe, bdm = z["jensen"]
        print(f"\n=== beta sweep / {ds} ===")
        print(f"  softplus random effect: b0 {b0:+.4f}  sigma_b {sb:.4f}")
        print(f"    softplus(b0)                  = {pm:.4f}  <- plug-in / population mean")
        print(f"    E_z[softplus(b0 + sigma_b z)] = {pe:.4f}  <- what the predictive averages")
        print(f"    JENSEN GAP {pe-pm:+.4f} ({100*(pe/pm-1):+.1f}% stronger effective coupling)")
        print(f"    fitted mean beta_d = {bdm:.4f}")
        r = z["rows"]
        print(f"  {'beta':>6}{'ECE':>9}{'Brier':>9}{'logloss':>10}{'joint-lp':>11}{'recall':>9}"
              f"{'90%-set':>9}{'cov':>7}")
        for row in r:
            print("  " + "".join(f"{v:>{w}.{p}f}" for v, w, p in
                                 zip(row, (6, 9, 9, 10, 11, 9, 9, 7), (2, 4, 4, 4, 4, 4, 1, 2))))
        print(f"    argmin ECE {r[np.argmin(r[:,1]),0]:.2f} | argmin Brier {r[np.argmin(r[:,2]),0]:.2f}"
              f" | argmin logloss {r[np.argmin(r[:,3]),0]:.2f}"
              f" | argmax joint-lp {r[np.argmax(r[:,4]),0]:.2f}"
              f" | argmax recall {r[np.argmax(r[:,5]),0]:.2f}")
        print(f"    THE TENSION: marginal proper scores peak well below the joint optimum, and the")
        print(f"    joint likelihood fits beta_d = {bdm:.2f}, i.e. at the joint optimum.")


def cmd_recal(datasets):
    for ds in datasets:
        z = _load("recal", ds)
        if z is None:
            continue
        db = z["beta0|db"]
        print(f"\n=== fitted hierarchical model vs beta=0 (own refit intercept) / {ds} ===")
        print(f"  {'metric':<20}{'beta=0':>10}{'fitted':>10}{'diff':>10}"
              f"   clustered 95%        verdict")
        for lab, k, lower_better in (("marginal Brier", "br_raw", True),
                                     ("marginal logloss", "ll_raw", True),
                                     ("recall@|gold|", "rc", False),
                                     ("joint log-pred", "lp", False)):
            a, b = z[f"fitted|{k}"], z[f"beta0|{k}"]
            d = (b - a) if lower_better else (a - b)
            lo, hi, fv = boot(db, lambda j: d[j].mean())
            print(f"  {lab:<20}{b.mean():>10.4f}{a.mean():>10.4f}{d.mean():>+10.4f}"
                  f"   [{lo:+.4f}, {hi:+.4f}]    {verdict(lo, hi, fv)}")
        print(f"  {'ECE (pooled)':<20}{z['beta0|ece'][0]:>10.4f}{z['fitted|ece'][0]:>10.4f}"
              f"{z['beta0|ece'][0]-z['fitted|ece'][0]:>+10.4f}   (no per-query unit)")
        print(f"\n  Does post-hoc recalibration add anything? (affine map, nested fit)")
        for arm in ("beta0", "fitted"):
            for lab, rk, ak in (("marginal Brier", "br_raw", "br_aff"),
                                ("marginal logloss", "ll_raw", "ll_aff")):
                d = z[f"{arm}|{rk}"] - z[f"{arm}|{ak}"]      # positive = recalibration helps
                lo, hi, fv = boot(db, lambda j: d[j].mean())
                print(f"  {arm:<8}{lab:<20}{d.mean():>+10.4f}   [{lo:+.4f}, {hi:+.4f}]"
                      f"    {verdict(lo, hi, fv)}")


def cmd_circularity(_datasets=None):
    print("\nPROOF that weak_gold() recovery cannot carry a superiority claim.")
    print("With beta = 0 the autologistic model factorises into independent Bernoullis with")
    print("logit a_t + alpha, so the marginal ranking EQUALS the unary ranking that weak_gold()")
    print("used to choose its targets. Any beta = 0 arm scores zero on it by construction.\n")
    rng = np.random.RandomState(0)
    worst = 0.0; nbad = 0; trials = 3000
    for _ in range(trials):
        nt = rng.randint(3, 13)
        a = rng.randn(nt) * 1.5; alpha = rng.randn() * 1.2
        bits = np.array([[(c >> t) & 1 for t in range(nt)] for c in range(2 ** nt)], float)
        score = alpha * bits.sum(1) + bits @ a          # beta = 0: no pair term
        p = np.exp(score - score.max()); p /= p.sum()
        marg = (p[:, None] * bits).sum(0)
        worst = max(worst, np.abs(marg - 1 / (1 + np.exp(-(a + alpha)))).max())
        nbad += not np.array_equal(np.argsort(-marg), np.argsort(-a))
    print(f"  max |marginal - sigmoid(a_t + alpha)| over {trials} random schemas : {worst:.3e}")
    print(f"  trials where argsort(marginals) != argsort(unary field)           : {nbad}/{trials}")
    print("  => keep it as a mechanism diagnostic, never as a head-to-head result.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    dss = sys.argv[2:] or ["bird", "spider"]
    fns = {"main": cmd_main, "conditions": cmd_conditions, "size": cmd_size,
           "sweep": cmd_sweep, "recal": cmd_recal, "circularity": cmd_circularity}
    if cmd == "all":
        for name in ("main", "conditions", "size", "sweep", "recal", "circularity"):
            print("\n" + "=" * 104 + f"\n{name.upper()}\n" + "=" * 104)
            fns[name](dss)
    elif cmd in fns:
        fns[cmd](dss)
    else:
        raise SystemExit(f"unknown command {cmd!r}; see the module docstring")
