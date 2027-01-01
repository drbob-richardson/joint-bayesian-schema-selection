r"""Does the posterior tell a later stage WHEN TO DEFER? (the surviving half of the paper's claim)

Section 1.153 of the manuscript already says: "The method is not proposed as a way to raise
end-to-end execution accuracy. Its value is the posterior itself, which is what a later stage needs
in order to defer, ask, or widen its selection when the evidence is thin."

The revision has tested two thirds of that sentence and both came back negative:
  widen  -- ijdsa_rev_widen.py: five probabilistic widening rules all lose to fixed-k at matched
            mean context, several RESOLVED worse on Spider's 20 databases.
  ask    -- not tested anywhere, and not testable without a user study.
  defer  -- THIS SCRIPT. Never tested. It is the half that the M10 strata decomposition hints is
            alive: the "neither contains gold" stratum has much lower EX than "both contain", so
            the posterior does appear to know which queries are in trouble.

Selective prediction, the standard framing: rank queries by a confidence score, keep the most
confident fraction c, and measure quality on what is kept. A score that is informative makes
quality rise as c falls. The question that matters for the paper is not whether the coupled
posterior beats random deferral, which any calibrated score does, but whether the JOINT object
beats the FAIR independent baseline's marginal confidence, because the joint distribution is the
only thing the exact-enumeration machinery uniquely provides (ledger sections 14.2 and 15).

Scores compared, all per query, higher meaning more confident:
    coupled-joint     max_x p(x), the peak mass of the coupled joint posterior
    coupled-selmass   p(x = the selected top-K set) under the coupled joint
    coupled-minmarg   min over selected tables of the coupled marginal
    indep-minmarg     min over selected tables of the FAIR independent marginal   <- the baseline
    random            control, averaged over 200 shuffles

Two targets, because they trade power against relevance:
    --target ex            coupled-arm execution accuracy, 374 queries, 4 databases. What the
                           sentence is about, but 4 databases cannot carry a tight clustered
                           interval, so the interval is reported and labelled weak.
    --target containment   gold-set containment at top-K, all 639 BIRD queries, 8 databases. A
                           proxy for "is this selection trustworthy", with real clustering power.

No API calls. --target ex reuses the cached SQL from ijdsa_rev_downstream.py and refuses to run if
a query is missing from the cache, so a missing generation is never scored as a wrong answer.

    python scripts/ijdsa_rev_defer.py --target containment
    python scripts/ijdsa_rev_defer.py --target ex --model gpt-5.1

Writes results/defer_<target>[_<model>].json.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model
from bnp_nl2sql.execeval import open_db, exec_match

OUT = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "results")
CACHE = os.path.join(R.ROOT, "data", "downstream_ijdsa_sql.json")
DBDIR = os.path.join(R.ROOT, "data", "bird", "db")
K = 5
MIN_TABLES = 7
B = 20000
GRID = np.arange(0.30, 1.001, 0.05)
SCORES = ("coupled-joint", "coupled-selmass", "coupled-minmarg", "indep-minmarg", "random")


def _schema_fn():
    saved = sys.argv
    sys.argv = ["x", "bird"]
    try:
        from bayes_subgraph_exact import schema
    finally:
        sys.argv = saved
    return schema


def rc_curve(conf, ok, rng=None, nshuf=200):
    """Quality among the most-confident fraction c, for each c in GRID."""
    n = len(ok)
    if conf is None:                       # random deferral, averaged over shuffles
        acc = np.zeros(len(GRID))
        for _ in range(nshuf):
            o = rng.permutation(n)
            acc += [ok[o[:max(1, int(round(c * n)))]].mean() for c in GRID]
        return acc / nshuf
    order = np.argsort(-conf, kind="stable")
    return np.array([ok[order[:max(1, int(round(c * n)))]].mean() for c in GRID])


def boot_db(dbv, fn, seed=0):
    rng = np.random.RandomState(seed)
    uq = np.unique(dbv)
    idx = {d: np.where(dbv == d)[0] for d in uq}
    o = np.empty(B)
    for b in range(B):
        o[b] = fn(np.concatenate([idx[d] for d in rng.choice(uq, len(uq), True)]))
    v = o[np.isfinite(o)]
    if len(v) < 0.90 * B:
        return np.nan, np.nan
    return tuple(np.percentile(v, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("ex", "containment"), default="containment")
    ap.add_argument("--model", default="gpt-5.1")
    args = ap.parse_args()

    schema = _schema_fn()
    out, T, fold, dbs, dbi = R.load("bird")
    M = Model(out, T, dbs, dbi)
    sch = {d: schema(d) for d in dbs}
    big = sorted(d for d in dbs if len(sch[d][1]) >= MIN_TABLES)

    if args.target == "ex":
        scope, label = big, f"EX ({args.model})"
    else:
        scope, label = sorted(dbs), "gold-set containment"
    print(f"=== selective prediction: can the posterior say when to defer? | target {args.target} ===")
    print(f"    quality measured as {label}; databases: {', '.join(scope)}")

    meta = {}
    for e in json.load(open(os.path.join(R.ROOT, "data", "bird", "dev.json"))):
        meta.setdefault((e["db_id"], e["question"]), e)
    tgt = [i for i in range(M.n) if out[i]["db"] in scope]
    if args.target == "ex":
        tgt = [i for i in tgt if (out[i]["db"], out[i]["q"]) in meta]
    print(f"    {len(tgt)} queries over {len(scope)} databases\n")

    # LODO, the paper's own out-of-domain protocol, same construction as ijdsa_rev_downstream.
    print("    fitting LODO folds...", flush=True)
    rec = {}
    for hd in scope:
        tr = [i for i in range(M.n) if out[i]["db"] != hd]
        R.BETA_OFF[0] = False
        Pm = M.fit_map(tr, steps=250); Ps = M.laplace_samples(Pm, tr, k=20)
        R.BETA_OFF[0] = True
        Pf = M.fit_map(tr, steps=250); Psf = M.laplace_samples(Pf, tr, k=20)
        R.BETA_OFF[0] = False
        bits = T[hd]["bits"].numpy()
        for qi in [i for i in tgt if out[i]["db"] == hd]:
            zd = torch.randn(20, 2, generator=torch.Generator().manual_seed(1000 + qi))
            _, mi = M.predict_dist_pop(Psf, qi, zd, beta_zero=True)
            pc, mc = M.predict_dist_pop(Ps, qi, zd, beta_zero=False, mean_effect=True)
            tb = out[qi]["tbls"]
            si = [tb[j] for j in np.argsort(-mi)[:K]]
            sc = [tb[j] for j in np.argsort(-mc)[:K]]
            selbits = np.zeros(len(tb)); selbits[np.argsort(-mc)[:K]] = 1
            hit = np.where((bits == selbits).all(1))[0]
            rec[qi] = dict(
                indep=si, coupled=sc,
                joint=float(pc.max()),
                selmass=float(pc[hit[0]]) if len(hit) else float("nan"),
                cminmarg=float(min(mc[j] for j in np.argsort(-mc)[:K])),
                iminmarg=float(min(mi[j] for j in np.argsort(-mi)[:K])))
        print(f"      {hd}: {sum(1 for i in tgt if out[i]['db'] == hd)} queries", flush=True)

    # quality vector
    if args.target == "containment":
        ok = np.array([1.0 if out[qi]["gold"] <= set(rec[qi]["coupled"]) else 0.0 for qi in tgt])
    else:
        cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
        cm = cache.get(args.model, {})
        keys = [f"{qi}|{'|'.join(sorted(rec[qi]['coupled']))}" for qi in tgt]
        missing = [k for k in keys if k not in cm]
        if missing:
            sys.exit(f"  {len(missing)} coupled-arm generations are not in the cache for "
                     f"{args.model}; run ijdsa_rev_downstream.py --run --model {args.model} first. "
                     f"Refusing to score a missing generation as a wrong answer.")
        print("\n    executing cached SQL...", flush=True)
        conns = {d: open_db(os.path.join(DBDIR, f"{d}.sqlite")) for d in scope}
        v = []
        for qi, k in zip(tgt, keys):
            gold = meta[(out[qi]["db"], out[qi]["q"])]["SQL"]
            try:
                v.append(1.0 if exec_match(cm[k], gold, conns[out[qi]["db"]]) else 0.0)
            except Exception:
                v.append(0.0)
        ok = np.array(v)

    dbv = np.array([dbi[out[qi]["db"]] for qi in tgt])
    conf = {
        "coupled-joint": np.array([rec[qi]["joint"] for qi in tgt]),
        "coupled-selmass": np.array([rec[qi]["selmass"] for qi in tgt]),
        "coupled-minmarg": np.array([rec[qi]["cminmarg"] for qi in tgt]),
        "indep-minmarg": np.array([rec[qi]["iminmarg"] for qi in tgt]),
        "random": None,
    }
    rng = np.random.RandomState(0)
    curves = {s: rc_curve(conf[s], ok, rng) for s in SCORES}

    print(f"\n  base rate {ok.mean():.4f} over {len(ok)} queries")
    print(f"\n  {'score':<18}" + "".join(f"{c:>8.2f}" for c in GRID))
    for s in SCORES:
        print(f"  {s:<18}" + "".join(f"{x:>8.4f}" for x in curves[s]))
    print(f"\n  {'score':<18}{'AURC':>9}   (mean over the coverage grid; higher is better)")
    for s in SCORES:
        print(f"  {s:<18}{curves[s].mean():>9.4f}")

    # The contrast that decides whether the JOINT object earns its place for deferral.
    print(f"\n  contrasts at matched coverage, clustered over {len(np.unique(dbv))} databases")
    if len(np.unique(dbv)) < 6:
        print("  NOTE: 4 databases cannot carry a tight clustered interval. Treat these as "
              "indicative,\n        and read the containment target for the powered version.")
    print(f"  {'contrast':<40}{'cov':>6}{'diff':>9}{'   clustered 95%':<24}verdict")
    rows = []
    for a, b in (("coupled-joint", "indep-minmarg"),
                 ("coupled-minmarg", "indep-minmarg"),
                 ("coupled-joint", "coupled-minmarg"),
                 ("coupled-joint", "random")):
        for c in (0.50, 0.70, 0.90):
            def f(j, a=a, b=b, c=c):
                ca = rc_curve(conf[a][j] if conf[a] is not None else None, ok[j], rng)
                cb = rc_curve(conf[b][j] if conf[b] is not None else None, ok[j], rng)
                i = int(np.argmin(np.abs(GRID - c)))
                return ca[i] - cb[i]
            i = int(np.argmin(np.abs(GRID - c)))
            d = curves[a][i] - curves[b][i]
            lo, hi = boot_db(dbv, f)
            ver = "RESOLVED" if np.isfinite(lo) and (lo > 0 or hi < 0) else "  --"
            print(f"  {a + ' - ' + b:<40}{c:>6.2f}{d:>+9.4f}   [{lo:+.4f}, {hi:+.4f}]   {ver}")
            rows.append(dict(a=a, b=b, coverage=c, diff=float(d), lo=float(lo), hi=float(hi),
                             resolved=bool(np.isfinite(lo) and (lo > 0 or hi < 0))))

    os.makedirs(OUT, exist_ok=True)
    tag = args.target + (f"_{args.model}" if args.target == "ex" else "")
    p = os.path.join(OUT, f"defer_{tag}.json")
    json.dump(dict(target=args.target, model=args.model if args.target == "ex" else None,
                   n=len(ok), n_databases=int(len(np.unique(dbv))), base_rate=float(ok.mean()),
                   grid=[float(c) for c in GRID],
                   curves={s: [float(x) for x in curves[s]] for s in SCORES},
                   aurc={s: float(curves[s].mean()) for s in SCORES},
                   contrasts=rows), open(p, "w"), indent=1)
    print(f"\n  wrote {p}")


if __name__ == "__main__":
    main()
