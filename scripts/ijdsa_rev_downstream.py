r"""M10: does the retrieval gain reach downstream SQL execution accuracy?

Reviewer A's M10 is the only request in the whole report set with no evidence at all. The paper
motivates schema selection by question answering and never measures it.

`scripts/downstream_ex.py` already attempted this and is NOT reusable for the revision. Its coupled
arm is a fixed beta = 1.0 field on the older `bayes_subgraph_v2` pipeline, and it compares against
COSINE. Reviewer A's M3 is precisely that an unfair independent baseline flatters the coupled
model, so a downstream win over cosine would restate the criticised comparison in a new metric.

Here the arms are the paper's own estimators, under the paper's own out-of-domain protocol:

    full      every table in the schema, so no pruning at all
    indep     top-K under `independent-refit`, the FAIR baseline (beta held at zero DURING fitting,
              so the independent model estimates its own intercept, per Proposition 3)
    coupled   top-K under the hierarchical MAP plug-in
    oracle    the gold tables, an upper bound that no selector can beat

Restricted to the BIRD databases where pruning can bite at all. With K = 5 a database of 3 tables
has top-5 equal to its full schema, so those queries measure nothing and would only dilute the
estimate toward zero.

Design notes that matter for cost and for honesty:

  * Generation is at temperature 0 and prompts are DEDUPLICATED on (query, table set). When indep
    and coupled select the same tables the prompt is identical, so one call serves both arms. That
    is most queries, which is why this is cheap, and it also makes the two arms exactly paired.
  * The headline is the pooled estimate, but the paired DISAGREEMENT subset is reported beside it.
    Pooling over queries where the two selectors chose identically can only shrink a real
    difference toward zero, and on those queries the arms are the same number by construction.
  * Intervals are bootstrapped over DATABASES, the convention M5 asked for.
  * Every call is cached to disk, so a re-run costs nothing and the numbers are reproducible.

    python scripts/ijdsa_rev_downstream.py                 # dry run, prints the cost estimate
    python scripts/ijdsa_rev_downstream.py --run           # generate
    python scripts/ijdsa_rev_downstream.py --run --model gpt-4.1-mini

Writes results/downstream_<model>.json and caches SQL to data/downstream_ijdsa_sql.json.
"""
from __future__ import annotations
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model
from bnp_nl2sql.execeval import open_db, exec_match

# NOT imported at module level. `bayes_subgraph_exact` reads its dataset from sys.argv when it is
# imported, so importing it while argparse flags are still on sys.argv makes it read "--run" as the
# dataset name. Same trap as the one load() now guards against. Imported inside main() with argv
# stashed, which is also how load() does it.
def _schema_fn():
    saved = sys.argv
    sys.argv = ["x", "bird"]
    try:
        from bayes_subgraph_exact import schema
    finally:
        sys.argv = saved
    return schema

OUT = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "results")
CACHE = os.path.join(R.ROOT, "data", "downstream_ijdsa_sql.json")
DBDIR = os.path.join(R.ROOT, "data", "bird", "db")
K = 5
MIN_TABLES = 7          # where the paper itself says the regime becomes consequential
ARMS = ("full", "indep", "coupled", "oracle")
# per-1M-token (in, out) USD, for the dry-run estimate only
PRICES = {"gpt-4o-mini": (0.150, 0.600), "gpt-4.1-mini": (0.40, 1.60),
          "gpt-4.1": (2.00, 8.00), "gpt-5.1": (1.25, 10.0), "gpt-5.2": (1.25, 10.0)}

PROMPT = """You are given part of a SQLite database schema and a question. Write ONE SQLite query that answers it.

Schema:
{schema}

{ev}Question: {q}

Return only the SQL, no explanation, no markdown fence."""


def count_tokens(t):
    try:
        import tiktoken
        return len(tiktoken.get_encoding("o200k_base").encode(t))
    except Exception:
        return max(1, len(t) // 4)


_NO_TEMP = set()      # models that reject temperature, discovered at runtime


def call_openai(model, prompt):
    """temperature 0 so that an identical prompt gives an identical query, which is what makes the
    arms exactly paired and lets one call serve two arms. Newer reasoning models reject the
    parameter outright, so the first such refusal is recorded and the call retried without it. The
    pairing then rests on the cache rather than on determinism, which is weaker but still exact for
    the arms that selected the same tables."""
    import urllib.request, urllib.error, time
    for attempt in range(5):
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        if model not in _NO_TEMP:
            payload["temperature"] = 0
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions", data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                     "Content-Type": "application/json"})
        try:
            d = json.load(urllib.request.urlopen(req, timeout=90))
            u = d.get("usage", {})
            return (d["choices"][0]["message"]["content"].strip(),
                    u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
        except urllib.error.HTTPError as e:
            msg = ""
            try:
                msg = e.read().decode()[:400]
            except Exception:
                pass
            if e.code == 400 and "temperature" in msg and model not in _NO_TEMP:
                _NO_TEMP.add(model)
                print(f"      {model} rejects temperature, retrying without it", flush=True)
                continue
            if e.code in (429, 500, 502, 503, 529) and attempt < 4:
                time.sleep(2 ** attempt); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            # A read timeout is not an HTTPError, so it fell straight through an earlier version
            # and killed the whole run after several hundred paid calls had already succeeded.
            if attempt < 4:
                time.sleep(2 ** attempt); continue
            raise RuntimeError(f"network: {type(e).__name__}: {e}")
    raise RuntimeError("retries exhausted")


def strip_fence(s):
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        s = s.rsplit("```", 1)[0]
    return s.strip().rstrip(";").strip()


def boot_db(dbv, fn, seed=0, B=20000):
    """Database-clustered bootstrap, the M5 convention: databases with replacement, every query
    in a drawn database carried."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(dbv)
    vals = []
    for _ in range(B):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.where(dbv == u)[0] for u in pick])
        v = fn(idx)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 0.9 * B:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--max-calls", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    schema = _schema_fn()
    out, T, fold, dbs, dbi = R.load("bird")
    M = Model(out, T, dbs, dbi)
    sch = {d: schema(d) for d in dbs}
    big = sorted(d for d in dbs if len(sch[d][1]) >= MIN_TABLES)
    print(f"=== M10 downstream execution accuracy | bird | model {args.model} ===")
    print(f"    pruning to top-{K}; databases with >= {MIN_TABLES} tables: {', '.join(big)}")

    # gold SQL and evidence, joined on (db, question)
    meta = {}
    for e in json.load(open(os.path.join(R.ROOT, "data", "bird", "dev.json"))):
        meta.setdefault((e["db_id"], e["question"]), e)
    tgt = [i for i in range(M.n) if out[i]["db"] in big]
    miss = [i for i in tgt if (out[i]["db"], out[i]["q"]) not in meta]
    print(f"    {len(tgt)} queries in scope, {len(miss)} without a gold-SQL match")
    tgt = [i for i in tgt if (out[i]["db"], out[i]["q"]) in meta]

    # LODO marginals under the fair baseline and the hierarchical MAP, the paper's own protocol
    print("    fitting LODO folds (one MAP per held-out database, per arm)...", flush=True)
    marg = {}
    for hd in big:
        tr = [i for i in range(M.n) if out[i]["db"] != hd]
        R.BETA_OFF[0] = False
        Pm = M.fit_map(tr, steps=250); Ps = M.laplace_samples(Pm, tr, k=20)
        R.BETA_OFF[0] = True
        Pf = M.fit_map(tr, steps=250); Psf = M.laplace_samples(Pf, tr, k=20)
        R.BETA_OFF[0] = False
        for qi in [i for i in tgt if out[i]["db"] == hd]:
            zd = torch.randn(20, 2, generator=torch.Generator().manual_seed(1000 + qi))
            _, mi = M.predict_dist_pop(Psf, qi, zd, beta_zero=True)
            _, mc = M.predict_dist_pop(Ps, qi, zd, beta_zero=False, mean_effect=True)
            marg[qi] = (mi, mc)
        print(f"      {hd}: {sum(1 for i in tgt if out[i]['db'] == hd)} queries", flush=True)

    # arms
    sel = {}
    for qi in tgt:
        tb = out[qi]["tbls"]; mi, mc = marg[qi]
        sel[qi] = {
            "full": list(tb),
            "indep": [tb[j] for j in np.argsort(-mi)[:K]],
            "coupled": [tb[j] for j in np.argsort(-mc)[:K]],
            "oracle": sorted(out[qi]["gold"]),
        }
    agree = sum(1 for qi in tgt if set(sel[qi]["indep"]) == set(sel[qi]["coupled"]))
    print(f"    indep and coupled select identically on {agree}/{len(tgt)} queries "
          f"({100 * agree / len(tgt):.0f}%), so {len(tgt) - agree} can move the metric")

    # deduplicated prompts: identical (query, table set) is one generation at temperature 0
    jobs = {}
    for qi in tgt:
        db = out[qi]["db"]; e = meta[(db, out[qi]["q"])]
        low = {t.lower(): t for t in sch[db][0]}
        for a in ARMS:
            tabs = tuple(sorted(sel[qi][a]))
            key = f"{qi}|{'|'.join(tabs)}"
            if key in jobs:
                continue
            txt = "\n".join(sch[db][2][t] for t in tabs if t in sch[db][2])
            ev = f"Hint: {e['evidence']}\n\n" if e.get("evidence") else ""
            jobs[key] = (qi, PROMPT.format(schema=txt, ev=ev, q=out[qi]["q"]))

    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    ck = f"{args.model}"
    cache.setdefault(ck, {})
    todo = [k for k in jobs if k not in cache[ck]]
    ntok = sum(count_tokens(jobs[k][1]) for k in todo)
    pin, pout = PRICES.get(args.model, (1.0, 4.0))
    est = (ntok * pin + 150 * len(todo) * pout) / 1e6
    print(f"\n    unique prompts {len(jobs)}, cached {len(jobs) - len(todo)}, to generate {len(todo)}")
    print(f"    ~{ntok} input tokens, estimated cost ${est:.2f}")
    if not args.run:
        print("\n  DRY RUN. Re-run with --run to generate.")
        return
    if len(todo) > args.max_calls:
        print(f"  REFUSING: {len(todo)} calls exceeds --max-calls {args.max_calls}")
        return

    lock = threading.Lock(); done = [0]; usage = [0, 0]; failed = {}

    def work(k):
        # One prompt that times out through every retry must not discard the hundreds of paid
        # calls that already succeeded. Failures are recorded and the run continues; the count is
        # reported and the analysis refuses to stand on an incomplete cache.
        try:
            sql, ti, to = call_openai(args.model, jobs[k][1])
        except Exception as e:
            with lock:
                failed[k] = f"{type(e).__name__}: {e}"
                done[0] += 1
            return
        with lock:
            cache[ck][k] = strip_fence(sql)
            usage[0] += ti; usage[1] += to; done[0] += 1
            if done[0] % 25 == 0:
                print(f"      {done[0]}/{len(todo)}"
                      + (f"  ({len(failed)} failed)" if failed else ""), flush=True)
                json.dump(cache, open(CACHE, "w"))

    if todo:
        print(f"    generating with {args.workers} workers...", flush=True)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for f in as_completed([ex.submit(work, k) for k in todo]):
                    f.result()
        finally:
            json.dump(cache, open(CACHE, "w"))      # never lose paid calls
        print(f"    done. tokens in {usage[0]}, out {usage[1]}, "
              f"actual ${(usage[0] * pin + usage[1] * pout) / 1e6:.2f}")
        if failed:
            print(f"    {len(failed)} prompts FAILED and are not in the cache:")
            for k, v in list(failed.items())[:5]:
                print(f"      {k}: {v[:110]}")
            print("    re-run to retry only these. Numbers below would treat a failed generation "
                  "as a wrong answer, so they are NOT reported until the cache is complete.")
            return

    # execute
    print("\n    executing...", flush=True)
    conns = {d: open_db(os.path.join(DBDIR, f"{d}.sqlite")) for d in big}
    ex_ok = {a: [] for a in ARMS}; dbv = []
    for qi in tgt:
        db = out[qi]["db"]; gold = meta[(db, out[qi]["q"])]["SQL"]
        dbv.append(dbi[db])
        for a in ARMS:
            key = f"{qi}|{'|'.join(sorted(sel[qi][a]))}"
            pred = cache[ck].get(key)
            try:
                ok = bool(pred) and exec_match(pred, gold, conns[db])
            except Exception:
                ok = False
            ex_ok[a].append(1.0 if ok else 0.0)
    dbv = np.array(dbv)
    for a in ARMS:
        ex_ok[a] = np.array(ex_ok[a])

    print(f"\n  execution accuracy, {len(tgt)} queries over {len(big)} databases:")
    print(f"  {'arm':<10}{'EX':>8}{'vs indep':>10}  {'clustered 95% on the contrast':<34}")
    for a in ARMS:
        if a == "indep":
            print(f"  {a:<10}{ex_ok[a].mean():>8.4f}{'':>10}  {'(reference)':<34}")
            continue
        d = ex_ok[a] - ex_ok["indep"]
        lo, hi = boot_db(dbv, lambda j: d[j].mean())
        v = "RESOLVED" if np.isfinite(lo) and (lo > 0) == (hi > 0) and lo != 0 and hi != 0 else "--"
        print(f"  {a:<10}{ex_ok[a].mean():>8.4f}{d.mean():>+10.4f}  [{lo:+.4f}, {hi:+.4f}]  {v}")

    dis = np.array([set(sel[qi]["indep"]) != set(sel[qi]["coupled"]) for qi in tgt])
    print(f"\n  on the {int(dis.sum())} queries where the two selectors DISAGREE:")
    if dis.sum() >= 15:
        d = ex_ok["coupled"] - ex_ok["indep"]
        lo, hi = boot_db(dbv[dis], lambda j: d[dis][j].mean())
        print(f"    indep {ex_ok['indep'][dis].mean():.4f}   coupled {ex_ok['coupled'][dis].mean():.4f}"
              f"   diff {d[dis].mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    # containment is the mechanism: EX cannot be right if the gold tables were pruned away
    cont = {a: np.array([1.0 if out[qi]["gold"] <= set(sel[qi][a]) else 0.0 for qi in tgt])
            for a in ARMS}
    print(f"\n  gold-set containment at top-{K} (the mechanism EX has to run through):")
    for a in ARMS:
        print(f"    {a:<10}{cont[a].mean():.4f}")

    # The decomposition that decides whether the retrieval gain transfers. A containment gain can
    # only pay on queries where coupled contains the gold set and indep does not. If EX is equal
    # there, the gain buys nothing, however large the containment difference.
    ci, cc = cont["indep"], cont["coupled"]
    print(f"\n  EX by containment stratum, which is where the answer actually is:")
    print(f"  {'stratum':<32}{'n':>5}{'indep':>9}{'coupled':>9}{'diff':>9}")
    for lab, m in (("both contain gold", (ci == 1) & (cc == 1)),
                   ("coupled only contains gold", (cc == 1) & (ci == 0)),
                   ("indep only contains gold", (ci == 1) & (cc == 0)),
                   ("neither contains gold", (ci == 0) & (cc == 0))):
        if m.sum() == 0:
            print(f"  {lab:<32}{0:>5}"); continue
        d = ex_ok["coupled"][m].mean() - ex_ok["indep"][m].mean()
        print(f"  {lab:<32}{int(m.sum()):>5}{ex_ok['indep'][m].mean():>9.4f}"
              f"{ex_ok['coupled'][m].mean():>9.4f}{d:>+9.4f}")
    nx = {a: float(np.mean([len(set(sel[qi][a]) - out[qi]["gold"]) for qi in tgt])) for a in ARMS}
    print(f"\n  mean non-gold tables shown: indep {nx['indep']:.2f}, coupled {nx['coupled']:.2f}")

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"downstream_{args.model}.json")
    json.dump({"model": args.model, "k": K, "databases": big, "n": len(tgt),
               "n_disagree": int(dis.sum()),
               "ex": {a: float(ex_ok[a].mean()) for a in ARMS},
               "containment": {a: float(cont[a].mean()) for a in ARMS},
               "ex_on_disagree": {a: float(ex_ok[a][dis].mean()) for a in ARMS},
               "strata": {lab: dict(n=int(m.sum()),
                                    indep=float(ex_ok["indep"][m].mean()) if m.sum() else None,
                                    coupled=float(ex_ok["coupled"][m].mean()) if m.sum() else None)
                          for lab, m in (("both", (ci == 1) & (cc == 1)),
                                         ("coupled_only", (cc == 1) & (ci == 0)),
                                         ("indep_only", (ci == 1) & (cc == 0)),
                                         ("neither", (ci == 0) & (cc == 0)))},
               "nongold_shown": nx},
              open(p, "w"), indent=1)
    print(f"\n  wrote {p}")


if __name__ == "__main__":
    main()
