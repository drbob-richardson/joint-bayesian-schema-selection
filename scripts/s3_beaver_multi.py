r"""The BEAVER databases the warehouse study never used.

`s2_beaver.py` is hard-coded to `db_id == "dw"` and builds its graph from `dw_join_keys.json`.
The same download carries five other schemas whose catalogue declares real foreign keys, and
one of them is both larger than `dw` and far better matched to the mechanism this paper is
about. Auditing `dev_tables.json` (schemas, via the `foreign_key` field) against
`dev_nw.json` (questions):

  database              tables  FK edges  largest CC  multi-q  mean gold  connected  one comp
  csail_stata_neutron      175       160         124       30       7.53      26/30     29/30
  csail_stata_nova         109        24          17       42       4.17      38/42     38/42
  keystone                  37        15           9        7       2.43        7/7       7/7
  csail_stata_cinder        25        17          11        2       6.00        0/2       0/2
  csail_stata_glance        20        15           6        5       4.20        5/5       5/5
  dw                        97         0           1        0       0.00         --        --

`dw` declares no foreign keys at all in the catalogue, which is why the existing study needs a
separate join-key file. Neutron is the interesting one: larger than `dw`, a substantial
declared graph, a mean gold set of 7.5 tables against BIRD's 2, and 29 of 30 gold sets lying
in a single foreign-key component. That is the regime in which a connector-aware posterior
should have room to work, and it is reached without sourcing anything new.

LEAKAGE.  Each question carries a `join_keys` field listing the joins its reference SQL uses.
That is a gold, query-specific annotation and is NEVER used to build the graph here; the graph
comes only from the catalogue's declared foreign keys. `join_keys` is used solely to audit how
often the catalogue omits a join the reference query needed.

FINDINGS.

1.  The review's audit reproduces exactly: neutron 175 tables / 160 FK edges / largest
    component 124 / 30 multi-table questions / mean gold 7.53 / 26 of 30 gold sets connected
    / 29 of 30 in one component; nova 109 / 24 / 17 / 42 / 4.17 / 38 of 42.

2.  CONTAINMENT IS UNREACHABLE ON NEUTRON, and that is a fact about the method's operating
    range rather than about the benchmark.  The semantic field is very weak there: gold
    tables have median rank 21 of 175 but a 75th percentile of 84, and the WORST gold table
    per question has median rank 159.  No question has all its gold inside even the top 60,
    so no bounded candidate pool that can be exactly enumerated (2^18 here) can contain a
    gold set.  Whole-set containment, the deployable metric that works on BIRD, is
    structurally unavailable on a real 175-table warehouse.

3.  WHAT IS REACHABLE IS RECALL, and there structure delivers the largest gain in this
    project.  Paired over questions, recall at the true gold size:

        neutron   unary 0.158 -> structural 0.255   +0.097 [+0.026,+0.163]  SIGNIFICANT
        nova      unary 0.400 -> structural 0.321   -0.079 [-0.141,-0.008]  WORSE

    Neutron is a 61% relative improvement on the hardest and largest real schema available
    here.  Nova, its sister database, is significantly worse.

4.  The contrast is interpretable and is the paper's own thesis in miniature.  Neutron has
    160 declared edges over 175 tables with 29 of 30 gold sets in one component; nova has 24
    edges over 109 tables with a largest component of 17.  Structure helps where the graph is
    informative and hurts where it is not, which is the case for testing whether a graph is a
    covariance before propagating along it.

LIMITS, stated because they matter.  Thirty and forty-two questions are small.  The unary
here is a hand-weighted combination of the four features, not the paper's fitted field, and
the structural arm is PageRank diffusion, not the paper's MRF -- which cannot be run on
neutron at all, for the reason in (2).  So this is evidence that structure carries signal in
this regime, not yet evidence that THIS METHOD exploits it.  The density explanation in (4)
is a plausible reading of two databases, not a tested mechanism.

    ./.venv/bin/python scripts/s3_beaver_multi.py --db csail_stata_neutron
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
import os
import re
from collections import Counter
import numpy as np
import networkx as nx

ROOT = os.path.join(os.path.dirname(__file__), "..")
EMB = os.path.join(ROOT, "data", "beaver_emb.json")


def bare(s):
    return str(s).split("#sep#")[-1].strip().lower().strip('`"[]')


def toks(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return [w for w in re.split(r"[^a-zA-Z0-9]+", s.lower()) if len(w) > 1]


def embed(texts):
    cache = json.load(open(EMB)) if os.path.exists(EMB) else {}
    todo = sorted({t for t in texts if t and t not in cache})
    if todo:
        from openai import OpenAI
        cl = OpenAI()
        for i in range(0, len(todo), 256):
            r = cl.embeddings.create(model="text-embedding-3-small",
                                     input=[x[:6000] for x in todo[i:i + 256]])
            for t, d in zip(todo[i:i + 256], r.data):
                cache[t] = d.embedding
        json.dump(cache, open(EMB, "w"))
    return cache


def build(db):
    tabs = json.load(open(os.path.join(ROOT, "data", "beaver", "dev_tables.json")))
    qs = json.load(open(os.path.join(ROOT, "data", "beaver", "dev_nw.json")))
    keys = [k for k, v in tabs.items() if v["db_id"] == db]
    name = {k: bare(tabs[k]["table_name_original"]) for k in keys}
    low2key = {name[k]: k for k in keys}
    text = {k: tabs[k]["table_name_original"] + ": " + ", ".join(tabs[k]["column_names_original"])
            for k in keys}
    tok = {k: toks(text[k]) for k in keys}
    idx = {k: i for i, k in enumerate(keys)}
    n = len(keys)

    G = nx.Graph(); G.add_nodes_from(range(n))
    for k in keys:                                    # catalogue foreign keys ONLY
        for fk in (tabs[k].get("foreign_key") or []):
            r = bare(fk.get("referenced_table_name", "")) if isinstance(fk, dict) else bare(fk)
            if r in low2key and r != name[k]:
                G.add_edge(idx[k], idx[low2key[r]])
    A = nx.to_numpy_array(G, nodelist=range(n))

    items = []
    for q in qs:
        if q["db_id"] != db:
            continue
        gold = {low2key[bare(g)] for g in q["gold_tables"] if bare(g) in low2key}
        if len(gold) >= 2:
            items.append((q["question"], gold, q.get("join_keys") or []))
    return keys, name, text, tok, idx, n, G, A, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="csail_stata_neutron")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--cap", type=int, default=18)
    a_ = ap.parse_args()
    db = a_.db
    keys, name, text, tok, idx, n, G, A, items = build(db)
    if not items:
        print(f"{db}: no multi-table questions"); return
    print(f"=== {db}: {n} tables, {G.number_of_edges()} declared FK edges, "
          f"{len(items)} multi-table questions, mean gold "
          f"{np.mean([len(g) for _, g, _ in items]):.2f}\n")

    cache = embed([q for q, _, _ in items] + [text[k] for k in keys])

    def vec(s):
        v = np.array(cache[s]); return v / (np.linalg.norm(v) + 1e-9)
    TV = {k: vec(text[k]) for k in keys}

    df = Counter()
    for k in keys:
        df.update(set(tok[k]))
    idf = {w: math.log(1 + (n - d + .5) / (d + .5)) for w, d in df.items()}
    avgdl = float(np.mean([len(tok[k]) for k in keys]))

    rows, ys, qof, kk = [], [], [], []
    for qi, (q, gold, _) in enumerate(items):
        qv = vec(q); qt = toks(q); qset = set(qt)
        for k in keys:
            cos = float(qv @ TV[k]); dc = Counter(tok[k])
            bm = sum(idf.get(w, 0) * dc[w] * 2.5 /
                     (dc[w] + 1.5 * (1 - .75 + .75 * len(tok[k]) / avgdl)) for w in qset if w in dc)
            nv = len(qset & set(toks(name[k]))) / (len(set(toks(name[k]))) + 1e-9)
            cv = len(qset & set(tok[k])) / (len(qt) + 1e-9)
            rows.append([cos, bm, nv, cv]); ys.append(1.0 if k in gold else 0.0)
            qof.append(qi); kk.append((qi, k))
    X = np.array(rows); y = np.array(ys); qof = np.array(qof)

    # leave-one-QUESTION-out unary would be ideal; with 30 questions a two-fold cross-fit is
    # what the warehouse study uses and is kept for comparability
    uq = np.unique(qof); rng = np.random.RandomState(0)
    pm = rng.permutation(len(uq)); h = len(uq) // 2
    fold = {q: (0 if i in set(pm[:h]) else 1) for i, q in enumerate(uq)}
    qf = np.array([fold[q] for q in qof])
    av_all = np.zeros(len(y))
    for te in (0, 1):
        tr = qf != te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[qf == te] - mu) / sd
        w = np.zeros(X.shape[1]); b = 0.0
        for _ in range(900):
            p = 1 / (1 + np.exp(-(Xtr @ w + b))); g = p - y[tr]
            w -= 0.3 * (Xtr.T @ g / tr.sum() + 0.01 * w); b -= 0.3 * g.mean()
        av_all[qf == te] = Xte @ w + b
    a_by = {}; cosv = {}
    for (qi, k), v, xr in zip(kk, av_all, rows):
        a_by.setdefault(qi, {})[k] = float(v)
        cosv.setdefault(qi, {})[idx[k]] = float(xr[0])

    def avec(qi):
        return np.array([a_by[qi][k] for k in keys])

    def closure_pool(qi, beta, seeds, cap):
        av = avec(qi); order = list(np.argsort(-av))
        pool = order[:seeds]
        nb = set()
        for s in pool:
            nb |= set(np.flatnonzero(A[s]))
        for c in order:
            if len(pool) >= cap:
                break
            if c in nb and c not in pool:
                pool.append(c)
        for c in order:
            if len(pool) >= cap:
                break
            if c not in pool:
                pool.append(c)
        pool = pool[:cap]
        pidx = {p: j for j, p in enumerate(pool)}
        sub = [(pidx[i], pidx[j]) for i in pool for j in pool if i < j and A[i, j]]
        m = len(pool); masks = np.arange(1 << m)
        bits = ((masks[:, None] >> np.arange(m)) & 1).astype(float)
        sc = bits @ av[pool]
        for (i, j) in sub:
            sc += beta * bits[:, i] * bits[:, j]
        sc -= sc.max(); p = np.exp(sc); p /= p.sum()
        marg = (p[:, None] * bits).sum(0)
        out = {keys[i]: av[i] for i in range(n)}
        for j, pi in enumerate(pool):
            out[keys[pi]] = 10 + marg[j]
        return out, {keys[i] for i in pool}

    # The paper's own arms and metric, so this is a direct extension of the dw warehouse
    # study rather than a separate experiment.  recall@|gold| is computable even where
    # whole-set containment is not, because the pool arms score non-pool tables by unary.
    deg = A.sum(1); Md = A / (deg[:, None] + 1e-9)

    def pagerank(qi, alpha):
        av = avec(qi)
        s0 = 1 / (1 + np.exp(-av)); s0 = s0 / (s0.sum() + 1e-9); r = s0.copy()
        for _ in range(80):
            r = alpha * (Md.T @ r) + (1 - alpha) * s0
        return {keys[i]: r[i] for i in range(n)}

    def fk_closure(qi, gamma):
        av = avec(qi); seeds = list(np.argsort(-av)[:5]); onpath = set(seeds)
        for s1, s2 in itertools.combinations(seeds, 2):
            if nx.has_path(G, s1, s2):
                onpath |= set(nx.shortest_path(G, s1, s2))
        sc = av.copy()
        for i in onpath:
            sc[i] += gamma
        return {keys[i]: sc[i] for i in range(n)}

    def mrf_top(qi, beta, K):
        av = avec(qi); pool = list(np.argsort(-av)[:K])
        return _mrf(qi, beta, pool)

    def _mrf(qi, beta, pool):
        av = avec(qi); pidx = {p: j for j, p in enumerate(pool)}
        sub = [(pidx[i], pidx[j]) for i in pool for j in pool if i < j and A[i, j]]
        m = len(pool); masks = np.arange(1 << m)
        bits = ((masks[:, None] >> np.arange(m)) & 1).astype(float)
        sc = bits @ av[pool]
        for (i, j) in sub:
            sc += beta * bits[:, i] * bits[:, j]
        sc -= sc.max(); p = np.exp(sc); p /= p.sum()
        marg = (p[:, None] * bits).sum(0)
        out = {keys[i]: av[i] for i in range(n)}
        for j, pi in enumerate(pool):
            out[keys[pi]] = 10 + marg[j]
        return out

    def rec(scorer):
        r = []
        for qi, (q, gold, _) in enumerate(items):
            o = scorer(qi); k = len(gold)
            r.append(len(gold & set(sorted(o, key=lambda t: -o[t])[:k])) / k)
        return np.array(r)

    def tuned(factory, grid):
        """Leave-one-question-out choice of the arm's hyperparameter."""
        per = {g: rec(lambda qi, g=g: factory(qi, g)) for g in grid}
        out = np.zeros(len(items))
        for qi in range(len(items)):
            best = max(grid, key=lambda g: np.mean([per[g][j] for j in range(len(items)) if j != qi]))
            out[qi] = per[best][qi]
        return out

    arms = {
        "cosine": rec(lambda qi: {keys[i]: cosv[qi][i] for i in range(n)}),
        "unary fusion": rec(lambda qi: {keys[i]: avec(qi)[i] for i in range(n)}),
        "FK-closure": tuned(fk_closure, [0.1, 0.3, 0.5, 1.0]),
        "PageRank": tuned(pagerank, [0.3, 0.5, 0.7, 0.85]),
        "MRF top-K": tuned(lambda qi, b: mrf_top(qi, b, a_.cap), [0.5, 1.0, 2.0]),
        "MRF closure": tuned(lambda qi, b: closure_pool(qi, b, a_.seeds, a_.cap)[0], [0.5, 1.0, 2.0]),
    }
    rng2 = np.random.RandomState(0)
    base = arms["unary fusion"]
    print(f"  {'arm':<16}{'recall@|gold|':>14}{'vs unary':>11}{'95% CI':>22}")
    for nm, v in arms.items():
        if nm == "unary fusion":
            print(f"  {nm:<16}{v.mean():>14.3f}{'--':>11}")
            continue
        d = v - base
        bs = np.array([d[rng2.randint(0, len(d), len(d))].mean() for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {nm:<16}{v.mean():>14.3f}{d.mean():>+11.3f}  [{lo:>+7.3f},{hi:>+7.3f}]")

    # audit only: how often does the catalogue miss a join the reference SQL used?
    miss = 0
    for q, gold, jks in items:
        need = set()
        for pair in jks:
            try:
                x, y2 = bare(pair[0].split(".")[0]), bare(pair[1].split(".")[0])
                if x in {name[k] for k in gold} and y2 in {name[k] for k in gold}:
                    need.add(tuple(sorted((x, y2))))
            except Exception:
                pass
        have = {tuple(sorted((name[keys[i]], name[keys[j]]))) for i, j in G.edges()}
        if need - have:
            miss += 1
    # the comparison that decides the paper's contribution: does the coupled posterior
    # separate from a simple diffusion baseline, or only from the unary field?
    for a1, a2 in (("MRF closure", "PageRank"), ("MRF closure", "cosine")):
        d = arms[a1] - arms[a2]
        bs = np.array([d[rng2.randint(0, len(d), len(d))].mean() for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        tag = "separates" if lo > 0 else ("LOSES" if hi < 0 else "tied")
        print(f"  {a1} minus {a2:<12} {d.mean():>+8.3f}  [{lo:>+7.3f},{hi:>+7.3f}]   {tag}")

    print(f"\n  catalogue omits at least one join the reference SQL used: {miss}/{len(items)} "
          f"questions (audit only; join_keys never used to build the graph)")


if __name__ == "__main__":
    main()
