"""Exact-posterior pilot for the Bayesian subgraph-selection paper (BA target).

Schema graphs are tiny (<=14 tables here), so the joint MRF posterior
    p(x) ∝ exp( sum_t a_t x_t + beta sum_{(s,t) in E} x_s x_t )
is computed EXACTLY by enumerating all 2^n configurations -- no greedy, no MCMC. This script answers the
three "is there something to talk about" questions for the paper:

  (1) EXACT vs GREEDY: does the exact posterior recover cosine-invisible bridge tables at least as well as
      the interpretable greedy belief-growth? (greedy is the story; exact is the object)
  (2) UQ IS THE PAYOFF: are the posterior credible sets over subgraphs calibrated? -- both marginal
      reliability (per-table P(relevant)) and config-level credible-region coverage (does the gold subset
      fall in the level-L HPD set L-fraction of the time?).
  (3) THE BETA STORY: recall/precision/bridge-recovery vs the coupling beta, tying back to the recovery
      window delta/k < beta < |a_r|/k'.

Unary log-odds a_t and the coupling beta are BOTH cross-fit (held out on the other query fold), so every
number is out-of-sample. Reuses cached embeddings; no API, no GPU.
  ./.venv/bin/python scripts/bayes_subgraph_exact.py
"""
from __future__ import annotations
import glob, json, math, os, re, sys, threading
sys.path.insert(0, os.path.dirname(__file__))
from collections import Counter
import numpy as np
import sqlite3, sqlglot
from sqlglot import exp

ROOT = os.path.join(os.path.dirname(__file__), "..")
BETAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
TAU = 0.5
# "query" reproduces the original cross-fit; "database" is true leave-one-database-out.
UNARY_FOLDS = os.environ.get("UNARY_FOLDS", "query")

DATASET = sys.argv[1] if len(sys.argv) > 1 else "bird"
if DATASET == "bird":
    CFG = dict(samples="data/bird_samples.json",
               dbpath=lambda db: os.path.join(ROOT, "data", "bird", "db", f"{db}.sqlite"),
               emb=os.path.join(ROOT, "data", "bridge_emb.json"), seed=None,
               valcache=os.path.join(ROOT, "data", "bird_value_tokens.json"))
elif DATASET == "bird11":
    # Reviewer A's M6: BIRD dev has 11 databases, the submitted sample used 8. The three that
    # were missing -- card_games, codebase_community, european_football_2 -- were absent only
    # because their .sqlite files were never downloaded, NOT for any methodological reason:
    # all three have |V| <= 14 (6, 7, 8 tables) so exact enumeration applies to them. Their
    # schemas come from dev_tables.json via the fallback in schema(). Value tokens need the
    # database files and so are unavailable for them, which means this variant must be run in
    # DDL-only mode (`ddl`), where the value-match feature is zeroed for every database and
    # the feature set stays homogeneous. Compare against `ddl` on `bird`, not against `xfit`.
    CFG = dict(samples="data/bird_samples_11db.json",
               dbpath=lambda db: os.path.join(ROOT, "data", "bird", "db", f"{db}.sqlite"),
               emb=os.path.join(ROOT, "data", "bird11_emb.json"),
               seed=os.path.join(ROOT, "data", "bridge_emb.json"),
               valcache=os.path.join(ROOT, "data", "bird_value_tokens.json"),
               tables_json=os.path.join(ROOT, "data", "bird", "dev_tables.json"))
elif DATASET == "bird_full":
    # Reviewer A's M6, the BIRD half. The submitted BIRD analysis used 8 of the 11 dev databases,
    # and the 11 -> 8 reduction was entirely three missing .sqlite files, not the |V| <= 14 limit:
    # every BIRD dev schema has at most 13 tables. This adds the 69 train-split databases, disjoint
    # from dev by construction (zero db_id overlap, asserted in the builder), for 72 databases with
    # 2-13 tables. Built by scripts/build_bird_full.py; see that file for provenance.
    #
    # DDL-ONLY BY NECESSITY, exactly as spider_full: dbpath points at a directory that does not
    # exist, so schema() falls back to tables.json and value_tokens() returns {} without creating
    # anything. Every fit must set DDL=1; compare against `ddl` on bird, never against `xfit`.
    #
    # TEN of these databases declare no foreign keys at all. They have no edges, so they inform
    # alpha_d but not beta_d, whose posterior for them is the prior. They are kept so the corpus is
    # the whole corpus; the sensitivity check that drops them is a separate run.
    CFG = dict(samples="data/bird_full_samples.json",
               dbpath=lambda db: os.path.join(ROOT, "data", "_bird_full_no_sqlite", f"{db}.sqlite"),
               emb=os.path.join(ROOT, "data", "bird_full_emb.json"),
               seed=os.path.join(ROOT, "data", "bird11_emb.json"),
               valcache=os.path.join(ROOT, "data", "_bird_full_no_valcache.json"),
               tables_json=os.path.join(ROOT, "data", "bird_full", "tables.json"))
elif DATASET == "bird_big":
    # Reviewer B's Comment 1(b): the schemas exact enumeration CANNOT reach. These are the eight
    # BIRD databases above 14 tables, from `books` at 15 to `works_cycles` at 65, carrying 2,289
    # multi-table questions, which build_bird_full.py counts and skips as `bigschema`. They are
    # disjoint from bird_full by construction (the opposite size filter), so a model fitted on the
    # 72 small-schema databases has seen none of them.
    #
    # NOTHING HERE CAN BE ENUMERATED EXACTLY. 2^65 is not a number of configurations. Every
    # prediction on this dataset must go through the candidate-restricted inference of
    # \S\ref{sec:candidate} with a capped foreign-key closure pool. Loading it for an exact fit
    # would hang rather than fail, so scripts that enumerate must refuse it explicitly.
    #
    # DDL-only by necessity, like bird_full and spider_full: dbpath points nowhere, so schema()
    # falls back to tables.json and value_tokens() returns {}.
    CFG = dict(samples="data/bird_big_samples.json",
               dbpath=lambda db: os.path.join(ROOT, "data", "_bird_big_no_sqlite", f"{db}.sqlite"),
               emb=os.path.join(ROOT, "data", "bird_big_emb.json"),
               seed=os.path.join(ROOT, "data", "bird11_emb.json"),
               valcache=os.path.join(ROOT, "data", "_bird_big_no_valcache.json"),
               tables_json=os.path.join(ROOT, "data", "bird_big", "tables.json"))
elif DATASET == "spider_full":
    # Reviewer A's M6: the submitted analysis used Spider's DEV split only, 20 databases, which
    # was never a methodological choice but simply what had been downloaded. This adds the 140
    # train_spider databases and the 6 in train_others, disjoint from dev by construction, for 159
    # databases with 2-14 tables. Built by scripts/build_spider_full.py from the public archive.
    #
    # DDL-ONLY BY NECESSITY. Only schemas and questions were extracted, not the .sqlite files, so
    # dbpath deliberately points at a directory that does not exist. schema() then falls back to
    # tables.json and value_tokens() returns {} without creating anything. Every fit must set
    # DDL=1 so the value-match feature is zeroed for ALL databases and the feature set stays
    # homogeneous; compare against `ddl` on spider, never against `xfit`, exactly as bird11.
    CFG = dict(samples="data/spider_full_samples.json",
               dbpath=lambda db: os.path.join(ROOT, "data", "_spider_full_no_sqlite", f"{db}.sqlite"),
               emb=os.path.join(ROOT, "data", "spider_full_emb.json"),
               seed=os.path.join(ROOT, "data", "spider_subgraph_emb.json"),
               valcache=os.path.join(ROOT, "data", "_spider_full_no_valcache.json"),
               tables_json=os.path.join(ROOT, "data", "spider_full", "tables.json"))
elif DATASET == "spider":
    _SP = {os.path.basename(p)[:-7]: p for p in glob.glob(os.path.join(ROOT, "data", "spider_db", "**", "*.sqlite"), recursive=True)}
    CFG = dict(samples="data/spider_samples_multi.json",
               dbpath=lambda db: _SP[db],
               emb=os.path.join(ROOT, "data", "spider_subgraph_emb.json"),
               seed=os.path.join(ROOT, "data", "embeddings.json"),
               valcache=os.path.join(ROOT, "data", "spider_value_tokens.json"))
else:
    raise SystemExit(f"unknown dataset {DATASET!r} (use bird|spider|bird11|spider_full|bird_full|bird_big)")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def toks(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(s))
    return [w for w in re.split(r"[^a-zA-Z0-9]+", s.lower()) if len(w) > 1]


def schema_from_tables_json(db):
    """Schema from BIRD's dev_tables.json, for databases whose .sqlite file is not on disk.

    Returns the same 6-tuple as schema(). No row access, so value_tokens() yields nothing for
    these databases and they must be used in DDL-only mode.
    """
    for e in json.load(open(CFG["tables_json"])):
        if e["db_id"] != db:
            continue
        orig = list(e["table_names_original"])
        tbls = [t.lower() for t in orig]
        cols = {t.lower(): [] for t in tbls}
        for ti, cn in e["column_names_original"]:
            if ti >= 0:
                cols[tbls[ti]].append(cn)
        text, tok = {}, {}
        for i, t in enumerate(orig):
            cc = cols[tbls[i]]
            text[tbls[i]] = f"{t}: " + ", ".join(cc)
            tok[tbls[i]] = toks(t + " " + " ".join(cc))
        edges = []
        for a, b in e.get("foreign_keys", []):
            ta, tb = e["column_names_original"][a][0], e["column_names_original"][b][0]
            if ta >= 0 and tb >= 0 and ta != tb:
                edges.append((ta, tb))
        return orig, tbls, text, tok, cols, dedup_edges(edges)
    raise SystemExit(f"{db!r} not found in {CFG['tables_json']}")


def dedup_edges(edges):
    """Collapse repeated foreign-key edges between the same table pair.

    PRAGMA foreign_key_list and dev_tables.json both report one row per FK COLUMN pair, so a
    table pair joined on several column pairs appears several times. The pair statistic
    T(S) = sum_{(s,t) in E} x_s x_t then counts that pair once per column pair, which silently
    weights the coupling by FK multiplicity. The model as described in the paper is an
    unweighted scalar coupling on the schema graph, so the multiplicity is unintended.

    It bites hardest on star schemas. european_football_2 has 7 tables and 5 distinct FK pairs
    but 29 rows, because Match references Player from 22 columns (home_player_1..11,
    away_player_1..11). That pair carries 22x the coupling of any other.

    DEDUP_EDGES=1 turns this on. Default off so existing runs and the drift guard are
    unchanged; see reviews/LODO_result.md section 12 for what it changes.
    """
    if os.environ.get("DEDUP_EDGES") != "1":
        return edges
    seen, out = set(), []
    for (a, b) in edges:
        k = (a, b) if a <= b else (b, a)
        if k not in seen:
            seen.add(k); out.append((a, b))
    return out


def schema(db):
    path = CFG["dbpath"](db)
    if CFG.get("tables_json") and not (os.path.exists(path) and os.path.getsize(path) > 0):
        return schema_from_tables_json(db)
    c = sqlite3.connect(path)
    orig = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    if not orig and CFG.get("tables_json"):
        return schema_from_tables_json(db)
    tbls = [t.lower() for t in orig]; text, tok, cols = {}, {}, {}
    for t in orig:
        cc = [r[1] for r in c.execute(f"PRAGMA table_info(`{t}`)").fetchall()]
        text[t.lower()] = f"{t}: " + ", ".join(cc); tok[t.lower()] = toks(t + " " + " ".join(cc))
        cols[t.lower()] = cc
    idx = {t: i for i, t in enumerate(tbls)}; edges = []
    for t in orig:
        for r in c.execute(f"PRAGMA foreign_key_list(`{t}`)").fetchall():
            ref = (r[2] or "").lower()
            if ref in idx and ref != t.lower():
                edges.append((idx[t.lower()], idx[ref]))
    return orig, tbls, text, tok, cols, dedup_edges(edges)


def value_tokens(db):
    path = CFG["valcache"]
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if db in cache:
        return cache[db]
    path = CFG["dbpath"](db)
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        # No database file, so no rows to scan. Connecting would CREATE an empty file.
        return {}
    c = sqlite3.connect(path)
    orig = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    out = {}
    for t in orig:
        tt = set(); timer = threading.Timer(5.0, c.interrupt); timer.start()
        try:
            for row in c.execute(f"SELECT * FROM `{t}` LIMIT 500").fetchall():
                for cell in row:
                    if isinstance(cell, str) and len(cell) < 60:
                        tt |= set(toks(cell))
        except Exception:
            pass
        finally:
            timer.cancel()
        out[t.lower()] = sorted(tt)
    cache[db] = out; json.dump(cache, open(path, "w"))
    return out


def embed_local(texts):
    """Open-weight encoder, for reviewer B comment 5's robustness-across-representations ask.

    BAAI/bge-small-en-v1.5 via sentence-transformers, 384-dim against text-embedding-3-small's
    1536. Only cosine similarities are used downstream, so the dimension change is immaterial.
    Runs offline from the local HuggingFace cache; no API and no cost. Its own cache file, so
    the OpenAI embeddings are never mixed with these.
    """
    path = CFG["emb"].replace(".json", "_bge.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = sorted({t for t in texts if t not in cache})
    if todo:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("BAAI/bge-small-en-v1.5")
        for i in range(0, len(todo), 256):
            chunk = todo[i:i + 256]
            for t, v in zip(chunk, m.encode(chunk, show_progress_bar=False)):
                cache[t] = [float(x) for x in v]
        json.dump(cache, open(path, "w"))
    return cache


def embed(texts):
    """Embedding cache: read from emb file (+ optional read-only seed), API only for genuine misses."""
    if os.environ.get("EMB") == "bge":
        return embed_local(texts)
    cache = json.load(open(CFG["emb"])) if os.path.exists(CFG["emb"]) else {}
    seed = json.load(open(CFG["seed"])) if CFG["seed"] and os.path.exists(CFG["seed"]) else {}
    for t in list(texts):
        if t not in cache and t in seed:
            cache[t] = seed[t]
    todo = sorted({t for t in texts if t not in cache})
    if todo:
        from openai import OpenAI
        cl = OpenAI()
        for i in range(0, len(todo), 256):
            r = cl.embeddings.create(model="text-embedding-3-small", input=todo[i:i+256])
            for t, d in zip(todo[i:i+256], r.data):
                cache[t] = d.embedding
        json.dump(cache, open(CFG["emb"], "w"))  # side cache only (never rewrites the seed)
    return cache


# ---------------------------------------------------------------- feature build + cross-fit unary a_t
def build():
    samp = list(json.load(open(os.path.join(ROOT, CFG["samples"]))).values())
    dbs = sorted(set(e["db_id"] for e in samp))
    sch = {db: schema(db) for db in dbs}
    valtok = {db: value_tokens(db) for db in dbs}
    need = []
    for db in dbs:
        _, tbls, text, _, cols, _ = sch[db]
        need += list(text.values())
        for t in tbls:
            need += cols[t]
    need += [e["question"] for e in samp]
    cache = embed(need)

    def vec(s):
        v = np.array(cache[s]); return v / (np.linalg.norm(v) + 1e-9)

    items = []
    for e in samp:
        db = e["db_id"]; tbls = sch[db][1]
        if e["question"] not in cache:
            continue
        try:
            g = sqlglot.parse_one(e["gold"], dialect="sqlite")
            gold = {x.name.lower() for x in g.find_all(exp.Table)} & set(tbls)
        except Exception:
            continue
        if len(gold) >= 2:
            items.append((db, e["question"], gold))

    rows, ys, qids, keys = [], [], [], []
    for qi, (db, q, gold) in enumerate(items):
        orig, tbls, text, tok, cols, edges = sch[db]
        df = Counter()
        for t in tbls:
            df.update(set(tok[t]))
        N = len(tbls); idf = {w: math.log(1 + (N - n + .5) / (n + .5)) for w, n in df.items()}
        avgdl = np.mean([len(tok[t]) for t in tbls]); qt = toks(q); qset = set(qt); qv = vec(q)
        for t in tbls:
            cos = float(qv @ vec(text[t]))
            dc = Counter(tok[t]); bm = sum(idf.get(w, 0) * dc[w] * 2.5 / (dc[w] + 1.5 * (1 - .75 + .75 * len(tok[t]) / avgdl)) for w in qset if w in dc)
            name_ov = len(qset & set(toks(t))) / (len(set(toks(t))) + 1e-9)
            col_ov = len(qset & set(tok[t])) / (len(qt) + 1e-9)
            mcc = max((float(qv @ vec(c)) for c in cols[t]), default=0.0)
            vm = len(qset & set(valtok[db].get(t, []))) / (len(qt) + 1e-9)
            rows.append([cos, bm, name_ov, col_ov, mcc, vm]); ys.append(1 if t in gold else 0)
            qids.append(qi); keys.append((qi, t))
    X = np.array(rows, float); y = np.array(ys, float); qids = np.array(qids)

    uq = np.unique(qids); rng = np.random.RandomState(0); perm = rng.permutation(len(uq)); half = len(uq) // 2
    foldq = {q: (0 if i in set(perm[:half]) else 1) for i, q in enumerate(uq)}
    qfold = np.array([foldq[q] for q in qids])

    a = np.zeros(len(y)); cosv = X[:, 0].copy()

    def _fit(tr_mask, te_mask):
        mu, sd = X[tr_mask].mean(0), X[tr_mask].std(0) + 1e-9
        Xtr, Xte = (X[tr_mask] - mu) / sd, (X[te_mask] - mu) / sd
        w = np.zeros(X.shape[1]); b = 0.0
        for _ in range(900):
            pp = sigmoid(Xtr @ w + b); g = pp - y[tr_mask]
            w -= 0.3 * (Xtr.T @ g / tr_mask.sum() + 0.01 * w); b -= 0.3 * g.mean()
        return Xte @ w + b

    if UNARY_FOLDS == "database":
        # TRUE leave-one-database-out for the unary field.  The query-fold default below lets
        # queries from a database contribute to the unary weights used on OTHER queries of that
        # same database, which is a database-SEEN protocol; any analysis that calls itself
        # leave-one-database-out has to fit the unary this way as well as the coupling.
        qdb = np.array([items[q][0] for q in qids])
        for d in sorted(set(qdb)):
            te_mask = qdb == d
            if te_mask.sum() == 0 or (~te_mask).sum() == 0:
                continue
            a[te_mask] = _fit(~te_mask, te_mask)
    else:
        for te in (0, 1):
            a[qfold == te] = _fit(qfold != te, qfold == te)
    a_by, cos_by = {}, {}
    for (qi, t), av, cv in zip(keys, a, cosv):
        a_by.setdefault(qi, {})[t] = float(av); cos_by.setdefault(qi, {})[t] = float(cv)
    return items, sch, a_by, cos_by, foldq


# ---------------------------------------------------------------- exact joint posterior over subsets
def posterior(db, a_vec, edges, beta):
    """Return (bits [2^n x n], probs [2^n]) for the exact MRF posterior."""
    n = len(a_vec)
    masks = np.arange(1 << n)
    bits = ((masks[:, None] >> np.arange(n)) & 1).astype(float)
    score = bits @ a_vec
    if beta and edges:
        ec = np.zeros(len(masks))
        for (i, j) in edges:
            ec += bits[:, i] * bits[:, j]
        score = score + beta * ec
    score -= score.max(); p = np.exp(score); p /= p.sum()
    return bits, p


def marginals(db, sch, a_by, qi, beta):
    tbls, edges = sch[db][1], sch[db][5]
    av = np.array([a_by[qi][t] for t in tbls])
    bits, p = posterior(db, av, edges, beta)
    m = (p[:, None] * bits).sum(0)
    return {t: float(m[i]) for i, t in enumerate(tbls)}


# ---------------------------------------------------------------- greedy belief-growth (the story)
def greedy(db, sch, a_by, qi, beta, tau=TAU):
    tbls, edges = sch[db][1], sch[db][5]
    nbr = {t: set() for t in tbls}
    for i, j in edges:
        nbr[tbls[i]].add(tbls[j]); nbr[tbls[j]].add(tbls[i])
    a = {t: a_by[qi][t] for t in tbls}; committed = []
    while True:
        rem = [t for t in tbls if t not in committed]
        if not rem:
            break
        pick = max(rem, key=lambda t: a[t])
        if sigmoid(a[pick]) < tau:
            break
        committed.append(pick)
        for t in nbr[pick]:
            if t not in committed:
                a[t] += beta
    return set(committed)


# ---------------------------------------------------------------- held-out beta selection
def pick_beta(items, sch, a_by, train_ids):
    best_b, best_r = 0.0, -1.0
    for b in BETAS:
        rs = []
        for qi in train_ids:
            db, q, gold = items[qi]
            m = marginals(db, sch, a_by, qi, b)
            ranked = sorted(sch[db][1], key=lambda t: -m[t])
            rs.append(len(gold & set(ranked[:len(gold)])) / len(gold))
        if np.mean(rs) > best_r:
            best_r, best_b = np.mean(rs), b
    return best_b


# ---------------------------------------------------------------- metrics
def bridge_flags(items, sch, a_by, qi):
    """Gold tables that the independent selector misses (prior rank below |gold| AND prior P<tau)."""
    db, q, gold = items[qi]; tbls = sch[db][1]; a0 = a_by[qi]
    pr = {t: r for r, t in enumerate(sorted(tbls, key=lambda x: -a0[x]))}
    return [t for t in gold if pr[t] >= len(gold) and sigmoid(a0[t]) < TAU]


def main():
    items, sch, a_by, cos_by, foldq = build()
    n = len(items)
    print(f"=== Exact-posterior pilot ({DATASET.upper()}, {n} multi-table queries, {len(sch)} DBs) ===")
    print("unary a_t and beta both cross-fit (held out on the other query fold)\n")

    # held-out beta per fold
    beta_te = {}
    for te in (0, 1):
        tr_ids = [qi for qi in range(n) if foldq[qi] != te]
        beta_te[te] = pick_beta(items, sch, a_by, tr_ids)
    print(f"held-out beta: fold0={beta_te[0]}, fold1={beta_te[1]}\n")

    def bstar(qi):
        return beta_te[foldq[qi]]

    # ---- (1) EXACT vs GREEDY: recall@|gold|, precision, bridge recovery -----------------------------
    print("(1) EXACT posterior vs GREEDY belief-growth (held-out beta), and the independent baseline:")
    print(f"  {'method':<26}{'recall@|g|':>12}{'precision':>11}{'bridge-rec':>12}{'n_bridge':>10}")

    def eval_selector(select, use_rank=False):
        recs, precs, bh, bt = [], [], 0, 0
        for qi in range(n):
            db, q, gold = items[qi]; tbls = sch[db][1]
            sel = select(qi)
            recs.append(len(gold & sel) / len(gold))
            precs.append(len(gold & sel) / max(len(sel), 1))
            for tb in bridge_flags(items, sch, a_by, qi):
                bt += 1; bh += (tb in sel)
        return np.mean(recs), np.mean(precs), (bh / max(bt, 1)), bt

    # cosine top-|gold|
    def sel_cos(qi):
        db, q, gold = items[qi]; ranked = sorted(sch[db][1], key=lambda t: -cos_by[qi][t])
        return set(ranked[:len(gold)])
    # exact marginal top-|gold| (rank) and marginal>tau (set)
    def sel_exact_rank(qi):
        db, q, gold = items[qi]; m = marginals(db, sch, a_by, qi, bstar(qi))
        return set(sorted(sch[db][1], key=lambda t: -m[t])[:len(gold)])
    def sel_exact_thresh(qi):
        db, q, gold = items[qi]; m = marginals(db, sch, a_by, qi, bstar(qi))
        s = {t for t in sch[db][1] if m[t] >= TAU}
        return s or {max(sch[db][1], key=lambda t: m[t])}
    def sel_greedy(qi):
        return greedy(items[qi][0], sch, a_by, qi, bstar(qi))
    def sel_indep_rank(qi):  # beta=0 marginal at MATCHED cardinality: isolates coupling from budget
        db, q, gold = items[qi]; m = marginals(db, sch, a_by, qi, 0.0)
        return set(sorted(sch[db][1], key=lambda t: -m[t])[:len(gold)])
    def sel_indep_thresh(qi):  # beta=0 marginal (== per-table sigmoid) thresholded
        db, q, gold = items[qi]; m = marginals(db, sch, a_by, qi, 0.0)
        s = {t for t in sch[db][1] if m[t] >= TAU}
        return s or {max(sch[db][1], key=lambda t: m[t])}

    for name, fn in [("cosine top-|g|", sel_cos), ("independent (b=0) top-|g|", sel_indep_rank),
                     ("independent (b=0) >tau", sel_indep_thresh),
                     ("greedy growth >tau", sel_greedy), ("exact marg >tau", sel_exact_thresh),
                     ("exact marg top-|g|", sel_exact_rank)]:
        r, p, br, bt = eval_selector(fn)
        print(f"  {name:<26}{r:>12.3f}{p:>11.3f}{br:>12.1%}{bt:>10}")

    # ---- (2) CALIBRATION of the posterior -----------------------------------------------------------
    print("\n(2) UQ CALIBRATION of the exact posterior (held-out beta):")
    # (2a) marginal reliability: bin per-table P(relevant), compare to empirical gold rate
    def reliability(beta_fn, nbins=10):
        conf, hit = [], []
        for qi in range(n):
            db, q, gold = items[qi]
            m = marginals(db, sch, a_by, qi, beta_fn(qi))
            for t in sch[db][1]:
                conf.append(m[t]); hit.append(1.0 if t in gold else 0.0)
        conf = np.array(conf); hit = np.array(hit)
        edges = np.linspace(0, 1, nbins + 1); ece = 0.0; N = len(conf); rows = []
        for b in range(nbins):
            lo, hi = edges[b], edges[b + 1]
            m = (conf >= lo) & (conf < hi if b < nbins - 1 else conf <= hi)
            if m.sum() == 0:
                continue
            c, a_, w = conf[m].mean(), hit[m].mean(), m.sum() / N
            ece += w * abs(c - a_); rows.append((lo, hi, m.sum(), c, a_))
        return ece, rows

    for label, bfn in [("independent (b=0)", lambda qi: 0.0), ("coupled (held-out b)", bstar)]:
        ece, rows = reliability(bfn)
        print(f"  marginal ECE, {label:<22}: {ece:.3f}")
    ece, rows = reliability(bstar)
    print("    reliability (coupled): [bin]  n   conf   emp")
    for lo, hi, cnt, c, a_ in rows:
        print(f"      {lo:.1f}-{hi:.1f}  {int(cnt):>5}  {c:.2f}  {a_:.2f}")

    # (2b) config-level credible-region coverage: does the gold subset land in the level-L HPD set?
    print("  credible-region coverage (does gold subgraph fall in level-L HPD set?):")
    levels = [0.5, 0.8, 0.9, 0.95, 0.99]
    cover = {L: 0 for L in levels}; setsz = {L: [] for L in levels}
    for qi in range(n):
        db, q, gold = items[qi]; tbls = sch[db][1]
        av = np.array([a_by[qi][t] for t in tbls])
        bits, p = posterior(db, av, sch[db][5], bstar(qi))
        gold_bits = np.array([1.0 if t in gold else 0.0 for t in tbls])
        gidx = int(np.where((bits == gold_bits).all(1))[0][0])
        order = np.argsort(-p); cum = np.cumsum(p[order])
        for L in levels:
            k = int(np.searchsorted(cum, L) + 1)  # smallest HPD set reaching mass L
            inset = np.isin(gidx, order[:k])
            cover[L] += bool(inset); setsz[L].append(k)
    print(f"    {'nominal':>8}{'coverage':>10}{'avg |HPD set|':>15}")
    for L in levels:
        print(f"    {L:>8.2f}{cover[L]/n:>10.2f}{np.mean(setsz[L]):>15.1f}")

    # ---- (2c) CALIBRATION FIX: Platt recalibration of the coupled posterior ------------------------
    # Pure temperature FAILS here: the reliability curve crosses BELOW the diagonal (conf>0.5 but emp<0.5),
    # a downward bias temperature (which fixes 0.5->0.5) cannot remove. So recalibrate the marginal logit
    # with a 2-param logistic map p_cal = sigmoid(A*logit(m) + B): A<1 tempers over-sharpening, B<0 removes
    # the bias. Both are monotone in m -> recall@|g| / top-|g| ranking metrics are UNCHANGED. Honest CV:
    # the recalibrator for test fold te is fit on the OTHER fold's marginals computed at te's SAME beta.
    print("\n(2c) CALIBRATION FIX: Platt recalibration of the coupled marginals (held out):")

    def collect_logit_hit(qi_list, beta):
        lg, hit = [], []
        for qi in qi_list:
            db, q, gold = items[qi]
            m = marginals(db, sch, a_by, qi, beta)
            for t in sch[db][1]:
                mc = min(max(m[t], 1e-6), 1 - 1e-6)
                lg.append(math.log(mc / (1 - mc))); hit.append(1.0 if t in gold else 0.0)
        return np.array(lg), np.array(hit)

    def fit_platt(lg, hit):
        A, B = 1.0, 0.0
        for _ in range(500):
            p = sigmoid(A * lg + B); g = p - hit
            gA = (g * lg).mean(); gB = g.mean()
            A -= 0.1 * gA; B -= 0.1 * gB
        return A, B

    AB_te = {}
    for te in (0, 1):
        tr_ids = [qi for qi in range(n) if foldq[qi] != te]
        lg, hit = collect_logit_hit(tr_ids, beta_te[te])  # OTHER fold, computed at THIS fold's beta
        AB_te[te] = fit_platt(lg, hit)
    print(f"  fitted (A,B): fold0=({AB_te[0][0]:.2f},{AB_te[0][1]:.2f}), fold1=({AB_te[1][0]:.2f},{AB_te[1][1]:.2f})"
          f"  (A<1 tempers, B<0 de-biases)")

    def ece_of(conf, hit, nbins=10):
        edges = np.linspace(0, 1, nbins + 1); N = len(conf); e = 0.0
        for b in range(nbins):
            lo, hi = edges[b], edges[b + 1]
            msk = (conf >= lo) & (conf < hi if b < nbins - 1 else conf <= hi)
            if msk.sum():
                e += msk.sum() / N * abs(conf[msk].mean() - hit[msk].mean())
        return e

    def platt_marg(qi):
        db, q, gold = items[qi]; A, B = AB_te[foldq[qi]]
        m = marginals(db, sch, a_by, qi, bstar(qi))
        out = {}
        for t in sch[db][1]:
            mc = min(max(m[t], 1e-6), 1 - 1e-6); out[t] = sigmoid(A * math.log(mc / (1 - mc)) + B)
        return out

    conf_raw, conf_cal, hit_all = [], [], []
    for qi in range(n):
        db, q, gold = items[qi]; m = marginals(db, sch, a_by, qi, bstar(qi)); pc = platt_marg(qi)
        for t in sch[db][1]:
            conf_raw.append(m[t]); conf_cal.append(pc[t]); hit_all.append(1.0 if t in gold else 0.0)
    conf_raw, conf_cal, hit_all = np.array(conf_raw), np.array(conf_cal), np.array(hit_all)
    print(f"  marginal ECE:  coupled raw {ece_of(conf_raw, hit_all):.3f}  ->  Platt-calibrated {ece_of(conf_cal, hit_all):.3f}"
          f"  (independent b=0 was {reliability(lambda qi: 0.0)[0]:.3f})")
    r, p, br, bt = eval_selector(lambda qi: {t for t in sch[items[qi][0]][1] if platt_marg(qi)[t] >= TAU}
                                 or {max(sch[items[qi][0]][1], key=lambda t: platt_marg(qi)[t])})
    print(f"  after calibration (P_cal>tau set):  recall {r:.3f}  precision {p:.3f}  bridge-rec {br:.1%}")
    print("  (Platt map is monotone -> recall@|g| / top-|g| ranking metrics are unchanged by construction.)")

    # ---- (3) BETA STORY: sweep -----------------------------------------------------------------------
    print("\n(3) BETA tradeoff on exact marginals (thresholded at tau; all queries):")
    print(f"  {'beta':>6}{'recall@|g|':>12}{'precision':>11}{'bridge-rec':>12}")
    for b in BETAS:
        recs, precs, bh, bt = [], [], 0, 0
        for qi in range(n):
            db, q, gold = items[qi]; m = marginals(db, sch, a_by, qi, b)
            sel = {t for t in sch[db][1] if m[t] >= TAU} or {max(sch[db][1], key=lambda t: m[t])}
            recs.append(len(gold & sel) / len(gold)); precs.append(len(gold & sel) / max(len(sel), 1))
            for tb in bridge_flags(items, sch, a_by, qi):
                bt += 1; bh += (tb in sel)
        print(f"  {b:>6.1f}{np.mean(recs):>12.3f}{np.mean(precs):>11.3f}{bh/max(bt,1):>12.1%}")
    print("\n  (recall/bridge-recovery rise then precision falls as beta grows -> the recovery window.)")


if __name__ == "__main__":
    main()
