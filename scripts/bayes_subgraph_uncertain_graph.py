r"""An UNCERTAIN join graph: can the structure be inferred when no foreign keys are declared?

PRE-REGISTERED.  Hypothesis, decisive comparison and kill condition fixed before any fitting.

WHY.  Registry #26 recorded Spider 2.0 as infeasible: it has exactly the schema sizes this paper
wants (median 15 tables, where our schema-size stratification says coupling should pay) but its DDLs
declare NO foreign keys at all.  The paper's model conditions on a KNOWN graph G.  Every result in it
therefore assumes a curated artefact that a real warehouse frequently does not ship.  That is a
limitation of the method, not only of one benchmark, and it is worth attacking directly.

THE MODIFICATION.  Replace the known edge set by a posterior over edges.  For each unordered table
pair we compute observable schema evidence -- column-name matches, foreign-key naming conventions,
column-token overlap, table-name overlap, value-token overlap -- and fit a logistic edge model on
DECLARED foreign keys, leave-one-database-out.  The MRF then uses the predicted edge probability as a
weight:

    log p(S | a, w) = sum_{t in S} a_t + beta sum_{t<u} w_tu x_t x_u + c(|S|),

which is the same energy with the 0/1 adjacency replaced by w in [0,1].  Exact enumeration is
unchanged: it already sums over all 2^n masks, and a weighted pair term costs no more than a binary
one.  A hard-thresholded variant (w > 1/2 becomes an edge) is run alongside, because if thresholding
does as well then the weighting buys nothing and should not be claimed.

BIRD and Spider DO declare foreign keys, which is what makes this testable: we can hide them, infer
them, and measure what the inference costs against the declared-graph ceiling.

PRE-REGISTERED PREDICTION.  The inferred-edge model should recover MOST of the declared-edge gain
over the independent selector.  Foreign keys follow strong naming conventions, so edge recovery
should be well above chance, and the coupling only needs the graph to be right where it matters.

FAILURE CONDITION, stated in advance.  If the inferred-edge arm recovers less than HALF the
declared-edge gain over independent at budget k=3 -- a ratio that is only meaningful where the
DECLARED graph itself gains, since otherwise there is no ceiling to recover -- then inferring the join graph is not a viable
route to schemas that do not declare one, Spider 2.0 stays out of reach by this route, and we report
that rather than looking for a fourth feature set.  Reported either way, together with the edge-model
AUC, so a reader can see whether a failure is in the edge model or in the coupling.

A SECOND PRE-REGISTERED CHECK, because a positive result here has an obvious deflationary reading:
if the inferred graph works only because it REDISCOVERS the declared edges, the contribution is an
engineering one.  So we also report the arm run on inferred edges with all declared edges REMOVED
from the candidate set.  If that still helps, the model is finding real structure the DDL omits.

Everything is UNARY_FOLDS=database, the true leave-one-database-out protocol.

    UNARY_FOLDS=database ./.venv/bin/python scripts/bayes_subgraph_uncertain_graph.py [bird|spider]
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

os.environ.setdefault("UNARY_FOLDS", "database")
DS = sys.argv[1] if len(sys.argv) > 1 else "bird"
sys.argv = ["x", DS]

from bayes_subgraph_exact import BETAS, build, schema, value_tokens  # noqa: E402

KS = (2, 3, 4)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def toks(s: str):
    return {w for w in re.split(r"[^a-zA-Z0-9]+", s.lower()) if len(w) > 1}


def singulars(name: str):
    n = norm(name)
    out = {n}
    for suf in ("es", "s"):
        if n.endswith(suf) and len(n) > len(suf) + 1:
            out.add(n[: -len(suf)])
    return out


def pair_features(t, u, cols, vt):
    """Observable evidence that two tables join. No use of the declared foreign keys."""
    ct, cu = cols[t], cols[u]
    nt = {norm(c) for c in ct}
    nu = {norm(c) for c in cu}
    shared = nt & nu
    shared_nonid = {c for c in shared if c not in ("id",)}

    # foreign-key naming convention: a column of one table names the other table plus id
    conv = 0.0
    for a, b, cs in ((t, u, nt), (u, t, nu)):
        for base in singulars(b):
            if any(c == base + "id" or c == base + "_id".replace("_", "") or
                   c == "id" + base for c in cs):
                conv = 1.0
    tk_t, tk_u = toks(" ".join(ct)), toks(" ".join(cu))
    tj = len(tk_t & tk_u) / max(len(tk_t | tk_u), 1)
    ntk_t, ntk_u = toks(t), toks(u)
    ntj = len(ntk_t & ntk_u) / max(len(ntk_t | ntk_u), 1)
    a_, b_ = set(vt.get(t, [])), set(vt.get(u, []))
    vj = len(a_ & b_) / max(len(a_ | b_), 1)
    return np.array([
        1.0 if shared else 0.0,
        1.0 if shared_nonid else 0.0,
        min(len(shared_nonid), 3) / 3.0,
        conv,
        tj,
        ntj,
        vj,
        1.0,
    ])


def fit_logistic(X, y, iters=400, lr=0.3, l2=1e-2):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (y - p) / len(y) - l2 * w
        w += lr * g
    return w


def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s), float)
    r[o] = np.arange(1, len(s) + 1)
    npos, nneg = y.sum(), (1 - y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def enum(n):
    M = 1 << n
    bits = ((np.arange(M)[:, None] >> np.arange(n)) & 1).astype(float)
    return bits, bits.sum(1).astype(int)


def marg_w(av, W, bits, pops, beta):
    """Weighted-pair marginals: energy = sum a_t x_t + beta sum_{t<u} W_tu x_t x_u."""
    e = bits @ av
    if beta != 0.0 and W is not None:
        e = e + beta * 0.5 * np.einsum("mi,ij,mj->m", bits, W, bits)
    e = e - e.max()
    w = np.exp(e)
    w[pops == 0] = 0.0
    return (w[:, None] * bits).sum(0) / max(w.sum(), 1e-300)


def main():
    items, sch, a_by, cos_by, foldq = build()
    dbs = sorted({db for db, _, _ in items})
    print(f"=== Uncertain join graph, true LODO ({DS.upper()}, {len(items)} queries, "
          f"{len(dbs)} DBs)\n")

    # ---- per-database pair table: features, declared label, index map
    P = {}
    for db in dbs:
        orig, tbls, text, tok, cols, edges = sch[db]
        n = len(tbls)
        if n < 2 or n > 14:
            continue
        vt = value_tokens(db)
        vt = {k.lower(): v for k, v in vt.items()}
        decl = set()
        for i, j in edges:
            decl.add((min(i, j), max(i, j)))
        pairs, X, y = [], [], []
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j))
                X.append(pair_features(tbls[i], tbls[j], cols, vt))
                y.append(1.0 if (i, j) in decl else 0.0)
        P[db] = dict(n=n, tbls=tbls, pairs=pairs, X=np.array(X), y=np.array(y), decl=decl)

    use_db = sorted(P)
    tot_pairs = sum(len(P[d]["pairs"]) for d in use_db)
    tot_pos = sum(int(P[d]["y"].sum()) for d in use_db)
    print(f"  {len(use_db)} databases enumerable; {tot_pairs} table pairs, "
          f"{tot_pos} declared foreign-key edges ({100*tot_pos/tot_pairs:.1f}%)\n")

    # ---- leave-one-database-out edge model
    Wsoft, Whard, aucs = {}, {}, []
    for d in use_db:
        Xtr = np.concatenate([P[o]["X"] for o in use_db if o != d])
        ytr = np.concatenate([P[o]["y"] for o in use_db if o != d])
        wgt = fit_logistic(Xtr, ytr)
        s = P[d]["X"] @ wgt
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30)))
        if len(set(P[d]["y"])) > 1:
            aucs.append(auc(P[d]["y"], s))
        n = P[d]["n"]
        Ws, Wh = np.zeros((n, n)), np.zeros((n, n))
        for k, (i, j) in enumerate(P[d]["pairs"]):
            Ws[i, j] = Ws[j, i] = p[k]
            Wh[i, j] = Wh[j, i] = 1.0 if p[k] > 0.5 else 0.0
        Wsoft[d], Whard[d] = Ws, Wh
    print(f"  edge-model AUC, leave-one-database-out: mean {np.nanmean(aucs):.3f} "
          f"over {len(aucs)} databases  (median {np.nanmedian(aucs):.3f})")
    nh = np.mean([Whard[d].sum() / max(P[d]["y"].sum() * 2, 1) for d in use_db])
    print(f"  thresholded graph has {nh:.2f}x as many edges as the declared one\n")

    # ---- declared adjacency, and the "declared edges removed" counterfactual
    Wdecl, Wnovel = {}, {}
    for d in use_db:
        n = P[d]["n"]
        A = np.zeros((n, n))
        for (i, j) in P[d]["decl"]:
            A[i, j] = A[j, i] = 1.0
        Wdecl[d] = A
        Wn = Wsoft[d].copy()
        Wn[A > 0] = 0.0
        Wnovel[d] = Wn

    # ---- precompute per query
    pre = {}
    for qi, (db, q, gold) in enumerate(items):
        if db not in P:
            continue
        tbls = P[db]["tbls"]
        idx = {t: i for i, t in enumerate(tbls)}
        av = np.array([a_by[qi][t] for t in tbls])
        bits, pops = enum(len(tbls))
        pre[qi] = (db, av, bits, pops, {idx[t] for t in gold if t in idx})
    use = sorted(pre)
    print(f"  {len(use)} of {len(items)} queries usable\n")

    ARMS = {"independent": None, "declared edges": Wdecl, "inferred (soft)": Wsoft,
            "inferred (thresholded)": Whard, "inferred, declared removed": Wnovel}

    # ---- beta selected leave-one-database-out, per arm, on its own graph
    def containment(Wby, beta_for):
        out = {k: [] for k in KS}
        for qi in use:
            db, av, bits, pops, gi = pre[qi]
            W = None if Wby is None else Wby[db]
            m = marg_w(av, W, bits, pops, 0.0 if Wby is None else beta_for[db])
            order = np.argsort(-m)
            for k in KS:
                out[k].append(float(gi <= set(order[:k].tolist())))
        return {k: np.array(v) for k, v in out.items()}

    def pick(Wby):
        if Wby is None:
            return {d: 0.0 for d in use_db}
        bf = {}
        for d in use_db:
            tr = [qi for qi in use if pre[qi][0] != d]
            best, bb = -1.0, 0.0
            for b in BETAS:
                rs = []
                for qi in tr:
                    db, av, bits, pops, gi = pre[qi]
                    m = marg_w(av, Wby[db], bits, pops, b)
                    order = np.argsort(-m)[: max(len(gi), 1)]
                    rs.append(len(gi & set(order.tolist())) / max(len(gi), 1))
                if np.mean(rs) > best:
                    best, bb = np.mean(rs), b
            bf[d] = bb
        return bf

    res, betas = {}, {}
    for nm, Wby in ARMS.items():
        bf = pick(Wby)
        betas[nm] = bf
        res[nm] = containment(Wby, bf)

    rng = np.random.RandomState(0)

    def ci(d):
        bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(4000)])
        return np.percentile(bs, [2.5, 97.5])

    print("  Fixed-budget containment; gain is over the independent selector\n")
    print(f"  {'arm':<28}" + "".join(f"{'k='+str(k):>9}" for k in KS)
          + f"{'gain @k=3':>13}{'95% CI':>22}")
    base = res["independent"]
    for nm in ARMS:
        row = "".join(f"{res[nm][k].mean():>9.3f}" for k in KS)
        if nm == "independent":
            print(f"  {nm:<28}{row}{'--':>13}")
        else:
            d = res[nm][3] - base[3]
            lo, hi = ci(d)
            print(f"  {nm:<28}{row}{d.mean():>+13.4f}  [{lo:>+7.4f},{hi:>+7.4f}]")

    gd = (res["declared edges"][3] - base[3]).mean()
    gi_ = (res["inferred (soft)"][3] - base[3]).mean()
    gt = (res["inferred (thresholded)"][3] - base[3]).mean()
    gn = (res["inferred, declared removed"][3] - base[3]).mean()
    print(f"\n  declared-edge gain at k=3            {gd:+.4f}")
    print(f"  inferred-edge gain at k=3            {gi_:+.4f}")
    if gd > 0.005:
        frac = gi_ / gd
        print(f"  fraction of the ceiling recovered    {frac:.3f}   "
              f"{'PASS' if frac >= 0.5 else 'KILL: inferring the graph does not carry the gain'}")
    else:
        print(f"  fraction of the ceiling recovered    n/a -- the DECLARED graph itself gains")
        print(f"  {'':36}{gd:+.4f} here, so there is no ceiling to")
        print(f"  {'':36}recover and this test is uninformative")
        print(f"  {'':36}on this dataset, not failed by the edge model.")
    print(f"  soft vs thresholded                  {gi_-gt:+.4f}   "
          f"({'weighting helps' if gi_ - gt > 0 else 'thresholding suffices; do not claim weighting'})")
    print(f"  with declared edges REMOVED          {gn:+.4f}   "
          f"({'finds structure the DDL omits' if gn > 0 else 'gain is rediscovery of declared edges'})")
    d = res["inferred (soft)"][3] - res["declared edges"][3]
    lo, hi = ci(d)
    print(f"\n  inferred minus declared: {d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  "
          f"{'indistinguishable' if lo <= 0 <= hi else ('inferred WORSE' if hi < 0 else 'inferred BETTER')}")


if __name__ == "__main__":
    main()
