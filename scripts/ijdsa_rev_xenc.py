r"""Cross-encoder unary scores, for reviewer A's M8.

M8 asks for a comparison against "a cross-encoder in the style of RESDSQL". That ask is
different in kind from the LLM-prompted linkers in the same comment (CHESS, DIN-SQL, C3): a
cross-encoder is a small supervised reranker whose inference cost is the same order as the
embedding features already in the model, so the cost argument that answers the LLM linkers
does not reach it.

This scores every (question, table) pair with `cross-encoder/ms-marco-MiniLM-L-6-v2`, a
standard off-the-shelf reranker, and caches the result. The table passage is the SAME string
the embedding feature already uses, `schema()[2][t]` = "TableName: col1, col2, ...", so the
cross-encoder sees exactly what the cosine feature sees and the only thing that changes is
the strength of the scorer.

Zero-shot, not fine-tuned on BIRD or Spider. That is deliberate and it is the conservative
direction: a linker fine-tuned on the target benchmark would be stronger still, so if the
coupling gain already shrinks against this one, it would shrink at least as much against a
tuned one.

What this tests. The DDL-only ablation found the coupling is worth MORE when unary evidence
is weaker (+0.040 against +0.033). That is a substitution prediction: structure and a strong
unary channel are substitutes. A cross-encoder moves the unary channel the other way, so the
prediction is that the coupling gain shrinks. This run is the test of the paper's own
mechanism claim with a real linker, rather than the synthetic kappa sweep in
bayes_subgraph_unarystrength.py.

    python scripts/ijdsa_rev_xenc.py bird
    python scripts/ijdsa_rev_xenc.py spider

Writes data/xenc_<ds>.json. No network and no paid API; the model is in the local
HuggingFace cache. Re-running is cheap but the cache makes it free.
"""
from __future__ import annotations
import json, os, sys, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def key(db, q):
    return f"{db}||{q}"


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    out_path = os.path.join(ROOT, "data", f"xenc_{ds}.json")

    saved = sys.argv
    sys.argv = ["x", ds]
    try:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import bayes_subgraph_hbayes as H
        out, sch, _ = H.build_features()
    finally:
        sys.argv = saved

    # (question, table-passage) pairs, in the per-query table order the model uses.
    pairs, index = [], []
    for o in out:
        text = sch[o["db"]][2]
        for t in o["tbls"]:
            pairs.append((o["q"], text[t]))
        index.append((key(o["db"], o["q"]), len(o["tbls"])))
    print(f"=== xenc | {ds} | {len(out)} queries | {len(pairs)} (question, table) pairs ===")

    from sentence_transformers import CrossEncoder
    model = CrossEncoder(MODEL)
    t0 = time.time()
    scores = model.predict(pairs, batch_size=64, show_progress_bar=True)
    print(f"  scored in {time.time() - t0:.1f}s")

    cache, at = {}, 0
    for (k, n) in index:
        cache[k] = [float(x) for x in scores[at:at + n]]
        at += n
    assert at == len(scores), f"consumed {at} of {len(scores)} scores"

    # BIRD dev contains one exactly duplicated question (formula_1, "Show me the season page
    # of year when the race No. 901 took place."), so 639 queries collapse to 638 keys. Both
    # copies share a database, a table list, a gold set and a feature matrix, so they also
    # share a score vector and the collision is harmless. Assert that rather than assume it.
    if len(cache) != len(index):
        seen = {}
        for (k, n) in index:
            if k in seen:
                assert seen[k] == n, f"key {k!r} collides with a different table count"
            seen[k] = n
        print(f"  note: {len(index) - len(cache)} exactly duplicated question(s); "
              f"identical table lists, so one score vector serves both")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"model": MODEL, "ds": ds, "scores": cache}, open(out_path, "w"))
    print(f"  wrote {out_path}  ({len(cache)} queries)")

    # A sanity check worth seeing in the log: does the scorer rank gold tables above the rest?
    import numpy as np
    hit = []
    for o in out:
        s = np.array(cache[key(o["db"], o["q"])])
        gi = [o["tbls"].index(t) for t in o["gold"]]
        top = set(np.argsort(-s)[:len(gi)].tolist())
        hit.append(len(top & set(gi)) / len(gi))
    print(f"  cross-encoder recall@|gold| (unary alone, no graph, no fitting): {np.mean(hit):.3f}")


if __name__ == "__main__":
    main()
