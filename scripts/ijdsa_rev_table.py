r"""Consolidate every IJDSA revision run into one structured results file.

The findings ledger (reviews/LODO_result.md) is prose and grew section by section. This is the
machine-readable counterpart: one pass over every dump in reviews/runs, emitting

    paper/2-subgraph-ijdsa/results/results.json   every cell, for pulling numbers while writing
    paper/2-subgraph-ijdsa/results/RESULTS.md     the same thing as readable tables

Numbers only. The reviewer reports stay in reviews/, which is gitignored; these are the paper's
own results and are tracked, so a table in the manuscript can be checked against them.

Every interval is the database-clustered bootstrap of ijdsa_rev_analyse.py: 20,000 draws,
databases resampled with replacement, every query in a drawn database carried, NaN draws
dropped, and RESOLVED requires the interval to exclude zero on both sides.

    python scripts/ijdsa_rev_table.py

Re-run it after any new dump; it rebuilds from whatever is on disk.
"""
from __future__ import annotations
import json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "paper", "2-subgraph-ijdsa", "reviews", "runs")
OUT = os.path.join(ROOT, "paper", "2-subgraph-ijdsa", "results")
B = 20000

# mode -> (baseline arm, protocol label, what the run varies)
SPEC = {
    "xfit":          ("refit-full",        "rung 1: seen db, seen gold-set", "submitted features"),
    "tmpl":          ("refit-full",        "rung 2: seen db, NEW gold-set",  "grouped by (db, gold set)"),
    "lodo":          ("independent-refit", "rung 3: NEW database",           "submitted features"),
    "ddl":           ("refit-full",        "rung 1: seen db, seen gold-set", "DDL only, no value match"),
    "ddl_lodo":      ("independent-refit", "rung 3: NEW database",           "DDL only, no value match"),
    "unary":         ("refit-full",        "rung 1: seen db, seen gold-set", "baseline given graph node features"),
    "unary_lodo":    ("independent-refit", "rung 3: NEW database",           "baseline given graph node features"),
    "xenc":          ("refit-full",        "rung 1: seen db, seen gold-set", "cross-encoder as 7th unary feature"),
    "xenc_lodo":     ("independent-refit", "rung 3: NEW database",           "cross-encoder as 7th unary feature"),
    "centered":      ("refit-full",        "rung 1: seen db, seen gold-set", "centered autologistic pair term"),
    "centered_lodo": ("independent-refit", "rung 3: NEW database",           "centered autologistic pair term"),
    "xfit_sg1":      ("refit-full",        "rung 1: seen db, seen gold-set", "single-table questions included"),
    "lodo_sg1":      ("independent-refit", "rung 3: NEW database",           "single-table questions included"),
    "xfit_bge":      ("refit-full",        "rung 1: seen db, seen gold-set", "open-weight encoder (bge-small)"),
    "lodo_bge":      ("independent-refit", "rung 3: NEW database",           "open-weight encoder (bge-small)"),
}
# Diffusion dumps carry only marginal metrics and no baseline arm; they are compared against the
# MRF plug-in rather than against an independent arm, so they are handled separately below.
DIFFUSION = {"pagerank": "plugin", "pagerank_bge": "plugin"}
METRICS = (("recall@|gold|", "qrec", False), ("joint log-pred", "qlp", False),
           ("marginal Brier", "qbrier", True), ("marginal logloss", "qll", True),
           ("precision(m>.5)", "qprec", False), ("90% set size", "qsz", True),
           ("coverage", "qcov", False))
COUPLED = ("plugin", "plugin-mean", "predictive")


def boot(db, d, seed=0):
    rng = np.random.RandomState(seed)
    uq = np.unique(db); idx = {x: np.where(db == x)[0] for x in uq}
    o = np.empty(B)
    for b in range(B):
        pick = rng.choice(uq, len(uq), replace=True)
        o[b] = np.concatenate([d[idx[x]] for x in pick]).mean()
    good = o[~np.isnan(o)]
    if len(good) < 0.9 * B:
        return None, None, len(good) / B
    return float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5)), len(good) / B


def main():
    rows = []
    for fn in sorted(os.listdir(RUNS)):
        if not fn.endswith(".npz"):
            continue
        stem = fn[:-4]
        mode = ds = None
        for m in sorted(SPEC, key=len, reverse=True):
            for d in ("bird11", "bird", "spider"):
                if stem == f"{m}_{d}":
                    mode, ds = m, d
        if mode is None:
            continue                      # sweep/recal dumps have a different shape
        z = np.load(os.path.join(RUNS, fn))
        base, protocol, variant = SPEC[mode]
        if f"{base}|qrec" not in z.files:
            print(f"  [skip] {fn}: no {base} arm")
            continue
        db = z[f"{base}|db"]
        ndb = int(len(np.unique(db)))
        for arm in COUPLED:
            if f"{arm}|qrec" not in z.files:
                continue
            for lab, k, lower_better in METRICS:
                if f"{arm}|{k}" not in z.files or f"{base}|{k}" not in z.files:
                    continue
                a, b = z[f"{arm}|{k}"], z[f"{base}|{k}"]
                d = (b - a) if lower_better else (a - b)
                lo, hi, fv = boot(db, d)
                rows.append(dict(
                    mode=mode, dataset=ds, protocol=protocol, variant=variant,
                    baseline=base, arm=arm, metric=lab, key=k,
                    n_queries=int(len(db)), n_databases=ndb,
                    base_mean=float(b.mean()), arm_mean=float(a.mean()), diff=float(d.mean()),
                    ci_lo=lo, ci_hi=hi, frac_valid=fv,
                    verdict=("unresolvable" if lo is None else
                             "RESOLVED" if (lo > 0 and hi > 0) or (lo < 0 and hi < 0) else "--"),
                ))
        print(f"  {fn:<28} {ndb:>3} DBs, {len(db):>4} queries")

    # diffusion arms, against the MRF plug-in on the metrics they both define
    for fn in sorted(os.listdir(RUNS)):
        stem = fn[:-4]
        for m, against in DIFFUSION.items():
            for d in ("bird11", "bird", "spider"):
                if stem != f"{m}_{d}":
                    continue
                ref = os.path.join(RUNS, f"xfit_{d}.npz")
                if not os.path.exists(ref):
                    continue
                zp = np.load(os.path.join(RUNS, fn)); zm = np.load(ref)
                arm = "pagerank-platt"
                db = zp[f"{arm}|db"]
                if not np.array_equal(db, zm[f"{against}|db"]):
                    print(f"  [skip] {fn}: not aligned with xfit_{d}.npz")
                    continue
                for lab, k, lower_better in METRICS:
                    if f"{arm}|{k}" not in zp.files:
                        continue
                    a, b = zp[f"{arm}|{k}"], zm[f"{against}|{k}"]
                    dd = (b - a) if lower_better else (a - b)
                    lo, hi, fv = boot(db, dd)
                    rows.append(dict(
                        mode=m, dataset=d, protocol="rung 1: seen db, seen gold-set",
                        variant="calibrated PageRank diffusion",
                        baseline=f"MRF {against}", arm=arm, metric=lab, key=k,
                        n_queries=int(len(db)), n_databases=int(len(np.unique(db))),
                        base_mean=float(b.mean()), arm_mean=float(a.mean()), diff=float(dd.mean()),
                        ci_lo=lo, ci_hi=hi, frac_valid=fv,
                        verdict=("unresolvable" if lo is None else
                                 "RESOLVED" if (lo > 0 and hi > 0) or (lo < 0 and hi < 0) else "--"),
                    ))
                print(f"  {fn:<28} vs MRF {against}")

    os.makedirs(OUT, exist_ok=True)
    json.dump({"note": "database-clustered bootstrap, 20000 draws; RESOLVED excludes zero",
               "bootstrap_draws": B, "rows": rows},
              open(os.path.join(OUT, "results.json"), "w"), indent=1)

    with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
        f.write("# IJDSA revision: consolidated results\n\n")
        f.write("Generated by `scripts/ijdsa_rev_table.py` from the dumps in "
                "`reviews/runs/`. Do not edit by hand.\n\n")
        f.write("Every interval is a database-clustered bootstrap, 20,000 draws, databases "
                "resampled with replacement.\nRESOLVED means the 95% interval excludes zero. "
                "Positive always means the coupled arm is better.\n\n")
        order = sorted({(r["protocol"], r["variant"], r["dataset"]) for r in rows})
        for protocol, variant, ds in order:
            sel = [r for r in rows if (r["protocol"], r["variant"], r["dataset"]) == (protocol, variant, ds)]
            r0 = sel[0]
            f.write(f"## {protocol} / {ds} / {variant}\n\n")
            f.write(f"`{r0['mode']}_{ds}.npz`, {r0['n_queries']} queries over "
                    f"{r0['n_databases']} databases, against `{r0['baseline']}`\n\n")
            f.write("| arm | metric | baseline | arm | diff | clustered 95% | |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for r in sel:
                ci = "n/a" if r["ci_lo"] is None else f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
                v = "**R**" if r["verdict"] == "RESOLVED" else ""
                f.write(f"| {r['arm']} | {r['metric']} | {r['base_mean']:.4f} | "
                        f"{r['arm_mean']:.4f} | {r['diff']:+.4f} | {ci} | {v} |\n")
            f.write("\n")
    nres = sum(1 for r in rows if r["verdict"] == "RESOLVED")
    print(f"\n  {len(rows)} cells, {nres} resolved")
    print(f"  wrote {os.path.join(OUT, 'results.json')}")
    print(f"  wrote {os.path.join(OUT, 'RESULTS.md')}")


if __name__ == "__main__":
    main()
