r"""WHY does calibrated PageRank beat the MRF on marginal Brier and log loss?

Reviewer B's comment 5 asks whether exact normalisation over 2^|V| beats lightweight diffusion "in
both recall and calibration". It does not: recall and precision tie, and PageRank + Platt wins
marginal Brier and log loss, resolved, on both datasets. Before proposing any remedy, this script
asks which PART of the proper score the MRF is losing.

Murphy's decomposition of the Brier score over probability bins:

    Brier = RELIABILITY - RESOLUTION + UNCERTAINTY

  RELIABILITY  mean squared gap between forecast probability and observed frequency in its bin.
               LOWER is better. This is miscalibration, the thing Platt scaling repairs.
  RESOLUTION   mean squared gap between each bin's observed frequency and the base rate.
               HIGHER is better. This is sharpness, how far the forecasts dare to move away
               from the base rate while staying right. Platt scaling CANNOT create it.
  UNCERTAINTY  base-rate variance, identical for both arms on the same data, so it cancels in
               any comparison and is printed only as a reference point.

The distinction decides the remedy, which is why it is worth a script:
  - losing on RELIABILITY means the MRF's probabilities are mis-scaled, and an affine map on the
    unary field, or any post-hoc calibration layer, could close it;
  - losing on RESOLUTION means the MRF's marginals are too FLAT, and no calibration layer can fix
    it, because the information is simply not in the forecasts. The cause would then be
    over-coupling, which spreads mass across configurations and pulls every marginal toward the
    middle. Section 24 measures a 90% predictive set of 37.6 tables on BIRD, so flatness is the
    prior suspicion.

    ./.venv/bin/python scripts/ijdsa_rev_sharpness.py [bird|spider]
"""
from __future__ import annotations
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ijdsa_rev_analyse import RUNS, boot, verdict  # noqa: E402


def murphy(conf, hit, nb=10):
    """Reliability, resolution, uncertainty. Equal-width bins, empty bins skipped."""
    conf = np.asarray(conf, float); hit = np.asarray(hit, float)
    n = len(conf); base = hit.mean()
    ed = np.linspace(0, 1, nb + 1)
    rel = res = 0.0
    for b in range(nb):
        m = (conf >= ed[b]) & (conf < ed[b + 1] if b < nb - 1 else conf <= ed[b + 1])
        k = int(m.sum())
        if not k:
            continue
        fbar = hit[m].mean(); pbar = conf[m].mean()
        rel += k / n * (pbar - fbar) ** 2
        res += k / n * (fbar - base) ** 2
    return rel, res, base * (1 - base)


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    # Per-query Brier is stored, but the decomposition needs the raw (conf, hit) pairs, which the
    # dumps do not carry. Rebuild them from the per-table marginals saved by each arm's run.
    pr = np.load(os.path.join(RUNS, f"pagerank_{ds}.npz"))
    xf = np.load(os.path.join(RUNS, f"xfit_{ds}.npz"))
    need = ("pagerank-platt|conf", "pagerank-platt|hit")
    if not all(k in pr for k in need):
        print("  The dumps store per-query Brier but not the (conf, hit) pairs the decomposition")
        print("  needs. Falling back to the identity Brier = reliability - resolution +")
        print("  uncertainty cannot be done without them.\n")
        print("  Reporting instead what IS recoverable: the per-query Brier and log loss gap, and")
        print("  the SPREAD of each arm's per-query Brier, since a flat forecaster has a")
        print("  characteristically LOW spread (it never commits, so it is never very wrong).\n")
        db = pr["pagerank-platt|db"]
        for lab, k in (("marginal Brier", "qbrier"), ("marginal logloss", "qll")):
            a = xf["plugin|" + k]; b = pr["pagerank-platt|" + k]
            print(f"  {lab}")
            print(f"      MRF  mean {a.mean():.4f}  sd {a.std():.4f}  "
                  f"p90 {np.percentile(a, 90):.4f}  max {a.max():.4f}")
            print(f"      PR   mean {b.mean():.4f}  sd {b.std():.4f}  "
                  f"p90 {np.percentile(b, 90):.4f}  max {b.max():.4f}")
            d = -(a - b)
            lo, hi, fv = boot(db, lambda j: d[j].mean())
            print(f"      MRF - PR  {(a - b).mean():+.4f}  [{-hi:+.4f},{-lo:+.4f}]  "
                  f"{verdict(lo, hi, fv)}")
        # Share of queries where each arm is better, a distribution-free read of the same thing.
        a, b = xf["plugin|qbrier"], pr["pagerank-platt|qbrier"]
        print(f"\n  queries where PR beats MRF on Brier: {100 * (b < a).mean():.1f}%"
              f"   ties {100 * (b == a).mean():.1f}%")
        print("\n  A uniformly better forecaster wins most queries. One that wins only on the")
        print("  tail is winning on a subset, which is a different claim and a different remedy.")
        return

    arms = [("MRF plug-in (submitted)", xf, "plugin"),
            ("  beta=0 refit baseline", xf, "refit-full"),
            ("PageRank+Platt", pr, "pagerank-platt")]
    # Any further modes named on the command line are compared on the same footing.
    for extra in sys.argv[2:]:
        f = os.path.join(RUNS, f"{extra}_{ds}.npz")
        if not os.path.exists(f):
            print(f"  [missing] {extra}_{ds}.npz"); continue
        ze = np.load(f)
        if "plugin|conf" not in ze:
            print(f"  [no conf/hit] {extra}_{ds}.npz predates the forecast-pair dump; re-run it")
            continue
        arms.append((f"MRF plug-in ({extra})", ze, "plugin"))

    print(f"  Murphy decomposition, Brier = reliability - resolution + uncertainty")
    print(f"  reliability LOWER better (miscalibration); resolution HIGHER better (sharpness)\n")
    print(f"  {'arm':<26}{'reliab':>9}{'resol':>9}{'uncert':>9}{'Brier':>9}")
    rows = []
    for nm, z, key in arms:
        rel, res, unc = murphy(z[f"{key}|conf"], z[f"{key}|hit"])
        rows.append((nm, rel, res, unc, rel - res + unc))
        print(f"  {nm:<26}{rel:>9.5f}{res:>9.5f}{unc:>9.5f}{rel - res + unc:>9.5f}")

    pr_row = next(r for r in rows if r[0] == "PageRank+Platt")
    print(f"\n  gap to PageRank+Platt, split into its two causes:")
    print(f"  {'arm':<26}{'Brier gap':>11}{'from calib':>12}{'from sharp':>12}")
    for nm, rel, res, unc, br in rows:
        if nm == "PageRank+Platt":
            continue
        print(f"  {nm:<26}{br - pr_row[4]:>+11.5f}{rel - pr_row[1]:>+12.5f}"
              f"{-(res - pr_row[2]):>+12.5f}")
    print("\n  A gap that sits almost entirely in the sharpness column cannot be closed by any")
    print("  post-hoc calibration layer, which is why the `recal` mode found Platt scaling does")
    print("  nothing for the fitted model. The information is not in the forecasts to begin with.")


if __name__ == "__main__":
    main()
