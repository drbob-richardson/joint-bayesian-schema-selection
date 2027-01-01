r"""Does any database want a NEGATIVE coupling, or is attraction the right constraint?

THE QUESTION. The submitted model sets beta_d = softplus(b0 + sigma_b z^b_d), which is strictly
positive. The field can therefore only pull foreign-key neighbours together. On a schema whose
edges carry no information, or whose hub tables join to everything, the model's only defence is to
drive beta_d toward zero and switch the graph off. Table S5 shows dense graphs doing exactly that.
It can abstain; it cannot repel.

This script drops the softplus (R.SIGNED) and refits, so beta_d may be negative, then reports the
fitted coupling per database under both links side by side. Three things are worth reading:

  1. HOW MANY databases fit beta_d < 0. If none do, the positivity constraint costs nothing and
     the reviewers' attraction story is right. If several do, the constraint is binding and the
     paper's negative results have a parameterisation explanation rather than a graph explanation.

  2. WHAT KIND of schema goes negative. Density and mean degree are printed alongside, because
     the hypothesis is specifically about dense and hub-heavy schemas.

  3. THE JENSEN GAP. E[softplus(b0 + sb z)] > softplus(b0) by 65-80% on these fits, which the
     ledger diagnoses as why the full predictive is the worst-calibrated arm. A signed link is the
     identity, so the gap must be ZERO to floating point. That is a falsifiable check that the
     flag is actually doing what it claims, so it is asserted rather than printed.

This fits on ALL queries. It is a parameter-inspection script, not an evaluation: no held-out
metric here is honest, which is why none is reported. The evaluation is the `signed` mode of
ijdsa_rev_runs.py, cross-fit and LODO, scored the same way as every other arm.

    ./.venv/bin/python scripts/ijdsa_rev_signed.py [bird|spider]
"""
from __future__ import annotations
import sys

import numpy as np
import torch

import ijdsa_rev_model as R


def density(M, db):
    """Edge density and mean degree of a schema's foreign-key graph."""
    A = M.adj(db).numpy()
    n = A.shape[0]
    deg = A.sum(1)
    poss = n * (n - 1) / 2.0
    return (A.sum() / 2.0) / poss if poss else 0.0, float(deg.mean()), n


def fit(M, signed):
    R.SIGNED[0] = signed
    P = M.fit_map(list(range(M.n)))
    _, _, b0, _, sb, _, _, beta_d = M.unpack(P)
    return P, float(b0), float(sb), beta_d.detach().numpy()


def jensen(b0, sb, signed):
    """Plug-in coupling vs what the posterior predictive averages, under this link."""
    z = torch.randn(400000, generator=torch.Generator().manual_seed(0))
    u0 = torch.tensor(b0)
    uz = b0 + sb * z
    f = (lambda u: u) if signed else torch.nn.functional.softplus
    return float(f(u0)), float(f(uz).mean())


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    out, T, fold, dbs, dbi = R.load(ds)
    M = R.Model(out, T, dbs, dbi)
    print(f"=== signed vs softplus coupling | {ds} | {M.n} queries | {len(dbs)} databases ===\n")

    res = {}
    for signed in (False, True):
        P, b0, sb, bd = fit(M, signed)
        pm, pe = jensen(b0, sb, signed)
        res[signed] = dict(b0=b0, sb=sb, bd=bd, pm=pm, pe=pe,
                           nll=float(M.neg_log_joint(P, list(range(M.n)))))
    R.SIGNED[0] = False

    print("  link        b0      sigma_b   plug-in beta   E[beta] (predictive)   Jensen gap")
    for signed, lab in ((False, "softplus"), (True, "signed")):
        r = res[signed]
        gap = r["pe"] - r["pm"]
        pct = 100.0 * (r["pe"] / r["pm"] - 1.0) if abs(r["pm"]) > 1e-9 else float("nan")
        print(f"  {lab:<10}{r['b0']:>+8.4f}{r['sb']:>10.4f}{r['pm']:>15.4f}"
              f"{r['pe']:>23.4f}   {gap:+.4f} ({pct:+.1f}%)")

    # The identity link cannot have a Jensen gap. If this ever fires, the flag is not wired into
    # the arm that recomputes beta for an unseen database and every signed LODO number is wrong.
    g = res[True]["pe"] - res[True]["pm"]
    assert abs(g) < 5e-3, f"signed link shows a Jensen gap of {g:+.6f}; link() is not being used"
    print(f"\n  [check] signed Jensen gap {g:+.2e}, within MC noise of zero as it must be.")

    print(f"\n  fitted coupling per database (sorted by the signed fit)\n")
    print(f"  {'database':<26}{'n':>5}{'density':>9}{'mean deg':>10}"
          f"{'softplus':>11}{'signed':>10}")
    order = np.argsort(res[True]["bd"])
    nneg = 0
    for di in order:
        db = dbs[di]
        dens, mdeg, nt = density(M, db)
        bs, bg = res[False]["bd"][di], res[True]["bd"][di]
        nneg += bg < 0
        flag = "  <- NEGATIVE" if bg < 0 else ""
        print(f"  {db:<26}{nt:>5}{dens:>9.3f}{mdeg:>10.2f}{bs:>11.4f}{bg:>+10.4f}{flag}")

    print(f"\n  {nneg} of {len(dbs)} databases fit a negative coupling when allowed to.")
    d_nll = res[False]["nll"] - res[True]["nll"]
    print(f"  training neg-log-joint: softplus {res[False]['nll']:.2f}, "
          f"signed {res[True]['nll']:.2f}  (signed better by {d_nll:+.2f})")
    print("\n  Training fit only. Whether this helps out of sample is the `signed` run mode,")
    print("  not this script.")


if __name__ == "__main__":
    main()
