r"""Verification pass before committing to the connectivity-potential (P6) direction.

Four claims are load-bearing and each is checked here against the data rather than asserted.

V1 SEPARATION. The claim is that C(x), the excess component count, admits no decomposition into
   potentials over cliques of G, so no pairwise factorisation, belief propagation scheme or
   diffusion operator can represent it. Any f: 2^V -> R has a unique Moebius (Walsh) expansion
       f(S) = sum_{A subset V} c_A prod_{t in A} x_t,     c_A = sum_{B subset A} (-1)^{|A|-|B|} f(B)
   and f is a sum of clique potentials IFF c_A = 0 for every A that is not a clique of G. So the
   claim is decided by finding one non-clique A with c_A != 0. By hand on the path 1-2-3:
   c_{13} = C({1,3}) - C({1}) - C({3}) + C(empty) = 1 - 0 - 0 + 0 = 1, and {1,3} is not a clique.
   This checks it on the real schemas and reports the maximum ORDER of a non-zero non-clique term,
   which is what bounds any approximating factorisation.

V2 IDENTIFIABILITY, the one that could kill the direction. For |S| = 2 the two statistics are
   perfectly confounded: an adjacent pair has (T, C) = (1, 0) and a non-adjacent pair has (0, 1),
   so the energy differs by beta + gamma and only the SUM is identified from such configurations.
   Most gold sets here have two tables, so if the posterior concentrates on small sets then beta
   and gamma trade off along a ridge and "beta collapses when gamma is added" would be a
   reparameterisation artifact rather than a finding. Identification has to come from |S| >= 3,
   where a path and a triangle share C = 0 but differ in T. Measured: the correlation of T and C
   over masks overall and by size, and the Laplace posterior sd and correlation of (b0, gamma).

V3 THE EXPONENTIAL-FAMILY IDENTITY. dE[S]/dbeta = Cov(S, T) is claimed to survive P6 because beta
   is still a natural parameter. Checked numerically against a central difference. The companion
   dE[S]/dgamma = -Cov(S, C) is checked the same way.

V4 FKG. The sign of Cov(S, T) is claimed to be no longer guaranteed, since a component-count
   potential is not monotone. Reported: whether it stays positive in practice at the fitted values.

    ./.venv/bin/python scripts/ijdsa_rev_p6_verify.py [bird|spider]
"""
from __future__ import annotations
import sys

import numpy as np
import torch

import ijdsa_rev_model as R


def moebius_nonclique(nbr, n, f):
    """Max order and count of non-zero Moebius coefficients on NON-CLIQUE subsets.

    Computed by the standard subset-sum (zeta/Moebius) transform in place, O(2^n * n), rather than
    the defining double sum, which would be O(3^n)."""
    c = f.astype(float).copy()
    for b in range(n):                      # Moebius transform over the subset lattice
        step = 1 << b
        for m in range(1 << n):
            if m & step:
                c[m] -= c[m ^ step]
    worst, cnt, tot = 0, 0, 0
    for m in range(1 << n):
        if abs(c[m]) < 1e-9:
            continue
        tot += 1
        bits = [t for t in range(n) if (m >> t) & 1]
        if len(bits) < 2:
            continue
        clique = all((nbr[i] >> j) & 1 for ii, i in enumerate(bits) for j in bits[ii + 1:])
        if not clique:
            cnt += 1
            worst = max(worst, len(bits))
    return worst, cnt, tot


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    out, T, fold, dbs, dbi = R.load(ds)
    M = R.Model(out, T, dbs, dbi)

    # ---------------------------------------------------------------- V1
    print(f"=== V1  separation: is C(x) a sum of clique potentials on G? | {ds} ===\n")
    print(f"  {'database':<26}{'n':>4}{'max order':>11}{'non-clique':>12}{'nonzero':>9}")
    any_bad = False
    for db in dbs:
        o = next(x for x in M.out if x["db"] == db)
        n = len(o["tbls"])
        if n > 16:
            print(f"  {db:<26}{n:>4}   skipped, 2^n too large"); continue
        nbr = [0] * n
        seen = set()
        for (i, j) in o["edges"]:
            if i == j or (min(i, j), max(i, j)) in seen:
                continue
            seen.add((min(i, j), max(i, j)))
            nbr[i] |= (1 << j); nbr[j] |= (1 << i)
        cex = M.stats(db)["cex"].numpy()
        worst, cnt, tot = moebius_nonclique(nbr, n, cex)
        any_bad |= cnt > 0
        print(f"  {db:<26}{n:>4}{worst:>11}{cnt:>12}{tot:>9}")
    print(f"\n  non-clique interactions present somewhere: {any_bad}")
    print("  A non-zero coefficient on a non-clique subset means NO pairwise (or any bounded-clique)")
    print("  factorisation on G reproduces C, so no message-passing or diffusion scheme can.\n")

    # ---------------------------------------------------------------- V2
    print(f"=== V2  identifiability of beta vs gamma ===\n")
    print(f"  {'database':<26}{'corr(T,C) all':>15}{'|S|=2':>9}{'|S|>=3':>9}")
    for db in dbs:
        t = T[db]; st = M.stats(db)
        ec = t["ec"].numpy(); cex = st["cex"].numpy(); ns = t["Nsel"].numpy()

        def cc(mask):
            a, b = ec[mask], cex[mask]
            if a.std() < 1e-12 or b.std() < 1e-12:
                return np.nan
            return float(np.corrcoef(a, b)[0, 1])
        print(f"  {db:<26}{cc(ns >= 0):>15.3f}{cc(ns == 2):>9.3f}{cc(ns >= 3):>9.3f}")
    print("\n  corr = -1.000 at |S|=2 is EXPECTED and is the confounding: adjacent (1,0) vs")
    print("  non-adjacent (0,1). Identification must come from |S|>=3, so a correlation there")
    print("  that is well away from -1 is what makes beta and gamma separately estimable.\n")

    R.CONN[0] = True
    P = M.fit_map(list(range(M.n)))
    ex = M.extras(P)
    gi = len(P) - 1
    bi = M.nfeat + 1
    S = M.laplace_samples(P, list(range(M.n)), k=2)  # forces the Hessian/covariance
    H = torch.autograd.functional.hessian(lambda p: M.neg_log_joint(p, list(range(M.n))), P.detach())
    cov = torch.linalg.inv(H)
    sd_b, sd_g = float(cov[bi, bi]) ** 0.5, float(cov[gi, gi]) ** 0.5
    rho = float(cov[bi, gi]) / (sd_b * sd_g)
    print(f"  fitted  b0 {float(P[bi]):+.4f} (sd {sd_b:.4f})   gamma {float(ex['gamma']):+.4f} "
          f"(sd {sd_g:.4f})")
    print(f"  Laplace posterior correlation of (b0, gamma): {rho:+.4f}")
    print(f"  |gamma| / sd(gamma) = {abs(float(ex['gamma'])) / sd_g:.1f}")
    print("  A correlation near -1 with inflated sds would mean a ridge, i.e. only the SUM is")
    print("  learned and 'beta collapses' is an artifact. A moderate correlation with gamma many")
    print("  sds from zero means both are separately estimated.\n")
    _ = S

    # ---------------------------------------------------------------- V3 and V4
    print(f"=== V3  does dE[S]/dbeta = Cov(S, T) survive? (and the gamma companion) ===\n")

    def moments(P_, db, qi):
        """E[S], Cov(S,T), Cov(S,C) under the fitted model for one query."""
        o = M.out[qi]; t = T[db]
        theta, _, _, _, _, _, alpha_d, beta_d = M.unpack(P_)
        di = M.dbi[db]
        a = o["phi_t"] @ theta
        score = (alpha_d[di] * t["Nsel"] + t["bits"] @ a
                 + M.pair_energy(db, beta_d[di], M.extras(P_)))
        p = torch.softmax(score, 0)
        Sv = t["Nsel"]; Tv = t["ec"]; Cv = M.stats(db)["cex"]
        ES = (p * Sv).sum()
        return (ES, (p * Sv * Tv).sum() - ES * (p * Tv).sum(),
                (p * Sv * Cv).sum() - ES * (p * Cv).sum())

    qi = 0
    db = M.out[qi]["db"]
    with torch.no_grad():
        ES0, covST, covSC = moments(P.detach(), db, qi)
        h = 1e-5
        out_ = []
        for idx, lab, expect in ((bi, "beta  (via b0)", covST), (gi, "gamma", -covSC)):
            Pp = P.detach().clone(); Pm = P.detach().clone()
            Pp[idx] += h; Pm[idx] -= h
            d = (moments(Pp, db, qi)[0] - moments(Pm, db, qi)[0]) / (2 * h)
            # d/db0 = d/dbeta * dbeta/db0, and beta = softplus(b0 + sb z) so chain through it
            out_.append((lab, float(d), float(expect)))
    _, _, b0v, _, sbv, zv, _, bdv = M.unpack(P.detach())
    dbeta_db0 = float(torch.sigmoid(b0v + sbv * zv[M.dbi[db], 1]))
    print(f"  query 0, database {db}")
    lab, d, e = out_[0]
    print(f"  numeric dE[S]/db0 {d:+.6f}   Cov(S,T) * dbeta/db0 {e * dbeta_db0:+.6f}"
          f"   ratio {d / (e * dbeta_db0):.4f}")
    lab, d, e = out_[1]
    print(f"  numeric dE[S]/dgamma {d:+.6f}   -Cov(S,C) {e:+.6f}   ratio {d / e:.4f}")
    print(f"\n=== V4  does Cov(S, T) stay positive under P6? (FKG no longer guarantees it) ===\n")
    pos = neg = 0
    with torch.no_grad():
        for q in range(0, M.n, 7):
            _, cst, _ = moments(P.detach(), M.out[q]["db"], q)
            pos += float(cst) > 0; neg += float(cst) <= 0
    print(f"  Cov(S,T) > 0 on {pos} of {pos + neg} sampled queries, <= 0 on {neg}")
    print("  FKG is lost, so positivity is now an empirical fact rather than a theorem. If it")
    print("  holds everywhere in practice, Proposition 3's SIGN can be stated as observed, not")
    print("  proved, which is a weaker but honest claim.")
    R.CONN[0] = False


if __name__ == "__main__":
    main()
