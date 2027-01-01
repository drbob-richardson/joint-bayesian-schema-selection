r"""Expanded Laplace-vs-HMC validation with convergence diagnostics, for reviewer B comment 3.

B: Supplement S2 "validates the Laplace approximation against HMC on only a single held-out
fold per dataset, omits standard convergence diagnostics (R-hat, bulk/tail ESS, divergent
transitions), and notes that individual database random effects display a funnel-shaped
non-Gaussian posterior despite the non-centered parameterization. Expanding the HMC comparison
to LODO folds with full diagnostics would clarify whether Gaussian Laplace approximation around
the joint MAP contributes directly to the ECE = 0.178 LODO miscalibration."

Three things the submitted check lacked:
  1. FOUR chains per fold, from dispersed starts, so R-hat is defined at all.
  2. arviz R-hat, bulk ESS and tail ESS per parameter, plus divergent-transition counts.
  3. Several LODO folds, not one cross-fit fold.

Sampling is preconditioned HMC in whitened coordinates w, Theta = MAP + L w with L the Cholesky
factor of the Laplace covariance. If Laplace were exact the whitened posterior would be exactly
N(0, I), so any departure of the HMC whitened marginals from mean 0 / sd 1 IS the approximation
error, read directly. A divergence is counted when the leapfrog energy error exceeds 1000, the
Stan convention.

    python scripts/ijdsa_rev_hmc.py [bird|spider] [n_folds]

Writes results/hmc_diagnostics_<ds>.json. Slow: a few minutes per fold.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model

OUT = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "results")
# Tuned down from (4, 300, 150, 0.12, 20), which cost about an hour per fold. The gradient is a
# full pass over the training queries, so cost is CHAINS * (NSAMP + BURN) * NLEAP gradients.
# 4 chains are kept because R-hat needs them; arviz splits each chain again, so this is 8
# effective sequences. Step size is raised to hold the acceptance rate near the 0.65-0.80 band
# with fewer leapfrog steps; the acceptance printed per fold is the check on that.
CHAINS, NSAMP, BURN, NLEAP = 4, 200, 150, 10
TARGET_ACCEPT = 0.75
# A fixed step size does not work here. The first run used STEP=0.18 for every chain and got
# per-chain acceptance between 0.20 and 0.76 WITHIN a single fold, R-hat up to 1.57 and bulk ESS
# of 6, i.e. chains that had not converged. Non-converged chains cannot measure Laplace error,
# because a spread in the whitened marginals is then indistinguishable from chains stuck in
# different places. Step size is now adapted during burn-in by dual averaging (Hoffman and
# Gelman's scheme, as Stan uses), and the leapfrog count is jittered to avoid resonance.
DIVERGENCE_THRESHOLD = 1000.0


def hmc_chain(M, MAP, L, train_idx, seed, pdim):
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)

    def U(w):
        return M.neg_log_joint(MAP + L @ w, train_idx)

    def gradU(w):
        w = w.clone().requires_grad_(True)
        return torch.autograd.grad(U(w), w)[0].detach()

    # dispersed start, so R-hat is measuring mixing rather than a shared initialisation
    w = 0.5 * torch.randn(pdim, generator=gen)
    # dual averaging state (Hoffman & Gelman 2014, eq. 6), adapting log step size during burn-in
    log_eps, log_eps_bar, Hbar = np.log(0.18), 0.0, 0.0
    mu_da, gamma, t0, kappa = np.log(10 * 0.18), 0.05, 10.0, 0.75

    samples, acc, div, acc_post = [], 0, 0, 0
    for it in range(NSAMP + BURN):
        eps = float(np.exp(log_eps if it < BURN else log_eps_bar))
        nl = int(rng.randint(max(1, NLEAP - 3), NLEAP + 4))     # jitter, against resonance
        p0 = torch.randn(pdim, generator=gen); w0 = w.clone()
        p = p0 - 0.5 * eps * gradU(w0); wc = w0.clone()
        for i in range(nl):
            wc = wc + eps * p
            if i != nl - 1:
                p = p - eps * gradU(wc)
        p = p - 0.5 * eps * gradU(wc)
        H0 = U(w0).item() + 0.5 * (p0 ** 2).sum().item()
        H1 = U(wc).item() + 0.5 * (p ** 2).sum().item()
        bad = (not np.isfinite(H1)) or abs(H1 - H0) > DIVERGENCE_THRESHOLD
        a_prob = 0.0 if bad else min(1.0, float(np.exp(min(0.0, H0 - H1))))
        if bad:
            div += 1
        elif np.log(rng.rand() + 1e-12) < (H0 - H1):
            w = wc; acc += 1
            if it >= BURN:
                acc_post += 1
        if it < BURN:                                   # adapt only during burn-in
            m = it + 1
            Hbar = (1 - 1 / (m + t0)) * Hbar + (TARGET_ACCEPT - a_prob) / (m + t0)
            log_eps = mu_da - np.sqrt(m) / gamma * Hbar
            w_m = m ** (-kappa)
            log_eps_bar = w_m * log_eps + (1 - w_m) * log_eps_bar
        if it >= BURN:
            samples.append(w.clone())
    return (torch.stack(samples).numpy(), acc_post / NSAMP, div,
            float(np.exp(log_eps_bar)))


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    nfold = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    out, T, fold, dbs, dbi = R.load(ds)
    M = Model(out, T, dbs, dbi)
    pdim = M.nfeat + 4 + 2 * len(dbs)
    names = ([f"theta{i}" for i in range(M.nfeat)] + ["alpha0", "b0", "log_sa", "log_sb"]
             + [f"z_{d}_{c}" for d in dbs for c in ("a", "b")])
    import arviz as az

    print(f"=== Laplace vs HMC, {ds}, {CHAINS} chains x {NSAMP} draws (burn {BURN}), "
          f"{pdim} parameters ===")
    print(f"    LODO folds: the first {nfold} of {len(dbs)} databases held out in turn\n")

    report = {"dataset": ds, "chains": CHAINS, "draws": NSAMP, "burn": BURN,
              "divergence_threshold": DIVERGENCE_THRESHOLD, "folds": []}
    for held in dbs[:nfold]:
        tr = [i for i in range(M.n) if out[i]["db"] != held]
        print(f"  fold: holding out {held}", flush=True)
        MAP = M.fit_map(tr)
        L = torch.linalg.cholesky(
            (lambda c: (c + c.T) / 2 + 1e-8 * torch.eye(pdim))(
                torch.linalg.inv(_hess(M, MAP, tr, pdim))))
        chains, accs, divs, epss = [], [], 0, []
        for c in range(CHAINS):
            s, a, d, eps = hmc_chain(M, MAP, L, tr, seed=1000 * c + 7, pdim=pdim)
            chains.append(s); accs.append(a); divs += d; epss.append(eps)
            print(f"      chain {c}: accept {a:.2f}, divergences {d}, adapted step {eps:.4f}",
                  flush=True)
        arr = np.stack(chains)                                  # (chain, draw, param)
        # arviz 1.x takes the group dict positionally; `posterior=` is the 0.x signature.
        idata = az.from_dict({"posterior": {n: arr[:, :, i] for i, n in enumerate(names)}})
        rhat = az.rhat(idata); ess_b = az.ess(idata, method="bulk"); ess_t = az.ess(idata, method="tail")
        rh = np.array([float(rhat[n]) for n in names])
        eb = np.array([float(ess_b[n]) for n in names])
        et = np.array([float(ess_t[n]) for n in names])
        mean, sd = arr.reshape(-1, pdim).mean(0), arr.reshape(-1, pdim).std(0)
        worst = int(np.argmax(np.abs(sd - 1.0)))
        print(f"  held out {held:<24} accept {np.mean(accs):.2f}  divergences {divs}/"
              f"{CHAINS * (NSAMP + BURN)}  adapted step {np.mean(epss):.4f}")
        print(f"    R-hat   max {rh.max():.3f}   > 1.01: {(rh > 1.01).sum()}/{pdim}")
        print(f"    ESS     bulk min {eb.min():.0f}   tail min {et.min():.0f}")
        print(f"    whitened posterior: |mean| max {np.abs(mean).max():.3f}, "
              f"sd range [{sd.min():.2f}, {sd.max():.2f}]  (Laplace exact => 0 and 1)")
        print(f"    worst-calibrated coordinate: {names[worst]} sd {sd[worst]:.2f}\n")
        report["folds"].append(dict(
            held_out=held, accept=float(np.mean(accs)), divergences=int(divs),
            rhat_max=float(rh.max()), rhat_over_1p01=int((rh > 1.01).sum()),
            ess_bulk_min=float(eb.min()), ess_tail_min=float(et.min()),
            whitened_abs_mean_max=float(np.abs(mean).max()),
            whitened_sd_min=float(sd.min()), whitened_sd_max=float(sd.max()),
            worst_coord=names[worst], worst_coord_sd=float(sd[worst]),
            per_param={n: dict(rhat=float(rh[i]), ess_bulk=float(eb[i]), ess_tail=float(et[i]),
                               whitened_mean=float(mean[i]), whitened_sd=float(sd[i]))
                       for i, n in enumerate(names)}))

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"hmc_diagnostics_{ds}.json")
    json.dump(report, open(p, "w"), indent=1)
    print(f"  wrote {p}")


def _hess(M, P, train_idx, pdim):
    P = P.clone().requires_grad_(True)
    g = torch.autograd.grad(M.neg_log_joint(P, train_idx), P, create_graph=True)[0]
    H = torch.zeros(pdim, pdim)
    for i in range(pdim):
        H[i] = torch.autograd.grad(g[i], P, retain_graph=True)[0]
    return 0.5 * (H + H.T) + 1e-4 * torch.eye(pdim)


if __name__ == "__main__":
    main()
