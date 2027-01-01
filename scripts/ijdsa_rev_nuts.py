r"""Laplace-vs-NUTS validation, the proper version of reviewer B comment 3.

ijdsa_rev_hmc.py established the direction -- divergences persist at a correctly adapted step
size, concentrated in the database-level coupling random effects -- but could not give a
magnitude, because a hand-rolled fixed-mass HMC reached only R-hat 1.38-1.79 and bulk ESS 6-9.
A spread in the whitened marginals is then indistinguishable from chains sitting in different
places, so the size of the Laplace error stayed unmeasured.

This uses Pyro's NUTS with both step-size and MASS-MATRIX adaptation. Pyro is torch-based, so
`Model.neg_log_joint` is handed over unchanged as `potential_fn`: the sampled density is exactly
the one the paper fits, with no reimplementation and so no drift. That is why Pyro rather than
numpyro, which would have needed the exact-enumeration likelihood ported to jax.

Coordinates are whitened, Theta = MAP + L w with L the Laplace Cholesky factor, so if the Laplace
approximation were exact the target would be exactly N(0, I). The whitened posterior mean and sd
are then the approximation error, read directly, PROVIDED the chains have converged -- which is
what R-hat and ESS are here to certify.

    python scripts/ijdsa_rev_nuts.py [bird|spider] [n_folds] [n_samples]

Writes results/nuts_diagnostics_<ds>.json.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
from ijdsa_rev_model import Model

OUT = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "results")
CHAINS = 4
TARGET_ACCEPT = 0.85       # raised from Pyro's 0.8 default: this posterior funnels


def hessian(M, P, train_idx, pdim):
    P = P.clone().requires_grad_(True)
    g = torch.autograd.grad(M.neg_log_joint(P, train_idx), P, create_graph=True)[0]
    H = torch.zeros(pdim, pdim)
    for i in range(pdim):
        H[i] = torch.autograd.grad(g[i], P, retain_graph=True)[0]
    return 0.5 * (H + H.T) + 1e-4 * torch.eye(pdim)


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    nfold = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    nsamp = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    out, T, fold, dbs, dbi = R.load(ds)
    M = Model(out, T, dbs, dbi)
    pdim = M.nfeat + 4 + 2 * len(dbs)
    names = ([f"theta{i}" for i in range(M.nfeat)] + ["alpha0", "b0", "log_sa", "log_sb"]
             + [f"z_{d}_{c}" for d in dbs for c in ("a", "b")])

    from pyro.infer.mcmc import NUTS, MCMC
    import arviz as az

    print(f"=== Laplace vs NUTS | {ds} | {CHAINS} chains x {nsamp} draws | {pdim} parameters ===")
    print(f"    step size AND mass matrix adapted, target accept {TARGET_ACCEPT}")
    print(f"    LODO folds: the first {nfold} of {len(dbs)} databases held out in turn\n")

    report = {"dataset": ds, "sampler": "pyro NUTS", "chains": CHAINS, "draws": nsamp,
              "target_accept": TARGET_ACCEPT, "folds": []}
    for held in dbs[:nfold]:
        tr = [i for i in range(M.n) if out[i]["db"] != held]
        MAP = M.fit_map(tr)
        cov = torch.linalg.inv(hessian(M, MAP, tr, pdim))
        L = torch.linalg.cholesky((cov + cov.T) / 2 + 1e-8 * torch.eye(pdim))
        print(f"  fold: holding out {held}", flush=True)

        def potential(params):
            return M.neg_log_joint(MAP + L @ params["w"], tr)

        chains, divs, steps, accs = [], 0, [], []
        for c in range(CHAINS):
            torch.manual_seed(1000 * c + 7)
            init = {"w": 0.5 * torch.randn(pdim)}        # dispersed, so R-hat measures mixing
            kern = NUTS(potential_fn=potential, target_accept_prob=TARGET_ACCEPT,
                        adapt_step_size=True, adapt_mass_matrix=True, jit_compile=False)
            mcmc = MCMC(kern, num_samples=nsamp, warmup_steps=nsamp // 2,
                        initial_params=init, disable_progbar=True)
            mcmc.run()
            w = mcmc.get_samples()["w"].numpy()
            chains.append(w)
            diag = mcmc.diagnostics()
            # Pyro reports divergences as the LIST OF ITERATION INDICES that diverged, not a
            # count. Summing it adds up indices; an earlier version did that and reported 553
            # divergences out of 240 draws. len() is the count.
            dv = diag.get("divergences", {})
            d = len(dv.get("chain 0", [])) if isinstance(dv, dict) else 0
            ar = diag.get("acceptance rate", {})
            a = float(np.mean(ar.get("chain 0", [np.nan]))) if isinstance(ar, dict) else float("nan")
            st = kern.step_size.item() if hasattr(kern.step_size, "item") else float(kern.step_size)
            divs += d; steps.append(st); accs.append(a)
            print(f"      chain {c}: divergences {d}/{nsamp}, accept {a:.2f}, "
                  f"adapted step {st:.4f}", flush=True)

        arr = np.stack(chains)
        idata = az.from_dict({"posterior": {n: arr[:, :, i] for i, n in enumerate(names)}})
        rh = np.array([float(az.rhat(idata)[n]) for n in names])
        eb = np.array([float(az.ess(idata, method="bulk")[n]) for n in names])
        et = np.array([float(az.ess(idata, method="tail")[n]) for n in names])
        flat = arr.reshape(-1, pdim)
        mean, sd = flat.mean(0), flat.std(0)
        worst = int(np.argmax(np.abs(sd - 1.0)))
        converged = bool(rh.max() < 1.05 and eb.min() > 100)
        print(f"  held out {held:<24} divergences {divs}/{CHAINS * nsamp}  "
              f"accept {np.nanmean(accs):.2f}  step {np.mean(steps):.4f}")
        print(f"    R-hat   max {rh.max():.3f}   > 1.01: {(rh > 1.01).sum()}/{pdim}")
        print(f"    ESS     bulk min {eb.min():.0f}   tail min {et.min():.0f}")
        print(f"    CONVERGED (R-hat<1.05 and bulk ESS>100): {converged}")
        print(f"    whitened posterior: |mean| max {np.abs(mean).max():.3f}, "
              f"sd range [{sd.min():.2f}, {sd.max():.2f}]  (Laplace exact => 0 and 1)")
        print(f"    worst coordinate: {names[worst]} sd {sd[worst]:.2f}\n", flush=True)
        report["folds"].append(dict(
            held_out=held, divergences=int(divs), adapted_step=float(np.mean(steps)),
            accept=float(np.nanmean(accs)),
            rhat_max=float(rh.max()), rhat_over_1p01=int((rh > 1.01).sum()),
            ess_bulk_min=float(eb.min()), ess_tail_min=float(et.min()),
            converged=converged,
            whitened_abs_mean_max=float(np.abs(mean).max()),
            whitened_sd_min=float(sd.min()), whitened_sd_max=float(sd.max()),
            worst_coord=names[worst], worst_coord_sd=float(sd[worst]),
            per_param={n: dict(rhat=float(rh[i]), ess_bulk=float(eb[i]), ess_tail=float(et[i]),
                               whitened_mean=float(mean[i]), whitened_sd=float(sd[i]))
                       for i, n in enumerate(names)}))

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"nuts_diagnostics_{ds}.json")
    json.dump(report, open(p, "w"), indent=1)
    print(f"  wrote {p}")


if __name__ == "__main__":
    main()
