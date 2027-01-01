r"""Does the Laplace approximation change the numbers the paper reports? (reviewer B, comment 3)

ijdsa_rev_nuts.py measured the approximation error in PARAMETER space: with converged NUTS
(R-hat < 1.01, bulk ESS 415-789) the whitened marginals show the fixed effects essentially exact
(theta sd 0.97-1.04) and the database random effects understated by a factor of 2-5.

That is not yet an answer, because an error only matters where it reaches the predictions. This
script substitutes NUTS draws for the Laplace draw list in exactly the LODO predictive the paper
reports, holding the random-effect draws zd fixed, so the arms are paired draw for draw and the
only difference is where the parameter draws came from.

Three draw sets per fold:
    laplace-20    the paper's own setting (HB_K=20 in ijdsa_rev_runs.run_lodo)
    laplace-200   same approximation, 10x the draws -- isolates Monte Carlo noise
    nuts-200      thinned from the converged chains, mapped back as Theta = MAP + L w

laplace-20 vs laplace-200 is the MC noise floor. laplace-200 vs nuts-200 is the approximation
error itself. A difference that fails to clear the noise floor is not evidence of anything.

Both Laplace draw sets and the zd draws are NESTED by construction (same generator, same seeds,
sequential fill), so the 20-draw arm is the first 20 of the 200-draw arm rather than an
independent sample. That makes the noise-floor comparison a nested-MC check, which is the
conservative direction: it understates the noise.

    python scripts/ijdsa_rev_nuts_pred.py [bird|spider] [n_folds] [n_samples]

Writes results/nuts_predictive_<ds>.json and caches the draws to results/nuts_draws_<ds>.npz.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ijdsa_rev_model as R
import ijdsa_rev_runs as RUNS
from ijdsa_rev_model import Model

OUT = os.path.join(R.ROOT, "paper", "2-subgraph-ijdsa", "results")
CHAINS = 4
TARGET_ACCEPT = 0.85
KSMALL = 20          # the paper's LODO setting
KBIG = 200           # the reference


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
    nsamp = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    out, T, fold, dbs, dbi = R.load(ds)
    M = Model(out, T, dbs, dbi)
    pdim = M.nfeat + 4 + 2 * len(dbs)

    from pyro.infer.mcmc import NUTS, MCMC
    import arviz as az

    ARMS = ("laplace-20", "laplace-200", "nuts-200")
    MODES = ("plugin-mean", "predictive")
    acc = {(a, m): {k: [] for k in RUNS.QK} for a in ARMS for m in MODES}

    print(f"=== LODO predictive under Laplace vs NUTS draws | {ds} ===")
    print(f"    {CHAINS} chains x {nsamp} draws, thinned to {KBIG}; folds: first {nfold} of {len(dbs)}\n")

    report = {"dataset": ds, "chains": CHAINS, "draws": nsamp,
              "k_small": KSMALL, "k_big": KBIG, "folds": []}
    draws_cache = {}
    for held in dbs[:nfold]:
        t0 = time.time()
        tr = [i for i in range(M.n) if out[i]["db"] != held]
        te = [i for i in range(M.n) if out[i]["db"] == held]
        if not te:
            continue
        MAP = M.fit_map(tr, steps=250)
        cov = torch.linalg.inv(hessian(M, MAP, tr, pdim))
        L = torch.linalg.cholesky((cov + cov.T) / 2 + 1e-8 * torch.eye(pdim))

        # Laplace draws, nested: the first KSMALL are the paper's own.
        rng = torch.Generator().manual_seed(0)
        lap = [MAP + L @ torch.randn(pdim, generator=rng) for _ in range(KBIG)]

        def potential(params):
            return M.neg_log_joint(MAP + L @ params["w"], tr)

        chains, divs = [], 0
        for c in range(CHAINS):
            torch.manual_seed(1000 * c + 7)
            kern = NUTS(potential_fn=potential, target_accept_prob=TARGET_ACCEPT,
                        adapt_step_size=True, adapt_mass_matrix=True, jit_compile=False)
            mcmc = MCMC(kern, num_samples=nsamp, warmup_steps=nsamp // 2,
                        initial_params={"w": 0.5 * torch.randn(pdim)}, disable_progbar=True)
            mcmc.run()
            chains.append(mcmc.get_samples()["w"].numpy())
            dv = mcmc.diagnostics().get("divergences", {})
            divs += len(dv.get("chain 0", [])) if isinstance(dv, dict) else 0
        arr = np.stack(chains)
        idata = az.from_dict({"posterior": {f"w{i}": arr[:, :, i] for i in range(pdim)}})
        rh = max(float(az.rhat(idata)[f"w{i}"]) for i in range(pdim))
        eb = min(float(az.ess(idata, method="bulk")[f"w{i}"]) for i in range(pdim))
        conv = bool(rh < 1.05 and eb > 100)
        draws_cache[held] = arr
        print(f"  held out {held:<26} R-hat {rh:.3f}  bulk ESS {eb:.0f}  "
              f"div {divs}/{CHAINS * nsamp}  converged {conv}", flush=True)
        if not conv:
            print("    NOT CONVERGED -- the predictive comparison for this fold is not "
                  "interpretable and is reported but flagged.", flush=True)

        # Thin evenly across all chains, so the KBIG draws span the whole posterior.
        flat = arr.reshape(-1, pdim)
        idx = np.linspace(0, len(flat) - 1, KBIG).astype(int)
        nuts = [MAP + L @ torch.as_tensor(flat[i], dtype=MAP.dtype) for i in idx]

        sets = {"laplace-20": lap[:KSMALL], "laplace-200": lap, "nuts-200": nuts}
        R.BETA_OFF[0] = False
        for qi in te:
            zd = torch.randn(KBIG, 2, generator=torch.Generator().manual_seed(1000 + qi))
            for a, smp in sets.items():
                for mo in MODES:
                    pavg, m = M.predict_dist_pop(smp, qi, zd, beta_zero=False,
                                                 mean_effect=(mo == "plugin-mean"))
                    RUNS.qmetrics(M, qi, pavg, m, acc[(a, mo)], dbi[out[qi]["db"]])
        report["folds"].append(dict(held_out=held, n_test=len(te), rhat_max=rh,
                                    ess_bulk_min=eb, divergences=int(divs), converged=conv))
        print(f"    {len(te)} test queries, fold took {time.time() - t0:.0f}s", flush=True)

    print(f"\n  LODO predictive, {nfold} folds:")
    RUNS.header()
    for mo in MODES:
        for a in ARMS:
            RUNS.report(f"{mo} [{a}]", acc[(a, mo)])
        print()

    # Paired per-query deltas, which is what the comparison actually rests on.
    print("  paired per-query differences (mean +- sd over queries):")
    for mo in MODES:
        for lo, hi in (("laplace-20", "laplace-200"), ("laplace-200", "nuts-200")):
            line = [f"    {mo:<12} {hi} - {lo}:"]
            for k in ("qrec", "qbrier", "qll", "qlp", "qcov"):
                d = np.array(acc[(hi, mo)][k]) - np.array(acc[(lo, mo)][k])
                line.append(f"{k} {d.mean():+.4f}+-{d.std():.4f}")
            print("  ".join(line), flush=True)

    report["arms"] = {f"{mo}|{a}": {k: float(np.mean(acc[(a, mo)][k]))
                                    for k in ("qrec", "qprec", "qbrier", "qll", "qlp", "qsz", "qcov")}
                      for a in ARMS for mo in MODES}
    report["paired_deltas"] = {
        f"{mo}|{hi}-{lo}|{k}": dict(
            mean=float((np.array(acc[(hi, mo)][k]) - np.array(acc[(lo, mo)][k])).mean()),
            sd=float((np.array(acc[(hi, mo)][k]) - np.array(acc[(lo, mo)][k])).std()))
        for mo in MODES
        for lo, hi in (("laplace-20", "laplace-200"), ("laplace-200", "nuts-200"))
        for k in ("qrec", "qbrier", "qll", "qlp", "qcov")}

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"nuts_predictive_{ds}.json")
    json.dump(report, open(p, "w"), indent=1)
    np.savez(os.path.join(OUT, f"nuts_draws_{ds}.npz"), **draws_cache)
    print(f"\n  wrote {p}")


if __name__ == "__main__":
    main()
