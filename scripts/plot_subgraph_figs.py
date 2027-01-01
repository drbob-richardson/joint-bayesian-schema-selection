"""Paper figures for the Bayesian subgraph-selection paper: reliability curves + beta phase transition.

Reuses the exact-posterior machinery; all curves are cross-fit (held out by query fold). Writes PDFs into
paper-overleaf-subgraph/figures/ (and paper/figures/). Belief-growth trace (schema_growth) already exists.
  ./.venv/bin/python scripts/plot_subgraph_figs.py [bird|spider]
"""
from __future__ import annotations
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DS = sys.argv[1] if len(sys.argv) > 1 else "bird"
sys.argv = ["x", DS]
from bayes_subgraph_exact import build, bridge_flags, sigmoid, TAU  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = [os.path.join(ROOT, "paper", "figures"), os.path.join(ROOT, "paper-overleaf-subgraph", "figures")]
for d in OUT:
    os.makedirs(d, exist_ok=True)


def main():
    items, sch, a_by, cos_by, foldq = build()
    n = len(items)
    Q = []
    for qi in range(n):
        db, q, gold = items[qi]; tbls = sch[db][1]; edges = sch[db][5]
        av = np.array([a_by[qi][t] for t in tbls]); nn = len(tbls)
        masks = np.arange(1 << nn); bits = ((masks[:, None] >> np.arange(nn)) & 1).astype(float)
        ec = np.zeros(len(masks))
        for (i, j) in edges:
            ec += bits[:, i] * bits[:, j]
        gb = np.array([1.0 if t in gold else 0.0 for t in tbls])
        gidx = int(np.where((bits == gb).all(1))[0][0])
        Q.append(dict(db=db, tbls=tbls, bits=bits, Nsel=bits.sum(1), aX=bits @ av, ec=ec, gb=gb, gidx=gidx))

    def field_marg(qi, alpha, gamma, beta):
        d = Q[qi]; s = alpha * d["Nsel"] + gamma * d["aX"] + beta * d["ec"]
        s -= s.max(); p = np.exp(s); p /= p.sum()
        return (p[:, None] * d["bits"]).sum(0)

    def suff_exp(qi, a, g, b):
        d = Q[qi]; s = a * d["Nsel"] + g * d["aX"] + b * d["ec"]
        s -= s.max(); p = np.exp(s); p /= p.sum()
        return p @ d["Nsel"], p @ d["aX"], p @ d["ec"]

    def fit_psi(ids, iters=400, lr=0.05, l2=1e-3):
        psi = np.array([0.0, 1.0, 0.5])
        for _ in range(iters):
            g = np.zeros(3)
            for qi in ids:
                d = Q[qi]; EN, EaX, Eec = suff_exp(qi, *psi)
                g += [d["Nsel"][d["gidx"]] - EN, d["aX"][d["gidx"]] - EaX, d["ec"][d["gidx"]] - Eec]
            g = g / len(ids) - l2 * psi; psi = psi + lr * g; psi[2] = max(psi[2], 0.0)
        return psi

    def fit_hier(ids, iters=300, lr=0.05, lam=3.0):
        dbs = sorted(set(Q[qi]["db"] for qi in ids)); by = {db: [qi for qi in ids if Q[qi]["db"] == db] for db in dbs}
        psi0 = np.array([0.0, 1.0, 0.5]); psi = {db: psi0.copy() for db in dbs}
        for _ in range(iters):
            for db in dbs:
                g = np.zeros(3)
                for qi in by[db]:
                    d = Q[qi]; EN, EaX, Eec = suff_exp(qi, *psi[db])
                    g += [d["Nsel"][d["gidx"]] - EN, d["aX"][d["gidx"]] - EaX, d["ec"][d["gidx"]] - Eec]
                g = g / len(by[db]) - lam * (psi[db] - psi0) / len(by[db])
                psi[db] = psi[db] + lr * g; psi[db][2] = max(psi[db][2], 0.0)
            psi0 = np.mean([psi[db] for db in dbs], axis=0)
        return psi, psi0

    def held_out_beta(ids):
        best_b, best_r = 0.0, -1.0
        for b in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
            rs = []
            for qi in ids:
                m = field_marg(qi, 0.0, 1.0, b); d = Q[qi]; k = int(d["gb"].sum())
                rs.append(len(set(np.argsort(-m)[:k]) & set(np.where(d["gb"] == 1)[0])) / k)
            if np.mean(rs) > best_r:
                best_r, best_b = np.mean(rs), b
        return best_b

    tr = {te: [qi for qi in range(n) if foldq[qi] != te] for te in (0, 1)}
    beta_pt = {te: held_out_beta(tr[te]) for te in (0, 1)}
    psi_te = {te: fit_psi(tr[te]) for te in (0, 1)}
    hier_te = {te: fit_hier(tr[te]) for te in (0, 1)}

    METHODS = {
        "Independent ($\\beta{=}0$)": lambda qi: field_marg(qi, 0.0, 1.0, 0.0),
        "Coupled (fixed $\\beta$)": lambda qi: field_marg(qi, 0.0, 1.0, beta_pt[foldq[qi]]),
        "Global fit": lambda qi: field_marg(qi, *psi_te[foldq[qi]]),
        "Hierarchical MAP": lambda qi: field_marg(qi, *hier_te[foldq[qi]][0][Q[qi]["db"]]),
    }

    def ece_of(conf, hit, nbins=10):
        conf = np.asarray(conf); hit = np.asarray(hit); edges = np.linspace(0, 1, nbins + 1); N = len(conf); e = 0.0
        for b in range(nbins):
            lo, hi = edges[b], edges[b + 1]
            m = (conf >= lo) & (conf < hi if b < nbins - 1 else conf <= hi)
            if m.sum():
                e += m.sum() / N * abs(conf[m].mean() - hit[m].mean())
        return e

    def reliability(fn, nbins=10):
        conf, hit = [], []
        for qi in range(n):
            d = Q[qi]; m = fn(qi)
            conf.extend(m.tolist()); hit.extend(d["gb"].tolist())
        conf, hit = np.array(conf), np.array(hit)
        edges = np.linspace(0, 1, nbins + 1); xs, ys = [], []
        for b in range(nbins):
            lo, hi = edges[b], edges[b + 1]
            m = (conf >= lo) & (conf < hi if b < nbins - 1 else conf <= hi)
            if m.sum():
                xs.append(conf[m].mean()); ys.append(hit[m].mean())
        return np.array(xs), np.array(ys), ece_of(conf, hit)

    # ---- Figure 1: reliability curves --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.2, label="Perfect calibration", zorder=1)
    colors = {"Independent ($\\beta{=}0$)": "#4c72b0", "Coupled (fixed $\\beta$)": "#c44e52",
              "Global fit": "#55a868", "Hierarchical MAP": "#8172b3"}
    markers = {"Independent ($\\beta{=}0$)": "o", "Coupled (fixed $\\beta$)": "s",
               "Global fit": "^", "Hierarchical MAP": "D"}
    for name, fn in METHODS.items():
        xs, ys, e = reliability(fn)
        ax.plot(xs, ys, marker=markers[name], color=colors[name], lw=1.8, ms=5,
                label=f"{name} (ECE {e:.3f})", zorder=3)
    ax.set_xlabel("Predicted inclusion probability"); ax.set_ylabel("Empirical relevance frequency")
    ax.set_title(f"Marginal calibration ({DS.upper()})", fontsize=11)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="upper left", framealpha=0.95)
    ax.grid(alpha=0.25); fig.tight_layout()
    for d in OUT:
        fig.savefig(os.path.join(d, f"reliability_{DS}.pdf"))
    plt.close(fig)

    # ---- Figure 2: beta phase transition -----------------------------------------------------------
    betas = np.linspace(0, 3, 13); rec, prec, brr = [], [], []
    for b in betas:
        rs, ps, bh, bt = [], [], 0, 0
        for qi in range(n):
            d = Q[qi]; m = field_marg(qi, 0.0, 1.0, b); k = int(d["gb"].sum())
            sel = {i for i in range(len(d["tbls"])) if m[i] >= TAU} or {int(np.argmax(m))}
            gset = set(np.where(d["gb"] == 1)[0])
            rs.append(len(sel & gset) / k); ps.append(len(sel & gset) / max(len(sel), 1))
            for tb in bridge_flags(items, sch, a_by, qi):
                bt += 1; bh += (d["tbls"].index(tb) in sel)
        rec.append(np.mean(rs)); prec.append(np.mean(ps)); brr.append(bh / max(bt, 1))
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot(betas, rec, "-o", color="#4c72b0", lw=1.9, ms=4, label="Recall@$|g|$")
    ax.plot(betas, prec, "-s", color="#c44e52", lw=1.9, ms=4, label="Precision")
    ax.plot(betas, brr, "-^", color="#55a868", lw=1.9, ms=4, label="Weakly-signalled recov.")
    bhat = np.mean(list(beta_pt.values()))
    ax.axvline(bhat, color="#888888", ls=":", lw=1.4)
    ax.text(bhat + 0.05, 0.05, f"held-out $\\hat\\beta\\approx{bhat:.1f}$", fontsize=8, color="#555555")
    ax.set_xlabel("Coupling strength $\\beta$"); ax.set_ylabel("Rate")
    ax.set_title(f"Recovery window / phase transition ({DS.upper()})", fontsize=11)
    ax.set_ylim(0, 1.02); ax.legend(fontsize=9, loc="center right"); ax.grid(alpha=0.25); fig.tight_layout()
    for d in OUT:
        fig.savefig(os.path.join(d, f"phase_transition_{DS}.pdf"))
    plt.close(fig)
    print(f"[{DS}] wrote reliability_{DS}.pdf + phase_transition_{DS}.pdf to {OUT[1]}")


if __name__ == "__main__":
    main()
