"""Shared model code for the IJDSA revision runs (round-1 reviews).

The autologistic selection model of bayes_subgraph_hbayes.py, reimplemented at module level so
the revision experiments can import it. The data pipeline (build_features, db_tensors) is imported
from the original, so features never drift; only the fit/predict code is restated here, because in
the original it lives inside main() as closures and cannot be imported.

run `python scripts/ijdsa_rev_model.py bird` to check this reimplementation against the reference
numbers printed by the original script. That guard is what protects against silent drift.

Model, for query q in database d with unary log-odds a_{q,t} = theta' phi_{q,t}:
    p(x | Theta) ∝ exp( alpha_d sum_t x_t + sum_t a_{q,t} x_t + beta_d sum_{(s,t) in E} x_s x_t )
    alpha_d = alpha0 + sigma_a z^a_d,  beta_d = softplus(b0 + sigma_b z^b_d),  z_d ~ N(0, I)
Z is summed EXACTLY over all 2^{|V|} configurations. Priors: theta ~ N(0, 2^2 I),
alpha0, b0 ~ N(0, 3^2), sigma_a, sigma_b ~ Half-Normal(1).

Two switches drive the revision experiments:
  BETA_OFF  zero the coupling DURING FITTING, so the beta=0 baseline estimates its own intercept.
            The submitted baseline instead zeroed beta while keeping the coupled fit's intercept;
            Proposition 3 says that intercept is driven negative to compensate for attractive
            coupling, so reusing it makes the baseline under-select. That was reviewer M3.
  BETA_FIX  clamp beta_d to a constant for every database, for the coupling sweep.
  SIGNED    drop the softplus so beta_d may go negative; see the comment on the flag below.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

NFEAT = 6
BETA_OFF = [False]
BETA_FIX = [None]
# CENTERED swaps the uncentered pair term beta*sum x_s x_t for the centered autologistic
# interaction beta*sum (x_s - mu_s)(x_t - mu_t) of Caragea and Kaiser, where mu is the
# independent (large-scale) expectation sigmoid(a_t + alpha_d). Asked for three times:
# reviewer A's M2 and reviewer B's comments 2 and 4.
#
# Expanding, sum (x_s - mu_s)(x_t - mu_t) = sum x_s x_t - sum_t x_t * (sum_{s~t} mu_s) + c,
# and c does not depend on x so it cancels in the normalisation. The centered model is
# therefore the uncentered one with a node-specific offset -beta * (A mu)_t added to each
# unary logit, which is how it is implemented below. mu is recomputed from the current
# parameters rather than fixed from a prior independent fit, so the centering tracks the fit.
CENTERED = [False]
# SIZEC holds the size prior c(|S|) of eq. (8): a log pmf over set sizes 0..14, estimated from the
# gold-set sizes of the TRAINING databases and held fixed at prediction. When it is set, the
# prediction uses
#
#     log p(S | a, G) = sum_{t in S} a_t + beta T(S) + c(|S|) - log Z_c,
#
# so the scalar intercept alpha_d * |S| is REMOVED rather than kept alongside c, and Z_c
# normalises over NON-EMPTY subsets only. Both follow eq. (8): with alpha and an unrestricted c
# estimated together, alpha|S| is absorbed into c and the model is unidentified, and the empty set
# carries no size probability. Reviewer B4 asked for this prior under the hierarchical prediction
# rules, which is what setting it here provides; it is None everywhere else, so no stored run and
# no other script is affected.
SIZEC = [None]
# SIGNED drops the softplus from beta_d, so the coupling can be NEGATIVE. The submitted model has
# beta_d = softplus(.) > 0 strictly, which means it can say "the graph does not matter here" by
# driving beta to zero but can never say "the graph matters negatively here". Its only defence
# against an uninformative or hub-heavy schema is to switch itself off. Table S5 shows dense
# graphs doing exactly that. This flag asks whether any database would rather repel than abstain.
#
# Two consequences to keep in mind when reading the output:
#  - Proposition 2's mass bound and the sign in Proposition 3 both rest on FKG positive
#    association, which needs beta >= 0. Under this flag they hold only on the databases that
#    fit a non-negative beta_d, so the propositions become conditional, not general.
#  - The plug-in/predictive gap diagnosed in section 5.2 of the ledger is a JENSEN gap from the
#    convexity of softplus: E[softplus(b0 + sb z)] > softplus(b0), by 65-80% on these fits. A
#    signed link is the identity, so E[b0 + sb z] = b0 exactly and that gap must VANISH. That is
#    a falsifiable prediction of the diagnosis, and the cheapest check that this flag works.
SIGNED = [False]
# LINK generalises the map from (b0 + sigma_b z) to beta_d. "softplus" is the submitted model.
# "identity" is SIGNED. "exp" makes beta_d log-normal across databases, which is the alternative
# reviewer A's M2 asks for by name ("a tighter or log-normal prior on beta_d").
LINK = ["softplus"]
# PAIRSTAT picks the per-mask pair statistic the coupling multiplies.
#   "ec"  selected edge COUNT, the submitted model. Maximised by dense induced subgraphs.
#   "ecn" the same edges weighted 1/sqrt(deg_s deg_t), so a hub table's many edges stop
#         dominating the sum. Aimed at the hub-pull failure mode.
PAIRSTAT = ["ec"]
# CONN adds -gamma * (components(S) - 1), a reward for the selected subgraph being CONNECTED.
# Section 23 of the ledger measures gold sets: 95.1% of BIRD and 92.6% of Spider gold sets are
# connected, while the gold set is not the densest subset of its size in over 98% of queries. So
# connectedness is the structural fact the data supports and edge count is not.
#
# NOTE this is a GLOBAL function of the configuration, not a sum over pairs. The model stops being
# an autologistic field, FKG no longer applies, and Propositions 2 and 3 do not cover it. Exact
# enumeration is unaffected, since Z is already a sum over all 2^|V| masks. That is the point: no
# diffusion kernel or local message rule can represent this term, which is why it is the one
# answer to reviewer B's comment 5 that needs the enumeration rather than merely permitting it.
CONN = [False]
# ETYPE splits the pair term by edge type. ec = ecplain + echub, so beta_d * ec + b2 * echub gives
# plain edges beta_d and hub edges beta_d + b2, with one extra global scalar. An edge is a HUB edge
# when either endpoint has degree >= HUBDEG. Two types is as much as 8 and 20 databases support.
ETYPE = [False]
HUBDEG = [3]
# ETA tempers the likelihood: the fitted object becomes a Gibbs posterior, exp(eta * ll) * prior,
# in the sense of Bissiri, Holmes and Walker. Under misspecification maximum likelihood
# over-weights the misspecified sufficient statistic, and section 22 shows the overshoot survives a
# change of link, so it is a property of the estimator and not of the parameterisation. eta < 1
# shrinks the whole fit toward the prior and is chosen on held-out proper score, never on the test
# fold. Section 5.3 already does this informally for beta alone and wins 6 of 8 cells.
ETA = [1.0]
# BPRIOR scales the prior sd on b0 and sigma_b ONLY, leaving theta and the alpha hierarchy alone.
# This is the "tighter prior on beta_d" half of reviewer A's M2.
BPRIOR = [1.0]
# Section 24 found BPRIOR null, and the reason is that it moved two things at once in opposite
# directions. Under a softplus link a N(0, 3^2) prior on b0 puts the PRIOR MODE of beta_d at
# softplus(0) = 0.693, already above the 0.20-0.35 (BIRD) and 0.10-0.20 (Spider) range the sweep
# in section 5.3 identifies. So shrinking b0 toward zero pulls the coupling UP while shrinking
# sigma_b pulls the Jensen gap DOWN, and the two cancel. Nobody chose that prior; it is what a
# default mean-zero Gaussian happens to mean once it is pushed through a softplus.
#
# B0MEAN  recentres the prior on b0. The prior mode of beta_d becomes softplus(B0MEAN).
# SBPRIOR scales the half-normal prior sd on sigma_b ALONE, which is the "shrinkage adjustments
#         on sigma_beta" that reviewer B's comment 2 asks for by name and that BPRIOR conflated
#         with the b0 prior. sigma_b fits at 2.1-2.5 against a Half-Normal(1) prior, so the
#         likelihood is overwhelming that prior, and sigma_b is what drives the 65-80% Jensen gap.
# DBCOV regresses BOTH random effects on observable DATABASE-LEVEL covariates:
#     alpha_d = alpha0 + ca' u_d + sigma_a z^a_d
#     beta_d  = link(b0 + cb' u_d + sigma_b z^b_d)
# with u_d = [log n_tables, edge density], standardised across the dataset's databases.
#
# This is the standard mixed-model response to a large between-group variance when group-level
# predictors are available, and it is aimed squarely at LODO. A held-out database has no fitted
# z_d, so the submitted model can only offer it the population mean; but its schema statistics ARE
# observable at prediction time, so the FIXED part ca' u_d and cb' u_d transfers to a database
# never seen. Two further consequences worth checking: sigma_b may be large because it is
# absorbing explainable variation, in which case this shrinks it legitimately rather than by prior
# fiat; and section 22 found that density does not explain the SIGN of beta, which is a different
# question from whether it explains its LEVEL.
#
# Standardisation uses all databases in the dataset. That is not leakage: u_d is read off the
# schema catalogue, which is available for a held-out database at deployment, and centring a known
# covariate carries no outcome information.
# DBCOV takes False, "alpha" or "both". Section 31 found the COUPLING has no transferable
# covariate relationship (density against beta_d is -0.50/-0.66 on BIRD and +0.50 on Spider, a
# sign flip that survives going from 8 to 11 databases), while the INTERCEPT does: alpha_d against
# log n_tables is -0.457 at 8 BIRD databases, -0.885 at 11, and -0.756 on Spider, consistently
# signed and strengthening with more groups. So "alpha" regresses only the intercept and leaves
# beta_d's between-database variation as the idiosyncratic quantity it appears to be.
DBCOV = [False]
B0MEAN = [0.0]
SBPRIOR = [1.0]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def link(u):
    """beta_d = link(b0 + sigma_b z). softplus by default, identity under SIGNED.

    Every beta_d in this module goes through here. The plug-in arm reads it from unpack() and the
    unseen-database arm recomputes it in predict_dist_pop(); routing both through one function is
    what stops a flag from being applied to one arm and not the other."""
    if SIGNED[0] or LINK[0] == "identity":
        return u
    if LINK[0] == "exp":
        return torch.exp(u)
    if LINK[0] != "softplus":
        raise ValueError(f"unknown LINK {LINK[0]!r}")
    return torch.nn.functional.softplus(u)


_LOADED = [None]


def load(ds, tensors=True):
    """Import the original pipeline with sys.argv set the way it expects, and build tensors.

    ONE DATASET PER PROCESS. `bayes_subgraph_hbayes` reads its dataset from sys.argv at MODULE
    level, so the second import in a process is a no-op from sys.modules and silently returns the
    FIRST dataset's features under the second dataset's name. Every production script here calls
    load() once, so no stored result is affected, but an ad-hoc two-dataset script would be wrong
    without noticing. Hence the guard rather than a comment."""
    if _LOADED[0] is not None and _LOADED[0] != ds:
        raise RuntimeError(
            f"load({ds!r}) after load({_LOADED[0]!r}) in the same process. "
            f"bayes_subgraph_hbayes freezes its dataset at import, so this would return "
            f"{_LOADED[0]!r} features labelled {ds!r}. Run one dataset per process.")
    _LOADED[0] = ds
    torch.set_default_dtype(torch.float64)
    saved = sys.argv
    sys.argv = ["x", ds]
    try:
        import bayes_subgraph_hbayes as H
        out, sch, fold = H.build_features()
        # db_tensors materialises all 2^|V| configurations per database, so it is only callable
        # where |V| is small. bird_big tops out at 65 tables and 1 << 65 raises
        # "Maximum allowed size exceeded" rather than merely being slow, so a dataset that must be
        # predicted by candidate restriction loads with tensors=False and enumerates over the pool
        # instead. Asking for tensors on such a dataset is a programming error, not a resource
        # limit, so it fails with that explanation rather than the numpy message.
        if tensors:
            big = max((len(o["tbls"]) for o in out), default=0)
            if big > 24:
                raise RuntimeError(
                    f"load({ds!r}) asked for exact-enumeration tensors, but its largest schema has "
                    f"{big} tables and 2**{big} configurations cannot be materialised. Predict this "
                    f"dataset with candidate-restricted inference and load it with tensors=False.")
            T = H.db_tensors(out)
        else:
            T = None
    finally:
        sys.argv = saved
    for o in out:
        o["phi_t"] = torch.tensor(o["phi"])
        gm = 0
        for t in o["gold"]:
            gm |= (1 << o["tbls"].index(t))
        o["gidx"] = gm
    dbs = sorted(set(o["db"] for o in out))
    return out, T, fold, dbs, {d: i for i, d in enumerate(dbs)}


class Model:
    def __init__(self, out, T, dbs, dbi, nfeat=NFEAT):
        self.out, self.T, self.dbs, self.dbi = out, T, dbs, dbi
        self.n = len(out)
        self.nfeat = nfeat        # >6 when extra unary node features are appended (M8)

    def adj(self, db):
        """Dense adjacency of the schema graph, cached. Used only by the centered variant."""
        if not hasattr(self, "_adj"):
            self._adj = {}
        if db not in self._adj:
            o = next(x for x in self.out if x["db"] == db)
            nn = len(o["tbls"]); A = torch.zeros(nn, nn)
            for (i, j) in o["edges"]:
                A[i, j] = 1.0; A[j, i] = 1.0
            self._adj[db] = A
        return self._adj[db]

    def stats(self, db):
        """Per-mask structural statistics for this schema, cached. One row per configuration.

        ec     selected edge count, taken from the original pipeline so it cannot drift
        ecn    the same edges weighted 1/sqrt(deg_s deg_t)
        echub  edge count restricted to edges with an endpoint of degree >= HUBDEG
        cex    components(S) - 1 for a non-empty S, else 0. Zero exactly when S is connected.

        cex is computed by flood fill over integer bitmasks rather than from the dense adjacency,
        because it is a global property and there are 2^n masks to cover. n <= 14 here."""
        key = (db, PAIRSTAT[0], HUBDEG[0])
        if not hasattr(self, "_stats"):
            self._stats = {}
        if key in self._stats:
            return self._stats[key]
        o = next(x for x in self.out if x["db"] == db)
        t = self.T[db]
        nn = len(o["tbls"])
        bits = t["bits"].numpy()
        deg = np.zeros(nn)
        nbr = [0] * nn
        edges = set()
        for (i, j) in o["edges"]:
            if i == j or (min(i, j), max(i, j)) in edges:
                continue
            edges.add((min(i, j), max(i, j)))
        for (i, j) in edges:
            deg[i] += 1; deg[j] += 1
            nbr[i] |= (1 << j); nbr[j] |= (1 << i)
        ecn = np.zeros(len(bits)); echub = np.zeros(len(bits))
        for (i, j) in edges:
            both = bits[:, i] * bits[:, j]
            ecn += both / np.sqrt(max(deg[i], 1.0) * max(deg[j], 1.0))
            if max(deg[i], deg[j]) >= HUBDEG[0]:
                echub += both
        cex = np.zeros(len(bits))
        for m in range(len(bits)):
            rem, c = m, 0
            while rem:
                c += 1
                comp, frontier = 0, rem & -rem
                while frontier:
                    comp |= frontier
                    nxt, f = 0, frontier
                    while f:
                        b = f & -f
                        nxt |= nbr[b.bit_length() - 1]
                        f ^= b
                    frontier = nxt & rem & ~comp
                rem &= ~comp
            cex[m] = max(c - 1, 0)
        d = {"ec": t["ec"], "ecn": torch.tensor(ecn),
             "echub": torch.tensor(echub), "cex": torch.tensor(cex)}
        self._stats[key] = d
        return d

    NDBCOV = 2        # [log n_tables, edge density]

    def dbcov(self):
        """Standardised database-level covariate matrix, (n_databases, NDBCOV), cached."""
        if not hasattr(self, "_dbcov"):
            rows = []
            for db in self.dbs:
                o = next(x for x in self.out if x["db"] == db)
                nn = len(o["tbls"])
                ed = {(min(i, j), max(i, j)) for (i, j) in o["edges"] if i != j}
                poss = nn * (nn - 1) / 2.0
                rows.append([np.log(nn), (len(ed) / poss) if poss else 0.0])
            U = np.asarray(rows, dtype=float)
            mu, sd = U.mean(0), U.std(0)
            sd[sd < 1e-9] = 1.0
            self._dbcov = torch.tensor((U - mu) / sd)
        return self._dbcov

    def nextra(self):
        """Extra scalar parameters appended AFTER z, so existing P indices never move."""
        nc = {False: 0, "alpha": 1, "both": 2}[DBCOV[0]]
        return int(CONN[0]) + int(ETYPE[0]) + nc * self.NDBCOV

    def extras(self, P):
        """gamma (connectivity) and b2 (hub-edge offset), read from the tail of P."""
        v = P[self.nfeat + 4 + 2 * len(self.dbs):]
        d, k = {}, 0
        if CONN[0]:
            d["gamma"] = v[k]; k += 1
        if ETYPE[0]:
            d["b2"] = v[k]; k += 1
        if DBCOV[0]:
            d["ca"] = v[k:k + self.NDBCOV]; k += self.NDBCOV
            if DBCOV[0] == "both":
                d["cb"] = v[k:k + self.NDBCOV]; k += self.NDBCOV
        return d

    def pair_energy(self, db, beta, ex):
        """The structural part of the energy as a vector over masks: coupling, hub offset and
        connectivity reward. With every flag off this is exactly beta * ec, the submitted model."""
        st = self.stats(db) if (PAIRSTAT[0] != "ec" or CONN[0] or ETYPE[0]) else None
        e = beta * (self.T[db]["ec"] if st is None else st[PAIRSTAT[0]])
        if ETYPE[0]:
            e = e + ex["b2"] * st["echub"]
        if CONN[0]:
            e = e - ex["gamma"] * st["cex"]
        return e

    def center_offset(self, a, alpha_d_i, beta_d_i, db):
        """-beta * (A mu)_t, the unary offset that turns the uncentered pair term centered."""
        mu = torch.sigmoid(a + alpha_d_i)
        return -beta_d_i * (mu @ self.adj(db))

    # ---------------------------------------------------------------- parameters
    def unpack(self, P):
        F = self.nfeat
        theta = P[:F]
        alpha0, b0, lsa, lsb = P[F], P[F + 1], P[F + 2], P[F + 3]
        z = P[F + 4:F + 4 + 2 * len(self.dbs)].reshape(len(self.dbs), 2)
        sa, sb = torch.exp(lsa), torch.exp(lsb)
        la = alpha0 + sa * z[:, 0]
        lb = b0 + sb * z[:, 1]
        if DBCOV[0]:
            U = self.dbcov()
            exv = self.extras(P)            # one index path, so unpack and extras cannot diverge
            la = la + U @ exv["ca"]
            if DBCOV[0] == "both":
                lb = lb + U @ exv["cb"]
        alpha_d = la
        beta_d = link(lb)
        if BETA_OFF[0]:
            beta_d = torch.zeros_like(beta_d)
        if BETA_FIX[0] is not None:
            beta_d = torch.full_like(beta_d, float(BETA_FIX[0]))
        return theta, alpha0, b0, sa, sb, z, alpha_d, beta_d

    def neg_log_joint(self, P, train_idx):
        theta, alpha0, b0, sa, sb, z, alpha_d, beta_d = self.unpack(P)
        by = {}
        for i in train_idx:
            by.setdefault(self.out[i]["db"], []).append(i)
        ll = 0.0
        for db, idxs in by.items():
            t = self.T[db]; di = self.dbi[db]
            phi = torch.stack([self.out[i]["phi_t"] for i in idxs])
            a = phi @ theta
            if CENTERED[0]:
                a = a + self.center_offset(a, alpha_d[di], beta_d[di], db)
            score = (alpha_d[di] * t["Nsel"][None, :] + a @ t["bits"].T
                     + self.pair_energy(db, beta_d[di], self.extras(P))[None, :])
            gidx = torch.tensor([self.out[i]["gidx"] for i in idxs])
            ll = ll + (score.gather(1, gidx[:, None]).squeeze(1)
                       - torch.logsumexp(score, dim=1)).sum()
        PR2 = float(os.environ.get("HB_PRIOR", "1.0")) ** 2
        BP2 = BPRIOR[0] ** 2
        lp = (-(theta ** 2).sum() / (2 * 4.0 * PR2) - (alpha0 ** 2) / (2 * 9.0 * PR2)
              - ((b0 - B0MEAN[0]) ** 2) / (2 * 9.0 * PR2 * BP2))
        lp = (lp - (sa ** 2) / (2 * PR2)
              - (sb ** 2) / (2 * PR2 * BP2 * SBPRIOR[0] ** 2)
              + torch.log(sa) + torch.log(sb))
        lp = lp - (z ** 2).sum() / 2.0
        for v in self.extras(P).values():       # the new terms get the same N(0, 3^2) as b0
            # .sum() because DBCOV's ca / cb are VECTORS while gamma / b2 are scalars; a 0-dim
            # tensor sums to itself, so this is correct for both and keeps lp a scalar.
            lp = lp - (v ** 2).sum() / (2 * 9.0 * PR2)
        return -(ETA[0] * ll + lp)

    def fit_map(self, train_idx, steps=300):
        P = torch.zeros(self.nfeat + 4 + 2 * len(self.dbs) + self.nextra(),
                        requires_grad=True)
        with torch.no_grad():
            P[self.nfeat + 2] = -0.5; P[self.nfeat + 3] = -0.5
        opt = torch.optim.Adam([P], lr=0.05)
        for _ in range(steps):
            opt.zero_grad(); self.neg_log_joint(P, train_idx).backward(); opt.step()
        return P.detach()

    def laplace_samples(self, P, train_idx, k=25):
        P = P.clone().requires_grad_(True)
        g = torch.autograd.grad(self.neg_log_joint(P, train_idx), P, create_graph=True)[0]
        H = torch.zeros(len(P), len(P))
        for i in range(len(P)):
            H[i] = torch.autograd.grad(g[i], P, retain_graph=True)[0]
        H = 0.5 * (H + H.T) + 1e-4 * torch.eye(len(P))
        cov = torch.linalg.inv(H)
        # Escalating jitter. A short or reduced-data fit can leave the Hessian indefinite, which
        # used to raise and kill the whole run. Jitter is only ever reached on the path that would
        # otherwise have thrown, so a fit that already succeeded is bit-for-bit unchanged.
        sym = (cov + cov.T) / 2
        L = None
        for jit in (1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
            try:
                L = torch.linalg.cholesky(sym + jit * torch.eye(len(P)))
                if jit > 1e-8:
                    print(f"      [laplace] Hessian indefinite, jitter raised to {jit:g}",
                          flush=True)
                break
            except torch._C._LinAlgError:
                continue
        if L is None:
            raise RuntimeError("Laplace covariance not positive-definite even at jitter 0.1; "
                               "the fit has not converged and its draws would be meaningless")
        rng = torch.Generator().manual_seed(0)
        return [P.detach() + L @ torch.randn(len(P), generator=rng) for _ in range(k)]

    # ---------------------------------------------------------------- prediction
    def predict_dist(self, P_samples, qi, beta_zero=False):
        """In-domain: joint over the 2^n configurations using this database's own effects."""
        o = self.out[qi]; t = self.T[o["db"]]; di = self.dbi[o["db"]]
        pacc = torch.zeros(len(t["Nsel"]))
        for P in P_samples:
            theta, _, _, _, _, _, alpha_d, beta_d = self.unpack(P)
            bd = torch.zeros(()) if beta_zero else beta_d[di]
            a = o["phi_t"] @ theta
            if CENTERED[0]:
                a = a + self.center_offset(a, alpha_d[di], bd, o["db"])
            score = (alpha_d[di] * t["Nsel"] + t["bits"] @ a
                     + self.pair_energy(o["db"], bd, self.extras(P)))
            pacc = pacc + torch.softmax(score, dim=0)
        pavg = pacc / len(P_samples)
        return pavg.numpy(), ((pavg[:, None] * t["bits"]).sum(0)).numpy()

    def predict_dist_pop(self, P_samples, qi, zd, beta_zero=False, mean_effect=False):
        """Unseen database: the random effect is drawn from its prior, or fixed at the population
        mean. zd gives COMMON RANDOM NUMBERS so arms are paired on identical draws."""
        o = self.out[qi]; t = self.T[o["db"]]; pacc = torch.zeros(len(t["Nsel"]))
        for j, P in enumerate(P_samples):
            theta, alpha0, b0, sa, sb, _, _, _ = self.unpack(P)
            za = torch.zeros(()) if mean_effect else zd[j, 0]
            zb = torch.zeros(()) if mean_effect else zd[j, 1]
            la_, lb_ = alpha0 + sa * za, b0 + sb * zb
            if DBCOV[0]:
                # The held-out database's schema statistics ARE observable at prediction time, so
                # the fixed part transfers even though its z_d does not. This is the mechanism.
                u = self.dbcov()[self.dbi[o["db"]]]
                exv = self.extras(P)
                la_ = la_ + u @ exv["ca"]
                if DBCOV[0] == "both":
                    lb_ = lb_ + u @ exv["cb"]
            alpha = la_
            beta = torch.zeros(()) if beta_zero else link(lb_)
            a = o["phi_t"] @ theta
            if CENTERED[0]:
                a = a + self.center_offset(a, alpha, beta, o["db"])
            score = (alpha * t["Nsel"] + t["bits"] @ a
                     + self.pair_energy(o["db"], beta, self.extras(P)))
            if SIZEC[0] is not None:
                score = (score - alpha * t["Nsel"]) + SIZEC[0][t["Nsel"].long()]
                score = torch.where(t["Nsel"] > 0, score,
                                    torch.full_like(score, -1e30))
            pacc = pacc + torch.softmax(score, dim=0)
        pavg = pacc / len(P_samples)
        return pavg.numpy(), ((pavg[:, None] * t["bits"]).sum(0)).numpy()

    def weak_gold(self, P, qi):
        """bridges_of() from the original: gold tables with negative unary field ranked outside
        the top-|gold| ON THE UNARY SCORE.

        WARNING, and this is why the metric must not carry a superiority claim: with beta = 0 the
        model factorises into independent Bernoullis with logit a_t + alpha, so the marginal
        ranking IS the unary ranking used here to pick the targets. Any beta = 0 arm therefore
        scores zero on recovery of this set by construction, whatever its quality. Verified to
        4e-15 over 3000 random schemas (see ijdsa_rev_analyse.py --circularity). The main text
        already calls this set 'by construction'; keep it as a mechanism diagnostic only."""
        o = self.out[qi]
        a = (o["phi_t"] @ self.unpack(P)[0]).detach().numpy()
        rank = {t: r for r, t in enumerate(np.argsort(-a))}
        return [o["tbls"][t] for t in range(len(o["tbls"]))
                if o["tbls"][t] in o["gold"] and a[t] < 0 and rank[t] >= len(o["gold"])]


def ece(conf, hit, nb=10):
    conf = np.asarray(conf); hit = np.asarray(hit); e = 0.0; N = len(conf)
    ed = np.linspace(0, 1, nb + 1)
    for b in range(nb):
        m = (conf >= ed[b]) & (conf < ed[b + 1] if b < nb - 1 else conf <= ed[b + 1])
        if m.sum():
            e += m.sum() / N * abs(conf[m].mean() - hit[m].mean())
    return e


def marg_scores(conf, hit):
    cc = np.clip(np.asarray(conf), 1e-9, 1 - 1e-9); hh = np.asarray(hit)
    return (ece(conf, hit), float(np.mean((cc - hh) ** 2)),
            float(-np.mean(hh * np.log(cc) + (1 - hh) * np.log(1 - cc))))


# ---------------------------------------------------------------- drift guard
REFERENCE = {   # from `bayes_subgraph_hbayes.py <ds> xfit`, cross-fit arms, as of 2026-12-08
    "bird":   {"independent": (0.082, 0.137, 0.427, 0.771), "plugin": (0.019, 0.120, 0.380, 0.809)},
    "spider": {"independent": (0.100, 0.120, 0.378, 0.903), "plugin": (0.027, 0.100, 0.332, 0.919)},
}

if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "bird"
    out, T, fold, dbs, dbi = load(ds)
    M = Model(out, T, dbs, dbi)
    print(f"=== drift guard: {ds} ({M.n} queries, {len(dbs)} DBs) ===")
    acc = {"independent": [[], [], []], "plugin": [[], [], []]}
    for te in (0, 1):
        tr = [i for i in range(M.n) if fold[i] != te]
        Pm = M.fit_map(tr); Ps = M.laplace_samples(Pm, tr, k=25)
        for qi in range(M.n):
            if fold[qi] != te:
                continue
            o = out[qi]
            gb = np.array([1.0 if t in o["gold"] else 0.0 for t in o["tbls"]])
            for nm, smp, bz in (("independent", Ps, True), ("plugin", [Pm], False)):
                _, m = M.predict_dist(smp, qi, beta_zero=bz)
                acc[nm][0].extend(m.tolist()); acc[nm][1].extend(gb.tolist())
                sel = {o["tbls"][i] for i in np.argsort(-m)[:len(o["gold"])]}
                acc[nm][2].append(len(o["gold"] & sel) / len(o["gold"]))
    ok = True
    for nm, (C, Hh, R) in acc.items():
        e, b, l = marg_scores(C, Hh); r = float(np.mean(R))
        ref = REFERENCE[ds][nm]
        got = (e, b, l, r)
        bad = [i for i in range(4) if abs(got[i] - ref[i]) > 0.004]
        ok &= not bad
        print(f"  {nm:<12} ECE {e:.3f} Brier {b:.3f} log {l:.3f} recall {r:.3f}"
              f"   reference {ref}   {'OK' if not bad else 'DRIFT at ' + str(bad)}")
    print("  reimplementation matches the original." if ok else
          "  MISMATCH: the base model changed, or this file is stale. Reconcile before trusting runs.")
