"""Zero-dependency Plackett-Luce ratings: Weng-Lin online updater + exact-MAP batch fit for TI4-Bench."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class PlayerRating:
    model_id: str
    mu: float = 25.0
    sigma: float = 25.0 / 3.0
    matches: int = 0

    @property
    def ordinal(self) -> float:
        """Conservative skill estimate (mu - 3*sigma, standard leaderboard sorting score)."""
        return self.mu - 3.0 * self.sigma

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "model_id": self.model_id,
            "mu": round(self.mu, 3),
            "sigma": round(self.sigma, 3),
            "ordinal": round(self.ordinal, 3),
            "matches": self.matches,
        }


class PlackettLuceModel:
    """Weng & Lin (2011) Plackett-Luce Bayesian online multiplayer rating updater.

    Supports arbitrary 4-6 player rankings (including ties via equal rank integers).
    Reference: Weng & Lin, 'A Bayesian Approximation Method for Online Ranking', JMLR 2011.
    """

    def __init__(
        self,
        mu: float = 25.0,
        sigma: float = 25.0 / 3.0,
        beta: float | None = None,
        tau: float | None = None,
        kappa: float = 1e-4,
    ) -> None:
        self.default_mu = mu
        self.default_sigma = sigma
        self.beta = beta if beta is not None else sigma / 2.0
        self.tau = tau if tau is not None else sigma / 100.0
        self.kappa = kappa
        self.ratings: dict[str, PlayerRating] = {}

    def get_rating(self, model_id: str) -> PlayerRating:
        if model_id not in self.ratings:
            self.ratings[model_id] = PlayerRating(model_id=model_id, mu=self.default_mu, sigma=self.default_sigma)
        return self.ratings[model_id]

    def update_match(self, ranked_participants: list[tuple[str, int]]) -> None:
        """Update ratings given `[(model_id, rank), ...]` where lower rank is better (1 = winner).

        If the same `model_id` occupies multiple seats in one match, each seat is treated as a
        distinct team observation sharing that model's prior and the deltas are averaged cleanly.
        """
        if len(ranked_participants) < 2:
            return
        # Pure mirror / self-play match (only 1 unique model) carries zero external skill signal;
        # skip so sigma doesn't artificially shrink and inflate ordinal!
        unique_models = {mid for mid, _ in ranked_participants}
        if len(unique_models) < 2:
            for mid in unique_models:
                self.get_rating(mid).matches += len(ranked_participants)
            return

        # Snapshot priors and add dynamics factor tau
        k = len(ranked_participants)
        priors: list[tuple[str, int, float, float]] = []
        for mid, rank in ranked_participants:
            r = self.get_rating(mid)
            sigma_eff = math.sqrt(r.sigma * r.sigma + self.tau * self.tau)
            priors.append((mid, rank, r.mu, sigma_eff))

        # Sort by rank ascending (best first)
        priors.sort(key=lambda x: x[1])

        beta_sq = self.beta * self.beta
        c = math.sqrt(sum(s * s + beta_sq for _, _, _, s in priors))
        exp_scores = [math.exp(mu / c) for _, _, mu, _ in priors]

        # Precompute denominator sums for each rank threshold (all players with rank >= rank_q)
        sum_q: list[float] = []
        for q in range(k):
            rq = priors[q][1]
            s_val = sum(exp_scores[j] for j in range(k) if priors[j][1] >= rq)
            sum_q.append(max(s_val, 1e-12))

        # Count ties per rank
        rank_counts: dict[int, int] = {}
        for _, r, _, _ in priors:
            rank_counts[r] = rank_counts.get(r, 0) + 1

        # Compute per-seat omega (mu delta) and delta (sigma shrinkage)
        seat_mu_deltas: dict[str, list[float]] = {}
        seat_var_scales: dict[str, list[float]] = {}

        for i in range(k):
            mid, ri, _mu_i, sig_i = priors[i]
            sig_sq = sig_i * sig_i
            gamma_i = sig_i / c

            omega_sum = 0.0
            delta_sum = 0.0
            for q in range(k):
                rq = priors[q][1]
                if rq > ri:
                    continue
                p_iq = exp_scores[i] / sum_q[q]
                a_q = rank_counts[rq]
                # Weng & Lin (2011) Alg. 4 / OpenSkill: the "(1 - p)" term applies only to q == i itself;
                # every other q ranked at or above i (including tied teammates) contributes -p_iq.
                if q == i:
                    omega_sum += (1.0 - p_iq) / a_q
                else:
                    omega_sum += (-p_iq) / a_q
                delta_sum += (p_iq * (1.0 - p_iq)) / a_q

            d_mu = (sig_sq / c) * omega_sum
            d_var_ratio = gamma_i * (sig_sq / (c * c)) * delta_sum
            var_scale = max(self.kappa, 1.0 - d_var_ratio)

            seat_mu_deltas.setdefault(mid, []).append(d_mu)
            seat_var_scales.setdefault(mid, []).append(var_scale)

        # Apply averaged updates per unique model_id
        for mid, deltas in seat_mu_deltas.items():
            r = self.get_rating(mid)
            sigma_eff_sq = r.sigma * r.sigma + self.tau * self.tau
            avg_d_mu = sum(deltas) / len(deltas)
            avg_scale = sum(seat_var_scales[mid]) / len(seat_var_scales[mid])
            r.mu += avg_d_mu
            r.sigma = math.sqrt(max(self.kappa, sigma_eff_sq * avg_scale))
            r.matches += len(deltas)

    def leaderboard(self) -> list[PlayerRating]:
        return sorted(self.ratings.values(), key=lambda r: (r.ordinal, r.mu), reverse=True)

    @classmethod
    def fit_batch(
        cls,
        matches: list[list[tuple[str, int]]],
        *,
        max_iter: int = 100,
        tol: float = 1e-10,
        prior_strength: float = 0.05,
        mu_center: float = 25.0,
        scale: float = 4.0,
    ) -> dict[str, PlayerRating]:
        """Order-invariant batch Plackett-Luce fit: exact MAP + constrained Laplace uncertainty.

        Model: log-strengths ``theta_m`` with stage-wise Plackett-Luce likelihood (tied finishers share a
        stage, each credited ``1/|tie|``) and an independent Gaussian prior ``theta_m ~ N(0, 1/prior_strength)``.
        The log-posterior is strictly concave, so damped Newton converges to the unique MAP. Because the
        likelihood is shift-invariant, the MAP is automatically mean-zero (sum of the prior gradient must
        cancel the likelihood gradient, whose components sum to 0).

        ``sigma`` is the Laplace standard error of the *centered* strength ``theta_m - mean(theta)``:
        ``sqrt([C H^-1 C]_mm)`` with ``H`` the full negative Hessian (likelihood Fisher information with all
        off-diagonal covariance terms + prior precision) and ``C = I - 11^T/k`` the sum-to-zero projector.
        It is *not* capped; with little data it reverts towards the prior SD ``scale / sqrt(prior_strength)``.

        Reported scale: ``mu = mu_center + scale * theta`` and ``sigma = scale * se``. This is a log-strength
        scale chosen to look familiar; it is NOT the OpenSkill/TrueSkill (mu=25, sigma=25/3) scale and the
        numbers are not comparable with OpenSkill ratings. Models that only appear in self-play matches carry
        no signal and get the unrated default ``(mu_center, 25/3)``.
        """
        filtered: list[list[tuple[str, int]]] = []
        match_counts: dict[str, int] = {}
        all_models: set[str] = set()
        for m in matches:
            uniq = {mid for mid, _ in m}
            all_models.update(uniq)
            for mid, _ in m:
                match_counts[mid] = match_counts.get(mid, 0) + 1
            if len(uniq) >= 2:
                filtered.append(sorted(m, key=lambda x: (x[1], x[0])))

        if not all_models:
            return {}

        active_models = sorted({mid for m in filtered for mid, _ in m})
        out: dict[str, PlayerRating] = {}
        for m in sorted(all_models - set(active_models)):
            out[m] = PlayerRating(model_id=m, mu=mu_center, sigma=25.0 / 3.0, matches=match_counts.get(m, 0))
        if not active_models:
            return out

        k = len(active_models)
        idx = {m: i for i, m in enumerate(active_models)}
        lam = max(float(prior_strength), 1e-9)
        # Pre-compile stages: (winner credits per model index, multiplicity of each model in the risk set)
        stages: list[tuple[dict[int, float], dict[int, int]]] = []
        for m in filtered:
            ranks_ordered = sorted({r for _, r in m})
            for rk in ranks_ordered[:-1]:
                at_rk = [mid for mid, r in m if r == rk]
                credit: dict[int, float] = {}
                for w in at_rk:
                    credit[idx[w]] = credit.get(idx[w], 0.0) + 1.0 / len(at_rk)
                mult: dict[int, int] = {}
                for mid, r in m:
                    if r >= rk:
                        mult[idx[mid]] = mult.get(idx[mid], 0) + 1
                stages.append((credit, mult))

        def _logpost_grad_hess(theta: list[float]) -> tuple[float, list[float], list[list[float]]]:
            lp = -0.5 * lam * sum(t * t for t in theta)
            g = [-lam * t for t in theta]
            h = [[0.0] * k for _ in range(k)]  # negative Hessian
            for i in range(k):
                h[i][i] = lam
            for credit, mult in stages:
                mx = max(theta[j] for j in mult)
                w = {j: c * math.exp(theta[j] - mx) for j, c in mult.items()}
                s = sum(w.values())
                lp += sum(c * theta[j] for j, c in credit.items()) - (mx + math.log(s))
                p = {j: wj / s for j, wj in w.items()}
                for j, c in credit.items():
                    g[j] += c
                for j, pj in p.items():
                    g[j] -= pj
                    h[j][j] += pj
                    for jj, pjj in p.items():
                        h[j][jj] -= pj * pjj
            return lp, g, h

        theta = [0.0] * k
        lp, g, h = _logpost_grad_hess(theta)
        for _ in range(max_iter):
            step = _solve_spd(h, g)
            t = 1.0
            while True:
                cand = [theta[i] + t * step[i] for i in range(k)]
                lp_c, g_c, h_c = _logpost_grad_hess(cand)
                if lp_c >= lp - 1e-12 or t < 1e-8:
                    break
                t *= 0.5
            moved = max(abs(cand[i] - theta[i]) for i in range(k))
            theta, lp, g, h = cand, lp_c, g_c, h_c
            if moved < tol:
                break

        cov = _inverse_spd(h)
        # Covariance of centered contrasts: C cov C with C = I - 11^T/k
        row_mean = [sum(cov[i]) / k for i in range(k)]
        tot_mean = sum(row_mean) / k
        mean_theta = sum(theta) / k  # ~0 at the exact MAP; removed explicitly for numerical hygiene
        for m in active_models:
            i = idx[m]
            var_c = cov[i][i] - 2.0 * row_mean[i] + tot_mean
            out[m] = PlayerRating(
                model_id=m,
                mu=mu_center + scale * (theta[i] - mean_theta),
                sigma=scale * math.sqrt(max(var_c, 0.0)),
                matches=match_counts.get(m, 0),
            )
        return out


def _cholesky(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][t] * low[j][t] for t in range(j))
            if i == j:
                low[i][j] = math.sqrt(max(s, 1e-300))
            else:
                low[i][j] = s / low[j][j]
    return low


def _chol_solve(low: list[list[float]], b: list[float]) -> list[float]:
    n = len(low)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(low[i][t] * y[t] for t in range(i))) / low[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(low[t][i] * x[t] for t in range(i + 1, n))) / low[i][i]
    return x


def _solve_spd(a: list[list[float]], b: list[float]) -> list[float]:
    return _chol_solve(_cholesky(a), b)


def _inverse_spd(a: list[list[float]]) -> list[list[float]]:
    low = _cholesky(a)
    n = len(a)
    cols = [_chol_solve(low, [1.0 if r == c else 0.0 for r in range(n)]) for c in range(n)]
    return [[cols[c][r] for c in range(n)] for r in range(n)]
