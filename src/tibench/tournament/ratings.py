"""Zero-dependency Plackett-Luce (Weng-Lin / OpenSkill) multiplayer rating model for 4-6 player TI4-Bench."""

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
        max_iter: int = 80,
        tol: float = 1e-6,
        prior_strength: float = 0.05,
        mu_center: float = 25.0,
        scale: float = 4.0,
    ) -> dict[str, PlayerRating]:
        """Order-invariant Batch Plackett-Luce MLE via Hunter (2004) MM algorithm with weak prior regularization.

        Unlike sequential online updates, `fit_batch` yields 100% identical ratings regardless of match
        ordering and computes Fisher-information standard errors (`sigma`) for every model.
        """
        # Collect unique models and filter out pure self-play mirror matches
        filtered: list[list[tuple[str, int]]] = []
        match_counts: dict[str, int] = {}
        all_models: set[str] = set()
        for m in matches:
            uniq = {mid for mid, _ in m}
            all_models.update(uniq)
            for mid, _ in m:
                match_counts[mid] = match_counts.get(mid, 0) + 1
            if len(uniq) >= 2:
                filtered.append(sorted(m, key=lambda x: x[1]))

        if not all_models:
            return {}

        active_models = sorted({mid for m in filtered for mid, _ in m})
        inactive_models = sorted(all_models - set(active_models))
        out: dict[str, PlayerRating] = {}
        for m in inactive_models:
            out[m] = PlayerRating(
                model_id=m,
                mu=mu_center,
                sigma=25.0 / 3.0,
                matches=match_counts.get(m, 0),
            )
        if not active_models:
            return out

        # Positive strength parameters gamma_i (centered around 1.0) ONLY over active models
        gamma: dict[str, float] = {m: 1.0 for m in active_models}

        for _ in range(max_iter):
            wins_num: dict[str, float] = {m: prior_strength for m in active_models}
            denom_acc: dict[str, float] = {m: prior_strength for m in active_models}

            for m in filtered:
                ranks_ordered = sorted({r for _, r in m})
                for rk in ranks_ordered[:-1]:
                    at_rk = [mid for mid, r in m if r == rk]
                    remaining = [mid for mid, r in m if r >= rk]
                    rem_sum = sum(gamma[x] for x in remaining)
                    if rem_sum <= 1e-12:
                        continue
                    for w in at_rk:
                        wins_num[w] += 1.0 / len(at_rk)
                    for p in remaining:
                        denom_acc[p] += 1.0 / rem_sum

            max_diff = 0.0
            new_gamma: dict[str, float] = {}
            for m in active_models:
                new_gamma[m] = wins_num[m] / max(denom_acc[m], 1e-12)
            mean_log = sum(math.log(max(g, 1e-12)) for g in new_gamma.values()) / len(active_models)
            norm = math.exp(mean_log)
            for m in active_models:
                val = new_gamma[m] / norm
                max_diff = max(max_diff, abs(val - gamma[m]))
                gamma[m] = val
            if max_diff < tol:
                break

        # Compute diagonal Fisher information on log-strengths theta_m = log(gamma_m),
        # aggregating total weight per UNIQUE model so duplicate seats cannot inflate Fisher info!
        fisher: dict[str, float] = {m: prior_strength for m in active_models}
        for m in filtered:
            ranks_ordered = sorted({r for _, r in m})
            for rk in ranks_ordered[:-1]:
                remaining = [mid for mid, r in m if r >= rk]
                rem_sum = sum(gamma[x] for x in remaining)
                if rem_sum <= 1e-12:
                    continue
                weight_by_model: dict[str, float] = {}
                for p in remaining:
                    weight_by_model[p] = weight_by_model.get(p, 0.0) + gamma[p]
                # If only 1 unique model remains, Fisher info is strictly 0 (prob_m = 1 -> 1*(1-1)=0)
                for mid, w_m in weight_by_model.items():
                    prob_m = w_m / rem_sum
                    fisher[mid] += prob_m * (1.0 - prob_m)

        for m in active_models:
            theta = math.log(max(gamma[m], 1e-12))
            se_theta = 1.0 / math.sqrt(max(fisher[m], 1e-6))
            out[m] = PlayerRating(
                model_id=m,
                mu=mu_center + scale * theta,
                sigma=min(25.0 / 3.0, scale * se_theta),
                matches=match_counts.get(m, 0),
            )
        return out
