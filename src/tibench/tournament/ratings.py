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
                if rq == ri:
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
