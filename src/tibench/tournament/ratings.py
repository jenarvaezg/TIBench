"""Zero-dependency Plackett-Luce ratings for TI4-Bench: exact-MAP batch fit (Gaussian prior) + Laplace covariance."""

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
    """Container for batch Plackett-Luce ratings (see :meth:`fit` / :meth:`fit_batch`).

    The ratings are an order-invariant exact-MAP fit (damped Newton) of a Plackett-Luce model with an
    independent Gaussian prior on each log-strength; uncertainty is the Laplace approximation (inverse of
    the negative Hessian at the MAP). There is no online/sequential updater.
    """

    def __init__(self, mu: float = 25.0, sigma: float = 25.0 / 3.0) -> None:
        self.default_mu = mu
        self.default_sigma = sigma
        self.ratings: dict[str, PlayerRating] = {}

    def get_rating(self, model_id: str) -> PlayerRating:
        if model_id not in self.ratings:
            self.ratings[model_id] = PlayerRating(model_id=model_id, mu=self.default_mu, sigma=self.default_sigma)
        return self.ratings[model_id]

    def leaderboard(self) -> list[PlayerRating]:
        return sorted(self.ratings.values(), key=lambda r: (r.ordinal, r.mu), reverse=True)

    @classmethod
    def fit_batch(cls, matches: list[list[tuple[str, int]]], **kwargs: float) -> dict[str, PlayerRating]:
        """Ratings of :meth:`fit` (kept for callers that do not need the covariance)."""
        return cls.fit(matches, **kwargs).ratings  # type: ignore[arg-type]

    @classmethod
    def fit(
        cls,
        matches: list[list[tuple[str, int]]],
        *,
        max_iter: int = 100,
        tol: float = 1e-10,
        prior_strength: float = 0.05,
        mu_center: float = 25.0,
        scale: float = 4.0,
    ) -> BatchFit:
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
        no signal and get the unrated default ``(mu_center, 25/3)`` (and are not in ``BatchFit.models``).

        Same-model seats: when a model holds several seats of one match (fewer models than seats), every
        seat is a separate entry of the ranking that shares the model's single strength ``theta_m``; it
        appears in each stage's risk set once per seat (multiplicity), and a stage won by one of its seats
        credits the model. Pure self-play matches (one distinct model) are dropped.

        Returns a :class:`BatchFit` with the ratings plus the full posterior covariance of ``theta`` (used for
        pairwise ``P(A > B)`` and statistical-tie tiers).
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
            return BatchFit(ratings={}, models=[], theta=[], cov=[], scale=scale)

        active_models = sorted({mid for m in filtered for mid, _ in m})
        out: dict[str, PlayerRating] = {}
        for m in sorted(all_models - set(active_models)):
            out[m] = PlayerRating(model_id=m, mu=mu_center, sigma=25.0 / 3.0, matches=match_counts.get(m, 0))
        if not active_models:
            return BatchFit(ratings=out, models=[], theta=[], cov=[], scale=scale)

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
        return BatchFit(
            ratings=out, models=list(active_models), theta=[t - mean_theta for t in theta], cov=cov, scale=scale
        )


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# P(A > B) at or above this value separates A from B; otherwise they are a statistical tie.
SEPARATION_PROBABILITY = 0.95


@dataclass
class BatchFit:
    """Result of :meth:`PlackettLuceModel.fit`: ratings + MAP log-strengths + posterior covariance."""

    ratings: dict[str, PlayerRating]
    models: list[str]  # rated models (appear in >= 1 match with another model), index order of theta/cov
    theta: list[float]  # mean-zero MAP log-strengths
    cov: list[list[float]]  # Laplace posterior covariance of theta (inverse negative Hessian)
    scale: float = 4.0

    def is_rated(self, model: str) -> bool:
        return model in self.models

    def prob_better(self, a: str, b: str) -> float | None:
        """Posterior ``P(theta_a > theta_b)`` under the Laplace approximation; ``None`` if either is unrated."""
        if a not in self.models or b not in self.models:
            return None
        i, j = self.models.index(a), self.models.index(b)
        if i == j:
            return 0.5
        d = self.theta[i] - self.theta[j]
        var = self.cov[i][i] + self.cov[j][j] - 2.0 * self.cov[i][j]
        if var <= 1e-15:
            return 1.0 if d > 0 else (0.0 if d < 0 else 0.5)
        return _norm_cdf(d / math.sqrt(var))

    def pairwise(self, order: list[str] | None = None) -> dict[str, dict[str, float]]:
        """``{a: {b: P(a > b)}}`` over rated models (in ``order`` if given)."""
        ms = [m for m in (order or self.models) if m in self.models]
        return {a: {b: round(self.prob_better(a, b) or 0.0, 4) for b in ms if b != a} for a in ms}

    def tiers(self, order: list[str], threshold: float = SEPARATION_PROBABILITY) -> dict[str, int]:
        """Statistical-tie tiers (1 = best) for rated models listed in rank ``order``.

        Walking down the ranking, a model joins the current tier unless ``P(tier leader > model) >=
        threshold``, in which case it opens a new tier (and becomes its leader). Models in the same tier
        are not separable at that confidence and should be read as tied.
        """
        out: dict[str, int] = {}
        leader: str | None = None
        tier = 0
        for m in order:
            if m not in self.models:
                continue
            if leader is None or (self.prob_better(leader, m) or 0.0) >= threshold:
                tier += 1
                leader = m
            out[m] = tier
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
