"""Bootstrap confidence intervals and paired configuration comparison."""
from __future__ import annotations

import random
from statistics import mean, median
from typing import Any

from .models import AuditError


def bootstrap_ci(values: list[float], *, n_resamples: int = 1000, seed: int = 42,
                 confidence: float = 0.95) -> dict[str, float]:
    """Percentile bootstrap CI for the mean; deterministic for a fixed seed."""
    if not values:
        raise AuditError("bootstrap requires at least one value")
    if n_resamples <= 0:
        raise AuditError(f"n_resamples must be > 0, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise AuditError(f"confidence must be in (0, 1), got {confidence}")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(n_resamples))
    alpha = (1.0 - confidence) / 2.0
    lo = means[min(n_resamples - 1, int(alpha * n_resamples))]
    hi = means[min(n_resamples - 1, int((1.0 - alpha) * n_resamples))]
    return {"mean": mean(values), "ci_low": lo, "ci_high": hi,
            "confidence": confidence, "n": float(n)}


def bootstrap_report(per_query: dict[str, dict[str, float]], *,
                     n_resamples: int = 1000, seed: int = 42) -> dict[str, dict[str, float]]:
    if not per_query:
        raise AuditError("no per-query scores to bootstrap")
    names = list(next(iter(per_query.values())).keys())
    return {name: bootstrap_ci([pq[name] for pq in per_query.values()],
                                n_resamples=n_resamples, seed=seed)
            for name in names}


def paired_compare(scores_a: dict[str, float], scores_b: dict[str, float], *,
                   epsilon: float = 1e-12, n_resamples: int = 1000,
                   seed: int = 42) -> dict[str, Any]:
    """Compare two configurations on the same queries (B minus A)."""
    common = sorted(set(scores_a) & set(scores_b))
    if not common:
        raise AuditError("paired comparison needs at least one shared query")
    diffs = {qid: scores_b[qid] - scores_a[qid] for qid in common}
    wins = sum(1 for d in diffs.values() if d > epsilon)
    losses = sum(1 for d in diffs.values() if d < -epsilon)
    ties = len(common) - wins - losses
    ci = bootstrap_ci(list(diffs.values()), n_resamples=n_resamples, seed=seed)
    return {
        "num_queries": len(common), "wins": wins, "losses": losses, "ties": ties,
        "mean_a": mean(scores_a[q] for q in common),
        "mean_b": mean(scores_b[q] for q in common),
        "mean_diff": mean(diffs.values()), "median_diff": median(diffs.values()),
        "diff_ci_low": ci["ci_low"], "diff_ci_high": ci["ci_high"],
        "per_query_diff": diffs,
    }
