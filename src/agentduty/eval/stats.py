"""Exact Non-Parametric Statistical Analysis Engine (`agentduty.eval.stats`).

Provides exact, dependency-free implementations of:
  - `wilson_ci(k, n, z=1.95996)`: Wilson score 95% confidence interval for proportions
  - `mcnemar_exact(a_correct, b_correct)`: Exact two-sided binomial McNemar test + odds ratio
  - `cliffs_delta(x, y)` & `vargha_delaney_a12(x, y)`: Non-parametric effect sizes
  - `wilcoxon_signed_rank(x, y)`: Paired Wilcoxon signed-rank test (exact/normal w/ tie correction)
  - `holm_bonferroni(p_values)`: Step-down family-wise error rate (FWER) adjustment
  - `cohens_kappa(labels_a, labels_b)`: Inter-rater agreement
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for binomial proportion `successes / total`."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired boolean outcomes."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("Paired sequences must have identical length")
    b_only_a = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and not b)
    c_only_b = sum(1 for a, b in zip(outcomes_a, outcomes_b) if (not a) and b)
    n_disc = b_only_a + c_only_b
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_only_a, c_only_b)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2**n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "a_only_true": b_only_a,
        "b_only_true": c_only_b,
        "discordant_pairs": n_disc,
        "p_value_two_sided": float(p_val),
        "odds_ratio": round(b_only_a / c_only_b, 6) if c_only_b > 0 else (None if b_only_a > 0 else 1.0),
        "odds_ratio_unbounded": bool(c_only_b == 0 and b_only_a > 0),
        "significant_at_0_05": p_val <= 0.05,
    }


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> tuple[float, str]:
    """Compute Cliff's delta in [-1, 1] and Romano et al. magnitude label."""
    if not x or not y:
        return (0.0, "negligible")
    gt = sum(1 for xi in x for yj in y if xi > yj)
    lt = sum(1 for xi in x for yj in y if xi < yj)
    delta = (gt - lt) / (len(x) * len(y))
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return (round(delta, 4), mag)


def vargha_delaney_a12(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Vargha-Delaney A12 stochastic superiority statistic in [0, 1]."""
    if not x or not y:
        return 0.5
    gt = sum(1.0 for xi in x for yj in y if xi > yj)
    eq = sum(0.5 for xi in x for yj in y if xi == yj)
    return round((gt + eq) / (len(x) * len(y)), 4)


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test with tie correction."""
    if len(x) != len(y):
        raise ValueError("Paired samples must have equal length")
    diffs = [xi - yi for xi, yi in zip(x, y) if xi != yi]
    n = len(diffs)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "p_value": 1.0}

    abs_diffs = sorted((abs(d), d) for d in diffs)
    ranks: list[tuple[float, float]] = []
    i = 0
    while i < n:
        j = i
        while j < n and abs_diffs[j][0] == abs_diffs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks.append((avg_rank, abs_diffs[k][1]))
        i = j

    w_plus = sum(r for r, d in ranks if d > 0)
    w_minus = sum(r for r, d in ranks if d < 0)
    w_stat = min(w_plus, w_minus)

    if n <= 15:
        # Exact enumeration over 2^n sign assignments
        rank_vals = [r for r, _ in ranks]
        le_count = 0
        for mask in range(1 << n):
            s = sum(rank_vals[bit] for bit in range(n) if (mask >> bit) & 1)
            if s <= w_stat + 1e-9:
                le_count += 1
        p_val = min(1.0, 2.0 * le_count / (1 << n))
    else:
        mean_w = n * (n + 1) / 4.0
        # Tie adjustment
        from collections import Counter

        tie_counts = Counter(abs(d) for d in diffs)
        tie_term = sum(t * (t * t - 1) for t in tie_counts.values() if t > 1) / 48.0
        var_w = max(1e-9, n * (n + 1) * (2 * n + 1) / 24.0 - tie_term)
        z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
        p_val = min(1.0, math.erfc(max(0.0, z) / math.sqrt(2.0)))

    return {
        "n_nonzero": n,
        "w_plus": round(w_plus, 3),
        "w_minus": round(w_minus, 3),
        "p_value": round(p_val, 8),
    }


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni step-down multiple comparison adjustment."""
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, dict[str, Any]] = {}
    prev_adj = 0.0
    reject_still_allowed = True
    for idx, (name, raw_p) in enumerate(ordered):
        adj_p = min(1.0, max(prev_adj, raw_p * (m - idx)))
        prev_adj = adj_p
        if adj_p > alpha:
            reject_still_allowed = False
        adjusted[name] = {
            "raw_p": float(raw_p),
            "adjusted_p": float(adj_p),
            "reject_null": reject_still_allowed,
        }
    return adjusted


def cluster_bootstrap_ci(
    clusters: dict[str, list[bool]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Non-parametric repository-cluster bootstrap 95% CI accounting for intra-repo correlation."""
    import random as _rnd

    keys = sorted(clusters.keys())
    if not keys:
        return {"n_clusters": 0, "ci_95": [0.0, 0.0]}
    rng = _rnd.Random(seed)
    m = len(keys)
    samples: list[float] = []
    for _ in range(n_boot):
        drawn = [keys[rng.randrange(m)] for _ in range(m)]
        hits = sum(sum(1 for v in clusters[k] if v) for k in drawn)
        tot = sum(len(clusters[k]) for k in drawn)
        if tot > 0:
            samples.append(hits / tot)
    if not samples:
        return {"n_clusters": m, "ci_95": [0.0, 0.0]}
    samples.sort()
    lo = samples[max(0, int(0.025 * len(samples)))]
    hi = samples[min(len(samples) - 1, int(0.975 * len(samples)))]
    return {"n_clusters": m, "ci_95": [round(lo, 6), round(hi, 6)]}


def cohens_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """Compute Cohen's kappa inter-rater agreement statistic."""
    if len(rater_a) != len(rater_b) or not rater_a:
        return 0.0
    n = len(rater_a)
    po = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n
    cats = set(rater_a) | set(rater_b)
    pe = sum(
        (sum(1 for a in rater_a if a == c) / n) * (sum(1 for b in rater_b if b == c) / n)
        for c in cats
    )
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)
