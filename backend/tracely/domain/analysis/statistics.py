"""Deterministic cross-metric statistics for meta-analysis.

Pure functions over a `{metric -> {conversation_id -> value}}` matrix (one aggregated numeric
value per metric per conversation). No LLM, no I/O — so the correlations and outliers a run
reports are stable and reproducible regardless of the prose the model writes around them.

Spearman is implemented on tie-averaged ranks (rank → Pearson) so we don't take a scipy
dependency just for `spearmanr`. We deliberately report the sample size `n` instead of a p-value:
a real p-value needs the Student-t CDF, and shipping an approximate one would be worse than
honestly reporting how many shared points the coefficient rests on.
"""

from __future__ import annotations

import math

import numpy as np

# Minimums (mirror the source spec): a correlation needs at least this many shared conversations;
# an outlier metric needs at least this many values to have a meaningful mean/spread. The outlier
# floor is a formality: with the population std, |z| ≤ (n−1)/√n, so nothing clears `OUTLIER_Z` = 2.0
# until n ≥ 6 (n=5 caps at 1.79).
MIN_CORR_POINTS = 3
MIN_OUTLIER_POINTS = 2
# |z| above this flags an outlier; the high/medium cutoffs grade its severity.
OUTLIER_Z = 2.0
SEVERITY_HIGH_Z = 3.0
SEVERITY_MED_Z = 2.5

Matrix = dict[str, dict[str, float]]


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Tie-averaged ranks (like scipy.stats.rankdata, 'average' method)."""
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty(len(a), dtype=np.intp)
    inv[sorter] = np.arange(len(a), dtype=np.intp)
    a_sorted = a[sorter]
    obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
    dense = obs.cumsum()[inv]
    counts = np.r_[np.nonzero(obs)[0], len(a)]
    return 0.5 * (counts[dense] + counts[dense - 1] + 1)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    denom = math.sqrt(float((xc * xc).sum()) * float((yc * yc).sum()))
    return float((xc * yc).sum() / denom) if denom else 0.0


def _spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation = Pearson on the tie-averaged ranks. 0 when either side is
    constant (no spread → correlation undefined; reported as 0, not NaN)."""
    rx = _rankdata(np.asarray(x, dtype=float))
    ry = _rankdata(np.asarray(y, dtype=float))
    return _pearson(rx, ry)


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _finite_entries(conv_vals: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for conv, raw in conv_vals.items():
        val = _finite_float(raw)
        if val is not None:
            out[conv] = val
    return out


def spearman_correlations(matrix: Matrix) -> list[dict]:
    """Every metric pair sharing ≥ `MIN_CORR_POINTS` conversations, as
    `{metric_a, metric_b, coefficient, n}`, sorted by |coefficient| descending. Constant-valued
    pairs are dropped (coefficient 0 carries no signal)."""
    cleaned = {metric: _finite_entries(conv_vals) for metric, conv_vals in matrix.items()}
    metrics = sorted(cleaned)
    out: list[dict] = []
    for i in range(len(metrics)):
        for j in range(i + 1, len(metrics)):
            ma, mb = metrics[i], metrics[j]
            shared = sorted(set(cleaned[ma]) & set(cleaned[mb]))
            if len(shared) < MIN_CORR_POINTS:
                continue
            xs = [cleaned[ma][c] for c in shared]
            ys = [cleaned[mb][c] for c in shared]
            if len(set(xs)) < 2 or len(set(ys)) < 2:
                continue  # one side constant → undefined correlation
            coef = _spearman(xs, ys)
            out.append(
                {
                    "metric_a": ma,
                    "metric_b": mb,
                    "coefficient": round(coef, 3),
                    "p_value": None,
                    "n": len(shared),
                }
            )
    out.sort(key=lambda c: abs(c["coefficient"]), reverse=True)
    return out


def _severity(z: float) -> str:
    az = abs(z)
    if az >= SEVERITY_HIGH_Z:
        return "high"
    if az >= SEVERITY_MED_Z:
        return "medium"
    return "low"


def zscore_outliers(matrix: Matrix) -> list[dict]:
    """Conversations that are statistical outliers on one or more metrics (|z| > `OUTLIER_Z`).

    Per metric, z = (value − mean) / std over its conversations (needs ≥ `MIN_OUTLIER_POINTS`
    values and non-zero spread). Results are grouped by conversation:
    `{conversation_id, metrics_affected, z_scores, severity, reason}` — severity is graded off the
    largest |z| the conversation hit, sorted most-extreme first."""
    by_conv: dict[str, dict[str, float]] = {}
    for metric, conv_vals in matrix.items():
        clean = _finite_entries(conv_vals)
        if len(clean) < MIN_OUTLIER_POINTS:
            continue
        arr = np.asarray(list(clean.values()), dtype=float)
        if float(arr.min()) == float(arr.max()):
            continue
        mean = float(arr.mean())
        std = float(arr.std())
        if not math.isfinite(std) or std == 0.0:
            continue
        for conv, v in clean.items():
            z = (v - mean) / std
            if abs(z) > OUTLIER_Z:
                by_conv.setdefault(conv, {})[metric] = round(z, 2)

    outliers: list[dict] = []
    for conv, zmap in by_conv.items():
        worst = max(zmap.values(), key=abs)
        metrics_affected = sorted(zmap)
        direction = "above" if worst > 0 else "below"
        outliers.append(
            {
                "conversation_id": conv,
                "metrics_affected": metrics_affected,
                "z_scores": zmap,
                "severity": _severity(worst),
                "reason": (
                    f"{direction}-average on {', '.join(metrics_affected)} "
                    f"(max |z|={abs(worst):.1f})"
                ),
            }
        )
    outliers.sort(key=lambda o: max(abs(z) for z in o["z_scores"].values()), reverse=True)
    return outliers


def build_matrix(rows: list[dict]) -> Matrix:
    """Collapse flat score rows into the per-metric, per-conversation numeric matrix.

    `rows` are `{conversation_id, metric_name, value, ...}` (value may be None for text-only
    scores — skipped). Multiple values for the same (metric, conversation) — e.g. a step metric
    over many spans, or a turn metric over many turns — are averaged into one point.
    """
    buckets: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        f = _finite_float(r.get("value"))
        conv = r.get("conversation_id")
        metric = r.get("metric_name")
        if (
            f is None
            or not isinstance(conv, str)
            or not conv.strip()
            or not isinstance(metric, str)
            or not metric.strip()
        ):
            continue
        buckets.setdefault(metric, {}).setdefault(conv, []).append(f)
    return {
        metric: {conv: sum(vs) / len(vs) for conv, vs in conv_vals.items()}
        for metric, conv_vals in buckets.items()
    }


def metric_stats(matrix: Matrix) -> list[dict]:
    """Per-metric snapshot `{metric, n, mean, std, min, max}`, sorted by name — stored on every
    analysis so the next run can report how each metric MOVED (`mean_shifts`)."""
    out: list[dict] = []
    for metric in sorted(matrix):
        clean = _finite_entries(matrix[metric])
        if not clean:
            continue
        arr = np.asarray(list(clean.values()), dtype=float)
        lo = float(arr.min())
        hi = float(arr.max())
        std = 0.0 if lo == hi else float(arr.std())
        out.append(
            {
                "metric": metric,
                "n": int(len(arr)),
                "mean": round(float(arr.mean()), 4),
                "std": round(std, 4),
                "min": round(lo, 4),
                "max": round(hi, 4),
            }
        )
    return out


def mean_shifts(current: list[dict], previous: list[dict] | None) -> list[dict]:
    """How each metric's mean moved since the previous analysis: `{metric, prev_mean, mean,
    delta, n, prev_n}` for metrics present in BOTH snapshots, sorted by |delta| descending.
    A metric that appeared or disappeared is not a shift — it simply isn't listed."""
    prev: dict[str, tuple[float, int]] = {}
    for s in previous or []:
        if not isinstance(s, dict):
            continue
        metric = s.get("metric")
        prev_mean = _finite_float(s.get("mean"))
        prev_n = s.get("n")
        if (
            not isinstance(metric, str)
            or not metric
            or prev_mean is None
            or isinstance(prev_n, bool)
            or not isinstance(prev_n, int)
        ):
            continue
        prev[metric] = (prev_mean, prev_n)
    shifts: list[dict] = []
    for cur in current:
        if not isinstance(cur, dict):
            continue
        metric = cur.get("metric")
        cur_mean = _finite_float(cur.get("mean"))
        cur_n = cur.get("n")
        if (
            not isinstance(metric, str)
            or metric not in prev
            or cur_mean is None
            or isinstance(cur_n, bool)
            or not isinstance(cur_n, int)
        ):
            continue
        prev_mean, prev_n = prev[metric]
        shifts.append(
            {
                "metric": metric,
                "prev_mean": prev_mean,
                "mean": cur_mean,
                "delta": round(cur_mean - prev_mean, 4),
                "n": cur_n,
                "prev_n": prev_n,
            }
        )
    shifts.sort(key=lambda x: abs(x["delta"]), reverse=True)
    return shifts
