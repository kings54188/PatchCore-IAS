"""Unweighted macro aggregation shared by full-shot and few-shot summaries."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence


def macro_average(
    per_category: Mapping[str, Mapping[str, float]],
    metrics: Sequence[str],
    categories: Iterable[str],
) -> dict[str, float]:
    """Return the unweighted mean of each metric over ``categories``.

    Categories are never mixed at the sample level: each category contributes one
    value per metric, then the mean is taken. Missing categories or metrics are an
    error rather than silently skipped.
    """
    category_list = tuple(categories)
    if not category_list:
        raise ValueError("macro average requires at least one category")
    missing = [category for category in category_list if category not in per_category]
    if missing:
        raise ValueError(f"macro average missing categories: {missing}")
    result: dict[str, float] = {}
    for metric in metrics:
        values = []
        for category in category_list:
            if metric not in per_category[category]:
                raise ValueError(f"macro average missing {metric} for {category}")
            value = float(per_category[category][metric])
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"non-finite {metric} for {category}")
            values.append(value)
        result[metric] = sum(values) / len(values)
    return result
