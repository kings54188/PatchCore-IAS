"""Explicit budget gate for complete EfficientAD training arms.

Use measured elapsed wall time for a 200-iteration smoke after synchronization.
Predictions are estimates, not guarantees; no training is started here.
"""
from __future__ import annotations
import math
from collections.abc import Mapping, Sequence


def choose_complete_categories(smoke_seconds: Mapping[str, float], categories: Sequence[str],
                               remaining_seconds: float, reserve_seconds: float,
                               *, smoke_iterations: int = 200, target_iterations: int = 70000,
                               safety_factor: float = 1.25) -> dict:
    if smoke_iterations != 200 or target_iterations != 70000:
        raise ValueError('protocol requires 200 smoke iterations and 70000 full iterations')
    if not categories or len(set(categories)) != len(categories):
        raise ValueError('categories must be nonempty and unique')
    if (not math.isfinite(remaining_seconds) or not math.isfinite(reserve_seconds)
        or remaining_seconds <= 0 or reserve_seconds < 0 or reserve_seconds > remaining_seconds
        or not math.isfinite(safety_factor) or safety_factor < 1):
        raise ValueError('invalid budget or safety factor')
    available = remaining_seconds - reserve_seconds
    selected, omitted, estimates = [], [], {}
    # Keep caller's predeclared category order; never sort by smoke outcome.
    for category in categories:
        seconds = smoke_seconds.get(category)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            omitted.append({'category': category, 'reason': 'missing or invalid 200-iteration measurement'})
            continue
        estimate = seconds * target_iterations / smoke_iterations * safety_factor
        if not math.isfinite(estimate): raise ValueError('estimated duration overflow')
        estimates[category] = estimate
        if estimate <= available:
            selected.append(category); available -= estimate
        else:
            omitted.append({'category': category, 'reason': 'full 70000-iteration arm exceeds remaining budget'})
    return {'selected_full_arms': selected, 'not_scheduled': omitted,
            'estimated_seconds_by_category': estimates, 'unallocated_seconds': available,
            'reserve_seconds': reserve_seconds, 'safety_factor': safety_factor,
            'smoke_iterations': smoke_iterations, 'target_iterations': target_iterations,
            'note': 'estimates require live remeasurement; never shorten or relabel the protocol'}


def plan_joint_budget(tasks, remaining_seconds: float, reserve_seconds: float, *, safety_factor: float = 1.25) -> dict:
    """Schedule a joint multi-model list without inventing unknown durations.

    ``tasks`` items require ``id``, ``priority`` (P0..P9), ``estimate_seconds``
    (positive number or None), ``evidence`` (measured / cpu_upper_bound /
    literature / unknown) and ``assets_ready`` (bool).  Missing or unknown
    estimates and missing assets are omitted with an explicit reason.
    """
    if (not math.isfinite(remaining_seconds) or not math.isfinite(reserve_seconds)
            or remaining_seconds <= 0 or reserve_seconds < 0 or reserve_seconds > remaining_seconds
            or not math.isfinite(safety_factor) or safety_factor < 1):
        raise ValueError('invalid budget or safety factor')
    if not tasks:
        raise ValueError('at least one task required')
    ids = [task.get('id') for task in tasks]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError('task ids must be nonempty and unique')
    available = remaining_seconds - reserve_seconds
    scheduled, omitted = [], []
    for task in sorted(tasks, key=lambda item: (str(item.get('priority', 'P9')), ids.index(item['id']))):
        ident = task['id']
        estimate = task.get('estimate_seconds')
        evidence = task.get('evidence', 'unknown')
        if task.get('assets_ready') is not True:
            omitted.append({'id': ident, 'reason': 'required assets or authorization are not ready',
                            'missing': list(task.get('missing', []))})
            continue
        if evidence not in ('measured', 'cpu_upper_bound', 'literature', 'unknown'):
            raise ValueError(f'invalid evidence for {ident}')
        if evidence == 'unknown' or isinstance(estimate, bool) or not isinstance(estimate, (int, float)) \
                or not math.isfinite(estimate) or estimate <= 0:
            omitted.append({'id': ident, 'reason': 'no finite measured or bounded estimate'})
            continue
        cost = float(estimate) * safety_factor
        if cost <= available:
            scheduled.append({'id': ident, 'priority': task.get('priority'), 'estimate_seconds': float(estimate),
                              'safety_factor': safety_factor, 'reserved_seconds': cost,
                              'evidence': evidence, 'note': task.get('note', '')})
            available -= cost
        else:
            omitted.append({'id': ident, 'reason': 'estimate exceeds remaining budget',
                            'estimate_seconds': cost})
    return {'scheduled': scheduled, 'not_scheduled': omitted, 'unallocated_seconds': available,
            'remaining_seconds': remaining_seconds, 'reserve_seconds': reserve_seconds,
            'safety_factor': safety_factor,
            'note': 'Unknown durations are never guessed; run a smoke and remeasure before scheduling them.'}


__all__ = ['choose_complete_categories', 'plan_joint_budget']
