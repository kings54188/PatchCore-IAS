"""Strict summary of a complete, identity-checked 30-run few-shot matrix."""
from __future__ import annotations
import math
import statistics
import json
from .fewshot_manifest import CATEGORIES

METRICS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_30',
           'inference_mean_seconds', 'inference_p50_seconds', 'inference_p95_seconds',
           'model_mean_seconds', 'model_p50_seconds', 'model_p95_seconds',
           'end_to_end_mean_seconds', 'end_to_end_p50_seconds', 'end_to_end_p95_seconds',
           'bank_vectors', 'bank_bytes', 'weights_bytes', 'stored_bytes')


def summarize(records):
    by_key = {}
    for row in records:
        ident = row.get('identity', {})
        key = (ident.get('category'), ident.get('shot'), ident.get('reference_seed'))
        if key in by_key:
            raise ValueError(f'duplicate run: {key}')
        if (key[0] not in CATEGORIES or key[1] not in (1, 4) or key[2] not in (0, 1, 2)
            or ident.get('coreset_seed') != 0 or ident.get('domain') != 'd1'
            or ident.get('experiment') != 'fewshot' or row.get('status') != 'complete'):
            raise ValueError(f'invalid or incomplete run: {key}')
        metrics = row.get('metrics', {})
        for name in METRICS:
            value = metrics.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'missing or invalid {name} for {key}')
            if name in METRICS[:5] and value > 1:
                raise ValueError(f'invalid {name} for {key}')
            if name in ('bank_vectors', 'bank_bytes', 'weights_bytes', 'stored_bytes') and (value <= 0 or value != int(value)):
                raise ValueError(f'invalid {name} for {key}')
        for name in ('reference_manifest_sha256', 'bank_sha256', 'd1_sidecar_sha256'):
            value = ident.get(name)
            if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError(f'invalid {name} for {key}')
        by_key[key] = row
    matrix = {(c, shot, seed) for c in CATEGORIES for shot in (1, 4) for seed in (0, 1, 2)}
    if set(by_key) != matrix:
        raise ValueError(f'incomplete 30-run matrix: {sorted(matrix - set(by_key))}')
    common_keys = ('weights_sha256', 'frozen_manifest_sha256', 'model_config', 'code_commit', 'protocol_version')
    for field in common_keys:
        values = {json.dumps(row['identity'].get(field), sort_keys=True) for row in by_key.values()}
        if len(values) != 1 or values == {'null'}:
            raise ValueError(f'inconsistent or missing run identity: {field}')
    if len({row['identity']['reference_manifest_sha256'] for row in by_key.values()}) != 30:
        raise ValueError('reference manifest reused across groups')
    for c in CATEGORIES:
        if len({by_key[(c, shot, seed)]['identity']['d1_sidecar_sha256'] for shot in (1, 4) for seed in (0, 1, 2)}) != 1:
            raise ValueError(f'D1 view differs between runs: {c}')
    means = {}
    for c in CATEGORIES:
        means[c] = {}
        for shot in (1, 4):
            means[c][str(shot)] = {m: {'mean': statistics.mean(by_key[(c, shot, seed)]['metrics'][m] for seed in (0, 1, 2)),
                                        'seed_std_population': statistics.pstdev(by_key[(c, shot, seed)]['metrics'][m] for seed in (0, 1, 2))}
                                   for m in METRICS}
    macro = {}
    for shot in (1, 4):
        macro[str(shot)] = {}
        for label, cats in (('five_class', CATEGORIES), ('four_class_excluding_grid', tuple(c for c in CATEGORIES if c != 'grid'))):
            macro[str(shot)][label] = {m: statistics.mean(means[c][str(shot)][m]['mean'] for c in cats) for m in METRICS}
    delta = {c: {m: means[c]['4'][m]['mean'] - means[c]['1'][m]['mean'] for m in METRICS} for c in CATEGORIES}
    macro_delta = {label: {m: macro['4'][label][m] - macro['1'][label][m] for m in METRICS}
                   for label in ('five_class', 'four_class_excluding_grid')}
    return {'schema': 'fewshot-summary-v1', 'domain': 'd1', 'group_count': len(by_key),
            'per_group': [by_key[k] for k in sorted(by_key)], 'per_category': means,
            'macro': macro, 'delta_4_minus_1': delta, 'macro_delta_4_minus_1': macro_delta,
            'ranking_note': 'grid image AUROC is disclosure only; use four-class results for model comparison'}
