"""Capture official PatchCore score stages with explicit crop coordinates."""
import json
from pathlib import Path, PurePosixPath

import numpy as np
import torch
import torch.nn.functional as F


def geometry(width, height, resize=256, crop=224):
    if min(width, height) <= 0 or resize < crop:
        raise ValueError('invalid image dimensions')
    if width <= height:
        rw, rh = resize, int(resize * height / width)
    else:
        rh, rw = resize, int(resize * width / height)
    left, top = int(round((rw-crop)/2.0)), int(round((rh-crop)/2.0))
    return {'original_wh': [width, height], 'resize_short_edge': resize,
            'resized_wh': [rw, rh], 'crop_xywh': [left, top, crop, crop],
            'coordinate_convention': 'pixel centers: original=(crop_coordinate+offset+0.5)*original/resized-0.5',
            'outside_crop': 'unobserved; no score assigned', 'image_resize': 'torchvision Resize bilinear antialias',
            'ground_truth_resize': 'nearest; same resize and crop geometry'}


def predict_stages(model, image):
    """One-image equivalent of upstream _predict, retaining all k FAISS distances."""
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError('exactly one input image required')
    image = image.to(torch.float).to(model.device)
    model.forward_modules.eval()
    with torch.no_grad():
        features, shapes = model._embed(image, provide_patch_shapes=True)
        scores, distances, indices = model.anomaly_scorer.predict([np.asarray(features)])
        h, w = shapes[0]
        distances, indices = np.asarray(distances), np.asarray(indices)
        scores = np.asarray(scores)
        k = model.anomaly_scorer.n_nearest_neighbours
        if distances.shape != (h*w, k) or indices.shape != (h*w, k) or scores.size != h*w:
            raise ValueError('patch grid / distance dimensions disagree')
        grid = scores.reshape(h, w)
        unsmoothed = F.interpolate(torch.as_tensor(grid)[None, None].float(),
                                   size=model.input_shape[-2:], mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        smoothed = np.asarray(model.anomaly_segmentor.convert_to_segmentation(grid[None])[0])
        values = [distances, grid, unsmoothed, smoothed]
        if (indices < 0).any() or any(not np.isfinite(a).all() for a in values) or not np.allclose(grid.ravel(), distances.mean(axis=1)):
            raise ValueError('nonfinite or inconsistent distances')
        return {'neighbor_distances': distances.reshape(h, w, k), 'neighbor_indices': indices.reshape(h, w, k),
                'patch_scores': grid, 'upsampled': unsmoothed, 'smoothed': smoothed,
                'image_score': float(grid.max())}


def write_export(out, image_id, original_wh, stages, provenance, authorized_rows):
    """Write new directory only. IDs are relative MVTec paths and metadata is mandatory."""
    ident = PurePosixPath(image_id)
    if ident.is_absolute() or '..' in ident.parts or len(ident.parts) != 3 or ident.parts[0] not in ('train', 'test'):
        raise ValueError('invalid image ID')
    required = {'reference_id', 'reference_sha256', 'image_sha256', 'weights_sha256', 'model_config', 'memory_bank_size', 'upstream_commit'}
    if not required <= provenance.keys() or int(provenance['memory_bank_size']) <= 0:
        raise ValueError('missing provenance')
    for key in ('reference_sha256', 'image_sha256', 'weights_sha256'):
        value = provenance[key]
        if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('invalid SHA256')
    authorized = {r['image']: r for r in authorized_rows}
    if len(authorized) != len(authorized_rows) or str(ident) not in authorized:
        raise ValueError('image ID not in verified manifest view')
    ref = authorized.get(provenance['reference_id'])
    if ref is None or ref['split'] != 'train' or ref['image_sha256'] != provenance['reference_sha256']:
        raise ValueError('reference not in verified manifest view')
    if authorized[str(ident)]['image_sha256'] != provenance['image_sha256']:
        raise ValueError('image digest does not match manifest view')
    g = geometry(*original_wh)
    grid = np.asarray(stages['patch_scores'])
    d = np.asarray(stages['neighbor_distances'])
    if grid.ndim != 2 or d.ndim != 3 or d.shape[:2] != grid.shape or np.asarray(stages['neighbor_indices']).shape != d.shape:
        raise ValueError('invalid patch grid')
    if int(provenance['model_config'].get('k', 0)) != d.shape[2] or int(provenance['memory_bank_size']) < d.shape[2] or (np.asarray(stages['neighbor_indices']) < 0).any():
        raise ValueError('invalid neighbor count or indices')
    if np.asarray(stages['upsampled']).shape != (224, 224) or np.asarray(stages['smoothed']).shape != (224, 224):
        raise ValueError('invalid crop map shape')
    if any(not np.isfinite(np.asarray(stages[name])).all() for name in ('neighbor_distances', 'patch_scores', 'upsampled', 'smoothed')) or not np.allclose(grid, d.mean(axis=2)):
        raise ValueError('nonfinite or inconsistent patch scores')
    if not np.isclose(stages['image_score'], np.max(grid)):
        raise ValueError('image score mismatch')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    arrays = ('neighbor_distances', 'neighbor_indices', 'patch_scores', 'upsampled', 'smoothed')
    for name in arrays:
        np.save(out / (name + '.npy'), np.asarray(stages[name]), allow_pickle=False)
    h, w = grid.shape
    rw, rh = g['resized_wh']
    left, top, crop_w, crop_h = g['crop_xywh']
    xs = [((j + 0.5) * crop_w / w + left) * original_wh[0] / rw - 0.5 for j in range(w)]
    ys = [((i + 0.5) * crop_h / h + top) * original_wh[1] / rh - 0.5 for i in range(h)]
    meta = {'schema': 'patchcore-export-v1', 'id': str(ident), 'image_score': stages['image_score'],
            'image_score_definition': 'maximum over mean-k patch scores',
            'patch_score_definition': 'mean of k FAISS squared L2 distances',
            'grid_hw': [h, w], 'grid_centers_original_x': xs, 'grid_centers_original_y': ys, 'grid_mapping': 'bilinear align_corners=false from patch grid to 224 crop; not receptive-field bounds',
            'map_coordinates': 'resize-center-crop coordinates; outside crop unobserved',
            'smoothing': 'scipy gaussian_filter sigma=4, reflect',
            'geometry': g, 'provenance': provenance,
            'files': {name: name + '.npy' for name in arrays}}
    (out / 'metadata.json').write_text(json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + '\n')
    prediction = [{'id': str(ident), 'score': stages['image_score'], 'map': 'smoothed.npy',
                   'geometry': 'center_crop_224', 'transform': g}]
    (out / 'prediction.json').write_text(json.dumps(prediction, sort_keys=True, indent=2, allow_nan=False) + '\n')
    return meta
