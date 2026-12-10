"""Automated tests for V2 closed-loop system upgrades (dual mode, thresholds, batch, CSV, WAL, delete, ONNX)."""
from __future__ import annotations

import csv
import io
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

REPRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPRO / 'src'))
sys.path.insert(0, str(REPRO))

from system import app as service
from adrepro import system_inference


class DualFakePredictor:
    def __init__(self, category, *, backend=None):
        self.category = category
        self.backend = backend or 'onnx'
        self.bank_sha256 = 'a' * 64

    def predict(self, image):
        # Score depends on image mean red pixel so batch ordering tests are deterministic.
        val = float(np.asarray(image, dtype=np.float32)[:, :, 0].mean() / 50.0) + 1.0
        return image.resize((224, 224)), {'image_score': val, 'smoothed': np.full((224, 224), val, dtype=np.float32)}

    def predict_four_window(self, image):
        val = float(np.asarray(image, dtype=np.float32)[:, :, 0].mean() / 40.0) + 2.0
        canvas = image.resize((256, 256))
        return canvas, {'image_score': val, 'smoothed': np.full((256, 256), val, dtype=np.float32)}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(service, 'FILES', tmp_path / 'files')
    monkeypatch.setattr(service, 'DB', tmp_path / 'history.sqlite3')
    monkeypatch.setattr(service, 'FullShotPredictor', DualFakePredictor)
    monkeypatch.setattr(service, 'artifacts_present', lambda _: True)
    with TestClient(service.app) as instance:
        yield instance


def make_png(color=(100, 100, 100), size=(256, 256)) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', size, color).save(buf, format='PNG')
    return buf.getvalue()


def test_dual_mode_physical_protocol_and_256_canvas(client):
    r_std = client.post(
        '/api/detect',
        data={'category': 'grid', 'mode': 'center224'},
        files={'image': ('std.png', make_png((50, 50, 50)), 'image/png')},
    )
    assert r_std.status_code == 200
    rec_std = r_std.json()
    assert rec_std['protocol'] == 'center224'
    with Image.open(io.BytesIO(client.get(rec_std['crop_url']).content)) as im:
        assert im.size == (224, 224)
    with Image.open(io.BytesIO(client.get(rec_std['overlay_url']).content)) as im:
        assert im.size == (224, 224)

    r_fw = client.post(
        '/api/detect',
        data={'category': 'grid', 'mode': 'four_window_agg2'},
        files={'image': ('fw.png', make_png((50, 50, 50)), 'image/png')},
    )
    assert r_fw.status_code == 200
    rec_fw = r_fw.json()
    assert rec_fw['protocol'] == 'four_window_agg2'
    with Image.open(io.BytesIO(client.get(rec_fw['crop_url']).content)) as im:
        assert im.size == (256, 256)
    with Image.open(io.BytesIO(client.get(rec_fw['heatmap_url']).content)) as im:
        assert im.size == (256, 256)
    with Image.open(io.BytesIO(client.get(rec_fw['overlay_url']).content)) as im:
        assert im.size == (256, 256)

    # Confirm physical storage in SQLite
    with closing(sqlite3.connect(service.DB)) as conn:
        stored = dict(conn.execute('SELECT id, protocol FROM detections').fetchall())
    assert stored[rec_std['id']] == 'center224'
    assert stored[rec_fw['id']] == 'four_window_agg2'

    # Invalid / conflicting mode rejected
    assert client.post(
        '/api/detect',
        data={'category': 'grid', 'mode': 'unknown_mode'},
        files={'image': ('x.png', make_png(), 'image/png')},
    ).status_code == 422
    assert client.post(
        '/api/detect',
        data={'category': 'grid', 'mode': 'center224', 'protocol': 'four_window_agg2'},
        files={'image': ('x.png', make_png(), 'image/png')},
    ).status_code == 422


def test_optional_reference_and_custom_thresholds(client):
    # Low red -> score = 1.0 (below grid T_p95 ~1.8578) => normal
    r_norm = client.post(
        '/api/detect',
        data={'category': 'grid', 'mode': 'center224', 'use_threshold': 'true', 'threshold_mode': 'reference'},
        files={'image': ('ok.png', make_png((0, 0, 0)), 'image/png')},
    )
    assert r_norm.status_code == 200
    rec_norm = r_norm.json()
    assert rec_norm['result'] == 'normal'
    assert rec_norm['threshold_source'] == 'dev_p95'
    assert rec_norm['threshold'] > 1.0

    # High red -> score = 6.0 (above grid T_p95) => review
    r_rev = client.post(
        '/api/detect',
        data={'category': 'grid', 'mode': 'center224', 'use_threshold': 'true', 'threshold_mode': 'reference'},
        files={'image': ('bad.png', make_png((250, 0, 0)), 'image/png')},
    )
    assert r_rev.status_code == 200
    rec_rev = r_rev.json()
    assert rec_rev['result'] == 'review'
    assert rec_rev['threshold_source'] == 'dev_p95'

    # Custom threshold: score = 2.0 vs threshold = 2.0 => review (>=)
    r_cust = client.post(
        '/api/detect',
        data={'category': 'screw', 'use_threshold': 'true', 'threshold_mode': 'custom', 'threshold': '2.0'},
        files={'image': ('eq.png', make_png((50, 0, 0)), 'image/png')},
    )
    assert r_cust.status_code == 200
    assert r_cust.json()['result'] == 'review'
    assert r_cust.json()['threshold_source'] == 'custom'

    # Invalid custom threshold rejected
    for bad_t in ('-1', '0', 'abc', 'nan'):
        assert client.post(
            '/api/detect',
            data={'category': 'screw', 'use_threshold': 'true', 'threshold_mode': 'custom', 'threshold': bad_t},
            files={'image': ('x.png', make_png(), 'image/png')},
        ).status_code == 422

    # History filters by result and protocol
    rev_items = client.get('/api/history', params={'category': 'grid', 'result': 'review', 'protocol': 'center224'}).json()['items']
    assert len(rev_items) == 1 and rev_items[0]['id'] == rec_rev['id']
    norm_items = client.get('/api/history', params={'category': 'grid', 'result': 'normal'}).json()['items']
    assert len(norm_items) == 1 and norm_items[0]['id'] == rec_norm['id']


def test_batch_queue_descending_and_csv_export(client):
    resp = client.post(
        '/api/detect/batch',
        data={'category': 'cable', 'mode': 'four_window_agg2', 'use_threshold': 'true', 'threshold_mode': 'custom', 'threshold': '4.5'},
        files=[
            ('images', ('low.png', make_png((20, 0, 0)), 'image/png')),
            ('images', ('high.png', make_png((240, 0, 0)), 'image/png')),
            ('images', ('mid.png', make_png((120, 0, 0)), 'image/png')),
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body['count'] == 3 and body['error_count'] == 0
    scores = [item['score'] for item in body['items']]
    assert scores == sorted(scores, reverse=True)
    assert [item['filename'] for item in body['items']] == ['high.png', 'mid.png', 'low.png']
    assert body['items'][0]['result'] == 'review'
    assert body['items'][-1]['result'] == 'normal'

    # Export CSV and verify exact columns
    csv_resp = client.get('/api/history/export', params={'category': 'cable', 'protocol': 'four_window_agg2'})
    assert csv_resp.status_code == 200
    assert 'text/csv' in csv_resp.headers['content-type']
    text = csv_resp.content.decode('utf-8-sig')
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ['id', 'category', 'protocol', 'score', 'result', 'threshold', 'inference_seconds', 'created_at']
    assert len(rows) == 4
    assert all(r[1] == 'cable' and r[2] == 'four_window_agg2' for r in rows[1:])


def test_wal_index_migration_and_delete_cleanup(client):
    rec = client.post(
        '/api/detect',
        data={'category': 'metal_nut', 'mode': 'center224'},
        files={'image': ('m.png', make_png(), 'image/png')},
    ).json()
    ident = rec['id']

    # Verify WAL journal mode and composite index
    with closing(sqlite3.connect(service.DB)) as conn:
        journal = conn.execute('PRAGMA journal_mode;').fetchone()[0]
        assert str(journal).lower() == 'wal'
        idx_sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_detections_cat_time'"
        ).fetchone()
        assert idx_sql is not None
        assert 'category' in idx_sql[0] and 'created_at DESC' in idx_sql[0] and 'id DESC' in idx_sql[0]

    # Verify 4 PNGs exist before deletion
    pngs = [service.FILES / f'{ident}-{k}.png' for k in service.IMAGE_KINDS]
    assert all(p.is_file() for p in pngs)

    # Delete removes DB row AND all 4 PNG files
    del_resp = client.delete(f'/api/history/{ident}')
    assert del_resp.status_code == 200
    assert del_resp.json() == {'deleted': True, 'id': ident, 'removed_files': 4}
    assert all(not p.exists() for p in pngs)
    assert client.get(f'/api/history/{ident}').status_code == 404
    assert client.delete(f'/api/history/{ident}').status_code == 404
    assert client.delete('/api/history/not-a-valid-id').status_code == 404


def test_models_inventory_and_no_internal_codenames(client):
    resp = client.get('/api/models')
    assert resp.status_code == 200
    payload = resp.json()
    raw_text = resp.text
    assert 'D1 crop224-empty-gt-v4' not in raw_text
    assert 'M0 Full-shot' not in raw_text
    cats = {c['name']: c for c in payload['categories']}
    assert set(cats) == {'metal_nut', 'screw', 'cable', 'transistor', 'grid'}
    assert cats['grid']['recommended_protocol'] == 'four_window_agg2'
    assert cats['metal_nut']['recommended_protocol'] == 'center224'
    for c in cats.values():
        assert c['bank_vectors'] > 10000
        assert c['bank_bytes'] > 10_000_000
        assert len(c['bank_sha256']) == 64
        assert c['reference_thresholds']['center224'] > 0
        assert c['reference_thresholds']['four_window_agg2'] > 0

    # Frontend assets must not leak internal experiment codenames
    for rel in ('system/static/index.html', 'system/static/app.js'):
        content = (REPRO / rel).read_text(encoding='utf-8')
        assert 'D1 crop224-empty-gt-v4' not in content
        assert 'M0 Full-shot' not in content


def test_real_onnx_vs_pytorch_parity_both_modes():
    if not system_inference.onnx_runtime_available():
        pytest.skip('ONNX Runtime or exported model unavailable')
    img = Image.fromarray(np.random.default_rng(42).integers(0, 255, (256, 256, 3), dtype=np.uint8))
    p_pt = system_inference.FullShotPredictor('grid', backend='pytorch', protocol='center224')
    p_ort = system_inference.FullShotPredictor('grid', backend='onnx', protocol='center224')
    assert p_pt.bank_type == 'm0prime_center224' and p_ort.bank_type == 'm0prime_center224'
    assert p_pt.bank_sha256 == p_ort.bank_sha256

    _, st_pt = p_pt.predict(img)
    _, st_ort = p_ort.predict(img)
    assert abs(st_pt['image_score'] - st_ort['image_score']) < 1e-3
    assert float(np.max(np.abs(st_pt['smoothed'] - st_ort['smoothed']))) < 1e-3
    with pytest.raises(ValueError, match='four_window_agg2'):
        p_pt.predict_four_window(img)

    p_fw_pt = system_inference.FullShotPredictor('grid', backend='pytorch', protocol='four_window_agg2')
    p_fw_ort = system_inference.FullShotPredictor('grid', backend='onnx', protocol='four_window_agg2')
    assert p_fw_pt.bank_type == 'bc4_four_window' and p_fw_ort.bank_type == 'bc4_four_window'
    assert p_fw_pt.bank_sha256 == p_fw_ort.bank_sha256 != p_pt.bank_sha256
    with pytest.raises(ValueError, match='center224'):
        p_fw_pt.predict(img)

    c_pt, fw_pt = p_fw_pt.predict_four_window(img)
    c_ort, fw_ort = p_fw_ort.predict_four_window(img)
    assert c_pt.size == (256, 256) and c_ort.size == (256, 256)
    assert fw_pt['smoothed'].shape == (256, 256) and fw_ort['smoothed'].shape == (256, 256)
    assert abs(fw_pt['image_score'] - fw_ort['image_score']) < 1e-3
    assert float(np.max(np.abs(fw_pt['smoothed'] - fw_ort['smoothed']))) < 1e-3
