"""R22 regression tests covering the 6 V1 fixes + API/SQLite contracts."""
from __future__ import annotations

import io
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageOps

REPRO = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(REPRO / 'src'))
sys.path.insert(0, str(REPRO))

from system import app as service
from adrepro import system_inference


class FakePredictor:
    def __init__(self, category):
        self.category = category
        self.bank_sha256 = 'test-bank-r22'

    def predict(self, image):
        return image.resize((224, 224)), {'image_score': 3.0, 'smoothed': np.ones((224, 224))}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(service, 'FILES', tmp_path / 'files')
    monkeypatch.setattr(service, 'DB', tmp_path / 'history.sqlite3')
    monkeypatch.setattr(service, 'FullShotPredictor', FakePredictor)
    monkeypatch.setattr(service, 'artifacts_present', lambda _: True)
    with TestClient(service.app) as instance:
        yield instance


def test_bug01_rejects_16bit_png_and_high_depth_modes(client):
    arr16 = np.full((256, 256), 12000, dtype=np.uint16)
    arr16[:64, :64] = 48000
    buf16 = io.BytesIO()
    Image.fromarray(arr16, mode='I;16').save(buf16, format='PNG')
    resp16 = client.post('/api/detect', data={'category': 'grid'}, files={'image': ('i16.png', buf16.getvalue(), 'image/png')})
    assert resp16.status_code == 422

    # 8-bit grayscale and 8-bit RGB still succeed cleanly
    buf8 = io.BytesIO()
    Image.new('L', (256, 256), 120).save(buf8, format='PNG')
    resp8 = client.post('/api/detect', data={'category': 'grid'}, files={'image': ('l8.png', buf8.getvalue(), 'image/png')})
    assert resp8.status_code == 200


@pytest.mark.parametrize('tag,exp_size', [(6, (200, 300)), (8, (200, 300))])
def test_bug02_respects_exif_orientation_and_pixel_layout(client, tag, exp_size):
    # Raw stored array is (height=200, width=300): red top half, blue bottom half
    arr = np.zeros((200, 300, 3), dtype=np.uint8)
    arr[:100, :, 0] = 240
    arr[100:, :, 2] = 240
    raw_im = Image.fromarray(arr, mode='RGB')
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[274] = tag
    raw_im.save(buf, format='JPEG', exif=exif.tobytes())

    resp = client.post('/api/detect', data={'category': 'grid'}, files={'image': ('rot.jpg', buf.getvalue(), 'image/jpeg')})
    assert resp.status_code == 200
    rec = resp.json()
    saved = client.get(rec['original_url']).content
    with Image.open(io.BytesIO(saved)) as got, Image.open(io.BytesIO(buf.getvalue())) as ref_src:
        expected = ImageOps.exif_transpose(ref_src).convert('RGB')
        assert got.size == exp_size == expected.size
        # Top-left vs bottom-right channels match transposed orientation
        got_arr = np.asarray(got)
        if tag == 6:  # 90 deg CW: top becomes right (col>=100 red)
            assert got_arr[:, 150:, 0].mean() > 200 and got_arr[:, :50, 2].mean() > 200
        elif tag == 8:  # 90 deg CCW: top becomes left (col<100 red)
            assert got_arr[:, :50, 0].mean() > 200 and got_arr[:, 150:, 2].mean() > 200


@pytest.mark.parametrize(
    'filename,fmt,mime,expected_status',
    [
        ('x.jpg', 'JPEG', 'image/jpeg; charset=binary', 200),
        ('x.jpg', 'JPEG', 'IMAGE/JPEG', 200),
        ('x.png', 'PNG', 'IMAGE/PNG; charset=utf-8', 200),
        ('mismatch.png', 'JPEG', 'IMAGE/PNG', 415),
    ],
)
def test_bug03_accepts_parameterized_and_uppercase_mime(client, filename, fmt, mime, expected_status):
    buf = io.BytesIO()
    Image.new('RGB', (256, 256), (10, 20, 30)).save(buf, format=fmt)
    resp = client.post('/api/detect', data={'category': 'grid'}, files={'image': (filename, buf.getvalue(), mime)})
    assert resp.status_code == expected_status


def test_bug04_artifacts_present_rejects_symlinked_cat_and_bank_dirs(tmp_path, monkeypatch):
    weights = tmp_path / 'w.pth'
    weights.write_bytes(b'w')
    monkeypatch.setattr(service, 'WEIGHTS', weights)

    # Case A: symlinked <cat>/bank
    group_a = tmp_path / 'grid_a'
    real_bank = tmp_path / 'real_bank'
    group_a.mkdir()
    real_bank.mkdir()
    (group_a / 'run_identity.json').write_text('{}')
    (real_bank / 'bank.json').write_text('{}')
    (real_bank / 'bank.npy').write_bytes(b'x')
    (group_a / 'bank').symlink_to(real_bank)
    monkeypatch.setattr(service, 'group_dir', lambda _c: group_a)
    assert service.artifacts_present('grid') is False

    # Case B: symlinked <cat> dir itself
    real_group = tmp_path / 'real_group'
    (real_group / 'bank').mkdir(parents=True)
    (real_group / 'run_identity.json').write_text('{}')
    (real_group / 'bank/bank.json').write_text('{}')
    (real_group / 'bank/bank.npy').write_bytes(b'x')
    sym_group = tmp_path / 'grid_sym'
    sym_group.symlink_to(real_group)
    monkeypatch.setattr(service, 'group_dir', lambda _c: sym_group)
    assert service.artifacts_present('grid') is False


def test_bug05_sys_path_does_not_grow_across_category_loads():
    p1 = system_inference.FullShotPredictor('grid')
    before = list(sys.path)
    p2 = system_inference.FullShotPredictor('metal_nut')
    after = list(sys.path)
    assert p1.category == 'grid' and p2.category == 'metal_nut'
    assert len(after) == len(before) and after == before


def test_bug06_frontend_error_message_and_safe_dom_update():
    js = (REPRO / 'system/static/app.js').read_text(encoding='utf-8')
    assert '检测未完成，请检查检测输入。' not in js
    assert '检测未完成：${error.message}' in js
    # Confirm setStatus continues to write textContent (not innerHTML)
    assert 'node.textContent = text;' in js


def test_api_sqlite_rollback_on_insert_failure(tmp_path, monkeypatch):
    files_dir = tmp_path / 'files'
    db_path = tmp_path / 'history.sqlite3'
    monkeypatch.setattr(service, 'FILES', files_dir)
    monkeypatch.setattr(service, 'DB', db_path)
    monkeypatch.setattr(service, 'FullShotPredictor', FakePredictor)
    monkeypatch.setattr(service, 'artifacts_present', lambda _: True)

    buf = io.BytesIO()
    Image.new('RGB', (256, 256), (40, 50, 60)).save(buf, format='PNG')
    raw = buf.getvalue()

    with TestClient(service.app) as c:
        assert c.post('/api/detect', data={'category': 'grid'}, files={'image': ('ok.png', raw, 'image/png')}).status_code == 200
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute('CREATE TRIGGER deny_ins BEFORE INSERT ON detections BEGIN SELECT RAISE(FAIL, "ro-test"); END;')
            conn.commit()
        fail_resp = c.post('/api/detect', data={'category': 'grid'}, files={'image': ('fail.png', raw, 'image/png')})
        assert fail_resp.status_code == 503
        # Failed transaction must not leave orphan PNGs behind (only the first record's 4 PNGs exist)
        assert len(list(files_dir.glob('*.png'))) == 4
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute('DROP TRIGGER deny_ins;')
            conn.commit()
        assert c.post('/api/detect', data={'category': 'grid'}, files={'image': ('ok2.png', raw, 'image/png')}).status_code == 200
