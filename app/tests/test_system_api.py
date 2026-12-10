import io
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from system import app as service


class FakePredictor:
    def __init__(self, category):
        self.category = category
        self.bank_sha256 = 'test-bank'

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


def png():
    data = io.BytesIO()
    Image.new('RGB', (256, 256), 'white').save(data, format='PNG')
    return data.getvalue()


def upload(client, **fields):
    return client.post('/api/detect', data={'category': 'grid', **fields},
                       files={'image': ('x.png', png(), 'image/png')})


def test_detect_history_filters_and_files(client):
    response = upload(client, category='screw')
    assert response.status_code == 200
    record = response.json()
    assert record['score'] == 3.0 and record['result'] == 'uncalibrated'
    assert record['threshold'] is None and record['threshold_source'] == 'none'
    assert client.get(record['heatmap_url']).status_code == 200
    assert client.get(record['original_url']).status_code == 200
    assert client.get('/api/history', params={'category': 'screw', 'result': 'uncalibrated'}).json()['items'][0]['id'] == record['id']
    assert client.get('/api/history', params={'result': 'normal'}).json()['items'] == []
    assert client.get('/api/history/' + record['id']).json() == record


def test_validation_and_uncalibrated(client):
    assert upload(client, category='bad').status_code == 422
    assert upload(client, threshold='-1').status_code == 422
    assert upload(client, threshold='2.5').status_code == 422
    assert client.post('/api/detect', data={'category': 'grid'}, files={'image': ('x.txt', b'x', 'text/plain')}).status_code == 415
    assert client.post('/api/detect', data={'category': 'grid'}, files={'image': ('x.png', b'x', 'image/png')}).status_code == 422
    assert client.get('/api/history/invalid/image/crop').status_code == 404
    assert client.get('/api/history', params={'category': 'bad'}).status_code == 422
    assert client.post('/api/detect', data={'category': 'grid'},
                       files={'image': ('large.png', b'x' * (service.MAX_BYTES + 1), 'image/png')}).status_code == 413


def test_storage_failure_does_not_leave_files_or_record(client, monkeypatch):
    original = Image.Image.save
    calls = 0

    def fail_second(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('simulated write failure')
        return original(self, *args, **kwargs)

    payload = png()
    monkeypatch.setattr(Image.Image, 'save', fail_second)
    response = client.post('/api/detect', data={'category': 'grid'},
                           files={'image': ('x.png', payload, 'image/png')})
    assert response.status_code == 503
    assert list(service.FILES.iterdir()) == []
    assert client.get('/api/history').json()['items'] == []


def test_legacy_history_compatibility(client):
    record = upload(client).json()
    with sqlite3.connect(service.DB) as db:
        db.execute("UPDATE detections SET result='anomaly', threshold=2.0, threshold_source='legacy' WHERE id=?",
                   (record['id'],))
    history = client.get('/api/history', params={'result': 'anomaly'}).json()['items']
    assert history[0]['id'] == record['id']
    assert history[0]['threshold'] == 2.0
    assert history[0]['threshold_source'] == 'legacy'
    assert upload(client).json()['threshold'] is None


def test_nonfinite_score_is_not_stored(client, monkeypatch):
    def nonfinite(self, image):
        return image.resize((224, 224)), {'image_score': float('nan'), 'smoothed': np.ones((224, 224))}

    monkeypatch.setattr(FakePredictor, 'predict', nonfinite)
    assert upload(client).status_code == 500
    assert client.get('/api/history').json()['items'] == []
