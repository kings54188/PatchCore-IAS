import numpy as np
import pytest
import torch
from PIL import Image
from adrepro import patchcore_d1


def test_d1_actual_tensor_call_path(monkeypatch):
    pixels = np.random.default_rng(17).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    seen = []
    def spy(model, tensor):
        seen.append(tensor.clone())
        return {'image_score': 1., 'patch_scores': np.ones((2, 2)), 'smoothed': np.ones((224, 224))}
    monkeypatch.setattr(patchcore_d1, 'predict_stages', spy)
    got = patchcore_d1.predict_d1(object(), Image.fromarray(pixels), patchcore_d1.PREPROCESS)
    expected = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255
    expected = (expected - torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    assert torch.equal(seen[0], expected)
    assert got['patch_scores'].shape == (2, 2)
    with pytest.raises(ValueError, match='resize or crop'):
        patchcore_d1.predict_d1(object(), Image.fromarray(pixels), dict(patchcore_d1.PREPROCESS, resize=256))
    with pytest.raises(ValueError, match='224x224'):
        patchcore_d1.predict_d1(object(), Image.new('RGB', (300, 300)), patchcore_d1.PREPROCESS)


def test_real_patchcore_components_from_d1_file(tmp_path, monkeypatch):
    import sys
    import json
    from pathlib import Path
    from test_domain_eval import build_d1_fixture
    # The complete path requires the real CPU FAISS package.
    faiss = pytest.importorskip('faiss', reason='real CPU FAISS unavailable')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party/patchcore-inspection/src'))
    from patchcore.patchcore import PatchCore
    from patchcore.common import FaissNN
    from adrepro.patchcore_d1 import run_patchcore_d1
    from adrepro.domains import validate_d1_view
    from adrepro.d1_inference import verify_d1_run
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.pool = torch.nn.AdaptiveAvgPool2d((2, 2)); self.inputs = []
        def forward(self, x):
            self.inputs.append(x.detach().clone())
            return self.pool(x)
    backbone = Backbone()
    model = PatchCore(torch.device('cpu'))
    model.load(backbone, ['pool'], torch.device('cpu'), (3, 224, 224), 4, 4, patchsize=1, nn_method=FaissNN(False, 1))
    model.anomaly_scorer.fit([np.zeros((1, 4), np.float32)])
    backbone.inputs.clear()
    _, root, rows, _ = build_d1_fixture(tmp_path)
    import hashlib
    weights = tmp_path / 'weights.pt'
    torch.save(backbone.state_dict(), weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    from adrepro.m0_bank import save_bank
    from adrepro.portable_bank import bank_identity_for
    from adrepro.d1_inference import sha
    sidepath = root / 'grid/d1_view.json'; side = json.loads(sidepath.read_text())
    item = side['files']['train/good/000.png']
    refs = {'category': 'grid', 'shot': 1, 'reference_seed': 0, 'manifest_sha256': side['manifest_sha256'],
            'references': [{'order': 0, 'path': 'grid/train/good/000.png', 'sha256': item['source_sha256']}]}
    (tmp_path / 'references.json').write_text(json.dumps(refs))
    config = {'synthetic': True, 'k': 1, 'faiss': 'cpu_IndexFlatL2', 'faiss_version': faiss.__version__, 'faiss_workers': 1}; identity = {'model_config': config, 'weights_sha256': digest,
        'category': 'grid', 'domain': 'd1', 'experiment': 'fewshot', 'shot': 1, 'reference_seed': 0,
        'coreset_seed': 0, 'references': [{'path': 'train/good/000.png', 'source_sha256': item['source_sha256'], 'd1_sha256': item['derived_sha256']}], 'protocol_version': side['protocol_version'],
        'd1_sidecar_sha256': sha(sidepath.read_bytes()), 'frozen_manifest_sha256': side['manifest_sha256'],
        'reference_manifest_sha256': sha((tmp_path / 'references.json').read_bytes()), 'code_commit': 'b' * 40}
    bank_identity = bank_identity_for(identity)
    bank = save_bank(tmp_path / 'bank', np.zeros((1, 4), np.float32), bank_identity, {})
    pred = run_patchcore_d1(root / 'grid', tmp_path / 'run', model, config, weights, digest,
                            bank_dir=tmp_path / 'bank', bank_identity=bank_identity,
                            run_identity=dict(identity, bank_sha256=bank['bank_file_sha256']))
    records = json.loads(pred.read_text())
    assert len(backbone.inputs) == len(rows)
    for tensor, record in zip(backbone.inputs, records):
        with Image.open(root / 'grid' / record['id']) as im:
            pixels = np.asarray(im.convert('RGB')).copy()
        expected = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255
        expected = (expected - torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
        assert torch.equal(tensor, expected)
        assert (pred.parent / record['patch_scores']).is_file()
    verify_d1_run(root / 'grid', pred, validate_d1_view(root / 'grid'))
    (pred.parent / records[0]['patch_scores']).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='patch digest'):
        verify_d1_run(root / 'grid', pred, validate_d1_view(root / 'grid'))


def test_weights_are_loaded_strictly_and_hashed(tmp_path):
    import hashlib
    from adrepro.patchcore_d1 import load_verified_weights
    model = torch.nn.Linear(2, 1)
    path = tmp_path / 'weights.pt'
    torch.save({'weight': torch.full((1, 2), 3.), 'bias': torch.tensor([2.])}, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_verified_weights(model, path, sha) == sha
    assert torch.equal(model.weight, torch.full((1, 2), 3.))
    with pytest.raises(ValueError, match='SHA256'):
        load_verified_weights(model, path, '0' * 64)
    bad = tmp_path / 'bad.pt'
    torch.save({'weight': torch.ones((1, 2))}, bad)
    with pytest.raises(RuntimeError, match='Missing key'):
        load_verified_weights(model, bad, hashlib.sha256(bad.read_bytes()).hexdigest())
