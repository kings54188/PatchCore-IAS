"""Real CPU FAISS distance and isolation checks, using upstream FaissNN."""
import sys
from pathlib import Path
import numpy as np
import pytest

faiss = pytest.importorskip('faiss', reason='real CPU FAISS unavailable')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party/patchcore-inspection/src'))
from patchcore.common import FaissNN


@pytest.mark.parametrize('k', [1, 3])
def test_faiss_cpu_matches_numpy_and_bank_isolation(k):
    bank = np.array([[0, 0], [2, 0], [0, 3], [7, 8]], dtype=np.float32)
    query = np.array([[0.4, 0.3], [1.9, 0.2]], dtype=np.float32)
    nn = FaissNN(False, 1)
    nn.fit(bank)
    distance, indices = nn.run(k, query)
    assert isinstance(nn.search_index, faiss.IndexFlatL2)
    expected = ((query[:, None, :] - bank[None, :, :]) ** 2).sum(axis=2)
    expected_index = np.argsort(expected, axis=1)[:, :k]
    np.testing.assert_array_equal(indices, expected_index)
    np.testing.assert_allclose(distance, np.take_along_axis(expected, expected_index, axis=1), atol=1e-6)
    other = FaissNN(False, 1)
    other.fit(bank + 20)
    different, _ = other.run(k, query)
    assert not np.allclose(distance, different)
    np.testing.assert_allclose(nn.run(k, query)[0], distance)


@pytest.mark.parametrize('experiment,shot,seed', [('fewshot', 1, 0), ('fullshot', -1, None)])
@pytest.mark.parametrize('bank_format', ['legacy', 'portable'])
def test_patchcore_real_faiss_d1_file_to_evaluation(tmp_path, experiment, shot, seed, bank_format):
    import json
    import hashlib
    import torch
    from PIL import Image
    from test_domain_eval import build_d1_fixture
    from patchcore.patchcore import PatchCore
    from adrepro.patchcore_d1 import run_patchcore_d1
    from adrepro.domain_eval import evaluate_d1
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = torch.nn.AdaptiveAvgPool2d((2, 2))
            self.inputs = []
        def forward(self, x):
            self.inputs.append(x.detach().clone())
            return self.pool(x)
    model = PatchCore(torch.device('cpu'))
    backbone = Backbone()
    model.load(backbone, ['pool'], torch.device('cpu'), (3, 224, 224), 4, 4,
               patchsize=1, nn_method=FaissNN(False, 1))
    model.anomaly_scorer.fit([np.zeros((2, 4), dtype=np.float32)])
    backbone.inputs.clear()
    _, root, rows, _ = build_d1_fixture(tmp_path)
    weights = tmp_path / 'synthetic.pt'
    torch.save(backbone.state_dict(), weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    from adrepro.m0_bank import save_bank
    from adrepro.portable_bank import bank_identity_for
    from adrepro.d1_inference import sha
    sidepath = root / 'grid/d1_view.json'; side = json.loads(sidepath.read_text())
    item = side['files']['train/good/000.png']
    refs = {'category': 'grid', 'shot': shot, 'reference_seed': seed, 'manifest_sha256': side['manifest_sha256'],
            'references': [{'order': 0, 'path': 'grid/train/good/000.png', 'sha256': item['source_sha256']}]}
    (tmp_path / 'references.json').write_text(json.dumps(refs))
    config = {'synthetic': True, 'k': 1, 'faiss': 'cpu_IndexFlatL2', 'faiss_version': faiss.__version__, 'faiss_workers': 1}; identity = {'model_config': config, 'weights_sha256': digest,
        'category': 'grid', 'domain': 'd1', 'experiment': experiment, 'shot': shot, 'reference_seed': seed,
        'coreset_seed': 0, 'references': [{'path': 'train/good/000.png', 'source_sha256': item['source_sha256'], 'd1_sha256': item['derived_sha256']}], 'protocol_version': side['protocol_version'],
        'd1_sidecar_sha256': sha(sidepath.read_bytes()), 'frozen_manifest_sha256': side['manifest_sha256'],
        'reference_manifest_sha256': sha((tmp_path / 'references.json').read_bytes()), 'code_commit': 'b' * 40}
    bank_identity = identity if bank_format == 'legacy' else bank_identity_for(identity)
    bank = save_bank(tmp_path / 'bank', np.zeros((2, 4), np.float32), bank_identity, {})
    path = run_patchcore_d1(root / 'grid', tmp_path / 'run', model, config, weights, digest,
                            bank_dir=tmp_path / 'bank', bank_identity=bank_identity,
                            run_identity=dict(identity, bank_sha256=bank['bank_file_sha256']))
    records = json.loads(path.read_text())
    assert len(records) == len(backbone.inputs) == len(rows)
    for rec, tensor in zip(records, backbone.inputs):
        with Image.open(root / 'grid' / rec['id']) as im:
            pixels = np.asarray(im.convert('RGB')).copy()
        expected = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255
        expected = (expected - torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
        assert torch.equal(tensor, expected)
        assert set(rec['stage_files']) == {'neighbor_distances', 'neighbor_indices', 'patch_scores', 'upsampled'}
    result = evaluate_d1(rows, root, path, category='grid')
    assert result['model'] == 'm0_patchcore' and result['count'] == len(rows)
    refs_path = tmp_path / 'references.json'
    reference_bytes = refs_path.read_bytes()
    refs_path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='reference manifest mismatch'):
        evaluate_d1(rows, root, path, category='grid')
    refs_path.write_bytes(reference_bytes)
    (tmp_path / 'bank/bank.npy').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='bank file corrupted'):
        evaluate_d1(rows, root, path, category='grid')
