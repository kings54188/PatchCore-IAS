from adrepro.portable_bank import bank_identity_for


def test_backend_is_not_bank_reference_identity():
    base = {'category': 'grid', 'shot': 1, 'reference_seed': 0, 'reference_manifest_sha256': 'a' * 64,
            'model_config': {'backbone': 'wide_resnet50_2', 'coreset': .1, 'backend': 'cpu',
                             'faiss': 'cpu_IndexFlatL2', 'torch_version': 'cpu-build'}}
    gpu = dict(base, model_config=dict(base['model_config'], backend='gpu', faiss='gpu_GpuIndexFlatL2', torch_version='gpu-build'))
    assert bank_identity_for(base) == bank_identity_for(gpu)
    other = dict(gpu, reference_seed=1)
    assert bank_identity_for(base) != bank_identity_for(other)
    other_model = dict(gpu, model_config=dict(gpu['model_config'], backbone='other'))
    assert bank_identity_for(base) != bank_identity_for(other_model)
    assert base['model_config']['backend'] == 'cpu'
