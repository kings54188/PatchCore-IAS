# Design and Implementation of a PatchCore-Based Industrial Product Surface Anomaly Detection System

基于PatchCore的工业产品表面异常检测系统设计与实现

This repository is the project companion to my bachelor's thesis. It contains the
delivered PatchCore anomaly-detection system, frozen experiment records, data
splits, and delivered feature banks. See [Appendix E file index](APPENDIX_E_FILE_INDEX.md)
for a file-level map of the released experiment, result, script, and split files.

**Author:** kings54188 · **School:** Henan Institute of Technology （河南工学院） ·
**Academic year:** 2026–2027

> The thesis document itself is not included in this repository. The materials
> here are the code, data splits, results and figures the thesis cites
> (Appendix E, Table E1).

## Key results

All numbers below are from the frozen registry (`results/final/manifest.json`)
and are reported in full in the thesis. The holdout set (421 images) is
report-only and was never used for selection.

| Result | Value |
|---|---|
| Holdout image AUROC, centre mode (M0′ 80% bank) | 0.9898 |
| Holdout image AUROC, four-window mode (Bc(4)′ 80% bank) | 0.9928 (+0.0030) |
| Normal samples per class first sufficient (n\*) | ~100 (interval 85–128; 64/class not yet sufficient) |
| Delivered system, normal samples per class | 170–256 (plateau) |
| Prediction-segment latency, PatchCore PyTorch vs AnomalyDINO (same CPU, 3-round median) | 347.64 ms vs 470.40 ms (PatchCore ~26% faster) |
| AnomalyDINO with full reference bank vs PatchCore (2 classes measured) | 29.1–32.1× slower (same-category), 4.5–6.1× memory |
| Field recalibration simulation, external drift classes (post-hoc, exploratory) | k=10 recalibration: FPR 45.46%/51.82% → 11.74%/11.36% |

## Repository structure

```
app/                  # delivered system: source, tests, scripts, configs
  src/                # system source
  tests/              # system tests
  scripts/            # start_system.sh and helpers
  system/             # FastAPI service + reference thresholds
  third_party/        # vendored PatchCore reference implementation (Apache-2.0)
  artifacts/          # delivered feature banks (10 files, 5 classes x 2 modes)
    m0prime-centre/*/bank/bank.npy
    bc4-fourwindow/*/bank/bank.npy
splits/               # frozen data splits (dev_182, holdout_421)
results/final/        # frozen registry: manifest, frozen config, bank versions, tables
experiments/          # cited experiment code and summaries (E1–E13, E25, S1–S5)
  exp10_m0prime_e1e2/ # same-calibre centre vs four-window comparison
  exp17_e6_fewshot/   # few-shot ablation
  exp13_scaling_curve/# sample-size curve (tier_20–tier_100)
  exp16_e5_external/  # external 10-class validation
  exp21_e13_cpu_compare/  # same-CPU latency/memory comparison
  exp24_e13_fullbank/ # full-bank AnomalyDINO supplement
  exp25_field_recalib_sim/  # field recalibration simulation (method frozen first)
  ...               # see [Appendix E file index](APPENDIX_E_FILE_INDEX.md)
figures/              # thesis figures
scripts/              # reproduce_all.sh — full reproduction entry point
requirements-cpu.txt  # CPU environment
```

## Quick start

Use Python 3.12 and create the CPU environment first. From the repository root:

```bash
python3.12 -m venv .venv-cpu
. .venv-cpu/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The full clone includes the ten delivered `bank.npy` feature banks and the
threshold file; these assets are ready to use and do not need to be rebuilt for
serving. Verify the ten active banks and threshold file against the committed checksums:

```bash
.venv-cpu/bin/python - <<'PYCODE'
import hashlib, json
from pathlib import Path
cfg = json.loads(Path("results/final/banks_config.json").read_text())
checks = [(Path(cfg[mode]["categories"][category]["group_dir"]) / "bank/bank.npy",
           cfg[mode]["categories"][category]["bank_npy_sha256"])
          for mode in ("center", "four_window")
          for category in cfg[mode]["categories"]]
checks.append((Path(cfg["thresholds"]["path"]), cfg["thresholds"]["sha256"]))
for path, expected in checks:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch: {path}")
    print(f"OK {path}")
PYCODE
```

Then start the service:

```bash
PATCHCORE_PORT=8000 PATCHCORE_DATA_DIR=./runtime bash app/scripts/start_system.sh
```

The service runs at `http://127.0.0.1:8000`. The `runtime/` directory is the
service's writable runtime data location. To rebuild the banks or rerun the
experiments, obtain MVTec AD from the official source below and configure the
experiment scripts to use its extracted root. The WideResNet50-2 weights are
downloaded by torchvision when needed; the ONNX backbone used by the delivered
system is included under `app/system/models/`.

## Data setup

- **MVTec AD dataset** is required to rebuild the banks and rerun the
  experiments. It is **not** distributed with this repository (CC BY-NC-SA 4.0):
  download it from <https://www.mvtec.com/company/research/datasets/mvtec-ad>
  and point the scripts at it. Example images in the thesis are cited by index
  only and are not distributed either.
- **Model weights** are not included. The WideResNet50-2 backbone weights are
  the official torchvision weights (downloaded automatically by torchvision);
  the ONNX model can be converted from them with the scripts in `app/`.
- **Delivered banks** (`app/artifacts/*/bank/bank.npy`) are the frozen
  delivered feature banks, recorded in `results/final/banks_config.json` with
  SHA-256 checksums. They let you run the system without rebuilding anything.

## Reproduction status

The three entry points used by `scripts/reproduce_all.sh` are now included.
The public release does not include the original MVTec AD images, so the
released frozen per-image score payloads cannot be independently re-inferred
from this repository alone. `repro_eval_configured.py` verifies the published
asset hashes and checks each score row against the public split manifest; it
labels this as payload validation, not fresh inference.
`export_thesis_tables.py` restores the 12 committed CSV snapshots only when
their hashes match `repro_run_summary.json`, and reports that metrics were not
recomputed. Thus the checked-in table package can be verified and re-exported;
a fresh image-to-score rerun still requires the separately obtained MVTec AD
dataset and any model assets not present in the clone. The one-command script
retains its five-step audit order, including logging holdout access before its
report-only payload is read. Never use `holdout_421` for model, bank, or
threshold selection.

## Appendix E file index

See [APPENDIX_E_FILE_INDEX.md](APPENDIX_E_FILE_INDEX.md) for a file-level inventory of `experiments/`, `results/`, `scripts/`, and `splits/`, including each experiment directory's purpose and the role of each file.

## Citation

```bibtex
@bachelorsthesis{kings54188patchcore2026,
  author       = {kings54188},
  title        = {Design and Implementation of a PatchCore-Based Industrial Product Surface Anomaly Detection System},
  school       = {Henan Institute of Technology},
  year         = {2026},
  note         = {Project companion repository: https://github.com/kings54188/PatchCore-IAS}
}
```

Please also cite the methods this work builds on:

```bibtex
@inproceedings{roth2022patchcore,
  title     = {Towards Total Recall in Industrial Anomaly Detection},
  author    = {Roth, Karsten and Pemula, Latha and Zepeda, Joaquin and Sch{\"o}lkopf, Bernhard and Brox, Thomas and Gehler, Peter},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022}
}
```

## License

This project is licensed under the Apache-2.0 License — see [LICENSE](LICENSE).

Third-party notices:

- **PatchCore** reference implementation in `app/third_party/patchcore-inspection/`
  (Apache-2.0, Copyright Amazon.com, Inc. or its affiliates; see its own
  `LICENSE` and `NOTICE`).
- **MVTec AD** dataset (CC BY-NC-SA 4.0) — not distributed here; obtain it from
  the official site above.
- **DINOv2** (Apache 2.0) — used by the AnomalyDINO comparison in the thesis.
