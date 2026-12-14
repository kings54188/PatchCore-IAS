# Design and Implementation of a PatchCore-Based Industrial Product Surface Anomaly Detection System

基于PatchCore的工业产品表面异常检测系统设计与实现

This repository is the project companion to my bachelor's thesis. It contains the
complete, reproducible system behind the thesis: the delivered PatchCore
anomaly-detection system, the data splits, the frozen experiment registry, and
the delivered feature banks — everything needed to rerun the system and
reproduce the numbers reported in the thesis.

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
  ...               # see Appendix E, Table E1 of the thesis for the full map
figures/              # thesis figures
scripts/              # reproduce_all.sh — full reproduction entry point
requirements-cpu.txt  # CPU environment
```

## Quick start

```bash
pip install -r requirements-cpu.txt
PATCHCORE_PORT=8000 PATCHCORE_DATA_DIR=./runtime bash app/scripts/start_system.sh
```

The service runs at `http://127.0.0.1:8000`. The delivered banks in
`app/artifacts/` are loaded by default; thresholds come from
`app/system/reference_thresholds.json`.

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

## Reproduction

```bash
bash scripts/reproduce_all.sh
```

The script reruns the registered experiments and checks the outputs against
`results/final/manifest.json`. Every number in the thesis traces to a record in
that manifest; the holdout set is report-only and is never used for selection.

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
