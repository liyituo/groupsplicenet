# GroupSpliceNet: Semantically Decoupled Prototypical Network for Open-Set Network Intrusion Detection

**English** | [简体中文](README_zh.md) &nbsp; [![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](LICENSE)

Official code, pretrained model weights (including all ablations and SOTA baselines: **RPM-Net**, **CADE**, **EFC**, and **Deep kNN / Mahalanobis / MSP / MaxLogit / Energy**), dataset split fingerprints, and reproducible evaluation logs for **GroupSpliceNet**.

<p align="center">
  <img src="docs/GroupSpliceNet_architecture.png" alt="GroupSpliceNet Architecture" width="95%"/>
</p>

## Overview

GroupSpliceNet addresses three bottlenecks in open-set network intrusion detection (OS-IDS):

1. **Protocol-semantically decoupled class–group prototypes**: partitions 71 CICFlowMeter flow statistics into six disjoint protocol/behavior subspaces (`Duration & Volume`, `Packet Length`, `IAT`, `Directional Stats`, `TCP Flags & Windows`, `Active & Idle`), isolating high-variance volume dimensions from fine-grained protocol indicators with 34,496 active inference parameters and 48 prototype distance evaluations per flow.
2. **Re-encoding-free cross-class single-group swap regularization**: constructs local cross-class perturbations at semantic-group granularity; exact cancellation of unreplaced groups under additive distances, host-prototype stop-gradient, and reuse of donor forward embeddings enforce local boundary repulsion without a second forward pass.
3. **Reference-free non-parametric scale alignment and single-forward group-level attribution**: aligns per-group distances using class–group validation medians and IQRs, outputting unknown rejection decisions alongside exact linear per-group contribution shares $r_g(\mathbf{x}) = a_g(\mathbf{x}) / S_A(\mathbf{x})$ in a single forward pass—without external neighbor banks or post-hoc iterative search—while supporting training-free cross-domain recalibration under frozen weights.

> **Implementation note on parameter count:** The **34,496 active inference parameters** reported in the paper correspond to `model.encoder` (31,424 parameters across the six group encoders) plus `model.prototypes` (3,072 parameters). For diagnostic comparison only, the `GroupSpliceNet` class also retains an optional auxiliary `model.predictor` (`GroupConditionalPredictor`, 50,048 parameters) that is disabled by default (`lambda_fit=0.0`, `train_conditional_probe=False`, zero-weighted in all released checkpoints) and does not participate in closed-set classification, primary open-set scoring (`unknown_score`), or group-level attribution.

---

## Repository Structure

```text
groupsplicenet/
├── src/                         # Core GroupSpliceNet & general OOD baseline library + unit tests
│   ├── group_splice.py          # GroupSpliceNet architecture, single-group swap loss, calibration
│   ├── group_splice_data.py     # Strict 30s time-bin splitting & 6-group feature partitioning
│   ├── train_group_splice.py    # Training & evaluation entry point
│   ├── run_lw4_baselines.py     # General OOD baselines (Raw Mahalanobis, CE-MLP + MSP/MaxLogit/Energy/Mahalanobis/Deep kNN)
│   ├── baselines/               # CE-MLP backbone & OOD post-processors
│   └── tests/                   # Unit & leakage-audit tests
├── experiments/
│   ├── ablations/               # Random Grouping, w/o Compact, w/o Sep, w/o Swap scripts
│   ├── calibration/             # Inference-time calibration strategies A–D & attribution audit
│   ├── multiseed/               # Multi-seed (43, 44) strict 30s time-bin re-split launchers
│   ├── transfer/                # Cross-domain transfer & training-free recalibration (CICIDS2017 & InSDN)
│   └── sota/
│       ├── rpmnet/              # RPM-Net (Fisher=1, weighted CE + cosine schedule)
│       ├── cade/                # CADE (250-epoch contrastive AE + MAD + Gumbel-Concrete explainer)
│       └── efc/                 # EFC (30-bin inverse Potts model, frozen source bundle)
├── splits/
│   ├── cse_cic_ids2018/         # Exact 30s time-bin plans (seeds 42/43/44), SHA-256 row-ID fingerprints, feature schema
│   └── raw_datasets_manifest.json # Official dataset URLs, expected CSV filenames & exact byte sizes
├── weights/                     # Pretrained weights directly in Git (~7.6 MB) + Release v1.0.0 targets
│   ├── groupsplicenet/          # Main seed_42 + multi-seed seed_43, seed_44
│   ├── ablations/               # no_compact, no_group_swap, no_prototype_separation, random_groups
│   ├── baselines/seed_42/       # CE-MLP backbone + calibration (large Deep kNN/Mahalanobis bundle in Release v1.0.0)
│   └── sota/                    # rpmnet_seed42, cade_seed42_cae250, efc_seed42_frozen (large EFC bundle in Release v1.0.0)
├── results/                     # Authoritative raw evaluation JSONs backing every table in the paper
│   ├── main_seed42/
│   ├── multiseed/
│   ├── ablations/
│   ├── calibration_strategies/
│   └── transfer/
├── reproduction/                # Independent evaluation-only reproduction from frozen weights (65/65 assertions passed)
├── scripts/
│   ├── verify_paper_tables.py   # Instant verification of all reported paper metrics from results/ JSONs
│   └── download_release_weights.py # Downloads & SHA-256 verifies the 2 large Release v1.0.0 weight bundles
├── docs/                        # Architecture figure
├── environment.json             # Exact server Python / PyTorch / NumPy / scikit-learn environment snapshot
├── MANIFEST.json                # Complete SHA-256 manifest for weights, splits, results, and release assets
├── requirements.txt
├── CITATION.cff                 # GitHub native citation metadata (BibTeX / APA)
├── LICENSE                      # Creative Commons Attribution 4.0 International (CC BY 4.0)
├── THIRD_PARTY_LICENSES.md
├── README.md                    # English documentation
└── README_zh.md                 # Chinese documentation (简体中文说明)
```

---

## Quick Start

### 1. Environment Setup

Tested on Python 3.12.3, PyTorch 2.x, NumPy, pandas, and scikit-learn (see `environment.json` for exact package versions).

```bash
git clone https://github.com/liyituo/groupsplicenet.git
cd groupsplicenet
pip install -r requirements.txt
```

### 2. Verify All Reported Paper Tables Immediately (No Raw Dataset Required)

All authoritative JSON outputs from the paper are committed under `results/`. Run:

```bash
python scripts/verify_paper_tables.py
```

This script verifies the main CSE-CIC-IDS2018 benchmark (seed 42 & seeds 43/44), all 4 ablations, calibration strategies A–D, SOTA baselines (RPM-Net, CADE, EFC), and cross-domain transfer results on CICIDS2017 and InSDN.

### 3. Download Large Pretrained Weight Bundles (`v1.0.0` Release)

All lightweight neural checkpoints (`GroupSpliceNet` seeds 42/43/44, all 4 ablations, `CE-MLP`, `RPM-Net`, and `CADE`) are **already included directly under `weights/`** in this repository.

Two larger freeze bundles (>50 MB) are hosted in **GitHub Release `v1.0.0`** to keep `git clone` fast:

| Release Asset | Compressed / Raw Size | Target Path | SHA-256 (Asset) |
|---|---:|---|---|
| `baselines_seed42_freeze_bundle.pt` | 62.77 MB | `weights/baselines/seed_42/freeze_bundle.pt` | `5c3bb3ae871e414d5ed08ee278db7bff98decd2a3ec868979b741e4a965a9ec6` |
| `efc_seed42_frozen_freeze_bundle.pkl.gz` | 30.09 MB (561.97 MB raw) | `weights/sota/efc_seed42_frozen/freeze_bundle.pkl` | `2a370f7539c445a692d64503857f655806005574d37a33713f3d335f3b38bb24` |

Download and verify both automatically:

```bash
python scripts/download_release_weights.py
```

---

## Datasets & Split Fingerprints

Raw third-party CSV datasets are **not redistributed** in this repository due to file size (>8 GB) and third-party licensing. Download them from their official sources and verify filenames/byte sizes against [`splits/raw_datasets_manifest.json`](splits/raw_datasets_manifest.json):

| Dataset | Official Source | Expected Local Directory |
|---|---|---|
| **CSE-CIC-IDS2018** | [UNB CIC IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html) | `data/raw/` (10 CICFlowMeter CSVs) |
| **CICIDS2017** | [UNB CIC IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) | `data/cicids2017/MachineLearningCVE/` (8 CSVs) |
| **InSDN** | [UCD InSDN](https://aseados.ucd.ie/datasets/SDN/) | `data/insdn/InSDN_DatasetCSV/` (3 CSVs) |

Exact split fingerprints for strict 30 s time-bin partitioning (`group-splice-time30-known-stratified-v2`) are provided under `splits/cse_cic_ids2018/`:

- `known_time_group_plan_seed_{42,43,44}.json`: exact assignment of all 9,790 known 30 s time bins.
- `split_identity_seed42.json`: cryptographic SHA-256 row-ID digests (`feature_hash`, `train_row_ids_sha256`, `val_row_ids_sha256`, `known_test_row_ids_sha256`, `unknown_test_row_ids_sha256`) shared by GroupSpliceNet, all general baselines, RPM-Net, CADE, and EFC.
- `splits_and_preprocessing.json`: exact training-only median imputation, $\log(1+x)$ skew masks, and Z-score statistics.

---

## Summary of Main Results

### CSE-CIC-IDS2018 (Aligned Main Split, `seed=42`, Validation P95 Cutoff)

| Method | Pre-Rej Known F1 | Post-Rej Known F1 | AUROC | AUPR-OUT | Overall Unk. Recall (%) | 4-Class Macro Recall (%) | Known FRR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw Mahalanobis | 0.7217 | 0.7451 | 0.5059 | 0.0247 | 3.32 | -- | 4.86 |
| CE-MLP + MSP | 0.8716 | 0.6798 | 0.6083 | 0.0365 | 1.60 | -- | 4.57 |
| CE-MLP + MaxLogit | 0.8716 | 0.8679 | 0.4238 | 0.0204 | 3.18 | -- | 5.01 |
| CE-MLP + Energy | 0.8716 | 0.8679 | 0.4238 | 0.0204 | 3.18 | -- | 5.01 |
| CE-MLP + Mahalanobis | 0.8716 | 0.8674 | 0.5857 | 0.0366 | 3.34 | -- | 4.93 |
| CE-MLP + Deep kNN | 0.8716 | 0.8690 | 0.8609 | 0.1166 | 41.51 | **45.11** | 4.78 |
| RPM-Net (Fisher=1) | 0.8887 | **0.8892** | 0.5600 | 0.0272 | 0.15 | 0.40 | **0.67** |
| CADE (250-epoch CAE) | 0.8647 | 0.7762 | 0.6935 | 0.0395 | 1.04 | 1.01 | 5.35 |
| EFC (frozen, global P95) | 0.6188 | 0.6127 | 0.5446 | 0.0609 | 39.10 | 43.38 | 4.89 |
| **GroupSpliceNet (seed=42)** | **0.8916** | 0.8543 | **0.8617** | **0.5738** | **58.08** | 25.26 | 5.34 |
| GroupSpliceNet (3-seed mean ± std) | 0.8931 ± 0.0034 | 0.8715 ± 0.0164 | 0.8675 ± 0.0137 | 0.4987 ± 0.0941 | 62.40 ± 10.81 | 33.31 ± 15.97 | 5.24 ± 0.19 |

### Cross-Dataset Transfer & Training-Free Recalibration (Frozen Source Weights)

- **CSE-CIC-IDS2018 → CICIDS2017** (missing `Protocol`): Static zero-shot AUROC `0.5039` → Regime 1B benign-only `0.6912` (benign vs. unknown) / `0.6298` (all-known vs. unknown) → Regime 1 feature-space scale calibration **`0.6817`** (FRR `4.54%`).
- **CSE-CIC-IDS2018 → InSDN** (full 71 features, no target attack sub-labels): Static zero-shot AUROC `0.5005` → Regime 1B benign-only `0.7939` (benign vs. unknown) → Regime 2 self-assigned recalibration **`0.7879`** (macro AUROC `0.8052`, recall `24.94%`, FRR `3.95%`).

---

## Reproducing Experiments

- **Core GroupSpliceNet training (`seed=42`, `43`, `44`)**: `src/train_group_splice.py` (see `experiments/multiseed/start_lw5.sh`)
- **General OOD baselines**: `src/run_lw4_baselines.py`
- **Ablation studies**: `experiments/ablations/run_lw4_ablation.py` and `experiments/ablations/run_lw4_loss_ablations.py`
- **Inference-time calibration (Strategies A–D) & group attribution**: `experiments/calibration/evaluate_lw4_rejection.py`
- **SOTA baselines**:
  - RPM-Net: `experiments/sota/rpmnet/train_lw4_strict.py`
  - CADE: `experiments/sota/cade/train_cade_lw4_strict.py`
  - EFC: `experiments/sota/efc/fit_freeze_efc_lw4_strict.py` (install local `experiments/sota/efc` first via `pip install -e experiments/sota/efc`)
- **Cross-dataset transfer (CICIDS2017 & InSDN)**: `experiments/transfer/run_bc8.py` and `experiments/transfer/run_bc8_efc.py`

---

## Citation

If you use the GroupSpliceNet code, pretrained weights, split fingerprints, or evaluation scripts in your research or applications, **attribution and citation are required under the CC BY 4.0 license**（使用本仓库代码、预训练权重或数据集划分指纹时，须按 CC BY 4.0 协议要求署名并引用本论文）:

```bibtex
@article{li2026groupsplicenet,
  title   = {GroupSpliceNet: A Semantically Decoupled Prototypical Network for Open-Set Network Intrusion Detection},
  author  = {Li, Yituo and Gui, Chun and Huang, Bingxi and Mo, Guangliang and Gan, Yuhan and Jia, Tianhao},
  journal = {Computers \& Security (Preprint)},
  year    = {2026},
  url     = {https://github.com/liyituo/groupsplicenet}
}
```

---

## License & Third-Party Notices

Original GroupSpliceNet code, pretrained weights, split fingerprints, and documentation in this repository are licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** (see [`LICENSE`](LICENSE)). Under this license, any use, redistribution, or adaptation in academic publications, technical reports, or derivative software **must provide appropriate attribution and cite this paper** (see [Citation](#citation) and [`CITATION.cff`](CITATION.cff)). Third-party SOTA baseline implementations (`RPM-Net`, `CADE`, `EFC`) remain under their respective upstream licenses; see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
