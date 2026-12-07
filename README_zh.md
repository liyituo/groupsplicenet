# GroupSpliceNet：面向开集网络入侵检测的语义解耦原型网络

[English](README.md) | **简体中文** &nbsp; [![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](LICENSE)

本仓库为论文 **GroupSpliceNet** 的官方开源复现材料，完整包含核心模型与实验代码、全部预训练权重（含四项消融变体与 **RPM-Net**、**CADE**、**EFC** 以及 **Deep kNN / Mahalanobis / MSP / MaxLogit / Energy** 等对比基线）、严格 30 秒时间箱数据集划分指纹，以及支撑论文全部表格的原始评测日志。

<p align="center">
  <img src="docs/GroupSpliceNet_architecture.png" alt="GroupSpliceNet 总体架构图" width="95%"/>
</p>

## 项目简介

GroupSpliceNet 面向开集网络入侵检测（OS-IDS），围绕异质网络流特征中的三项关键难题展开设计：

1. **协议语义解耦的类别--组原型表示**：依据协议与行为语义将 71 维 CICFlowMeter 流统计特征划分为六个互斥子空间（`持续时间与流量规模`、`数据包长度特征`、`到达时间间隔 IAT`、`传输方向统计`、`TCP 状态与窗口`、`活跃与空闲时间`），为各组配置独立的轻量编码器与类别--组原型，隔离高方差流量规模特征与细微协议标志的相互干扰。推理阶段仅需 34,496 个参数与每条流 48 次原型距离计算。
2. **无需重复编码的跨类别单组交换正则化**：在语义分组粒度上构造保持组内协议一致性的跨类别局部扰动。利用加性距离下未替换组恒等抵消的数学性质，结合宿主原型与动态目标的梯度阻断以及供体前向表征复用，在无需额外前向编码的条件下强化局部异类边界排斥。
3. **非参数尺度对齐与单次前向组级归因**：基于已知验证集上的类别--组中位数与四分位距（IQR）统一各组距离尺度，无需外部近邻参考库与事后迭代搜索，即可在单次前向传播中同步输出未知拒识判决与精确的线性组级贡献占比 $r_g(\mathbf{x}) = a_g(\mathbf{x}) / S_A(\mathbf{x})$，并原生支持权重冻结条件下的免训练跨域重校准。

> **参数量与实现说明**：论文中报告的 **34,496 个实际推理参数**对应 `model.encoder`（六个语义组编码器共 31,424 个参数）与 `model.prototypes`（类别--组原型张量 3,072 个参数）。`GroupSpliceNet` 类中还保留了一个仅作诊断对照的可选探针模块 `model.predictor`（`GroupConditionalPredictor`，50,048 个参数），默认完全关闭（`lambda_fit=0.0`、`train_conditional_probe=False`，全部发布权重中均保持初始零值），不参与闭集分类、主开集评分（`unknown_score`）与语义组级归因。

---

## 仓库目录结构

```text
groupsplicenet/
├── src/                         # GroupSpliceNet 核心实现、通用 OOD 基线库与单元测试
│   ├── group_splice.py          # GroupSpliceNet 网络结构、单组交换损失与非参数校准
│   ├── group_splice_data.py     # 严格 30 秒时间箱划分与 6 语义组特征切分
│   ├── train_group_splice.py    # 主模型训练与评测入口
│   ├── run_lw4_baselines.py     # 通用 OOD 基线（Raw Mahalanobis、CE-MLP + MSP/MaxLogit/Energy/Mahalanobis/Deep kNN）
│   ├── baselines/               # CE-MLP 骨干网络与各类 OOD 后处理评分器
│   └── tests/                   # 单元测试与防泄漏审计测试
├── experiments/
│   ├── ablations/               # 四项消融实验脚本（随机分组、无紧致、无分离、无交换）
│   ├── calibration/             # 推理阶段校准策略 A–D 对比与组级归因审计
│   ├── multiseed/               # 多种子（43、44）独立 30 秒时间箱重划分评测脚本
│   ├── transfer/                # 跨数据集迁移与免训练重校准（CICIDS2017 与 InSDN）
│   └── sota/
│       ├── rpmnet/              # RPM-Net（Fisher=1，类别加权交叉熵 + 余弦退火）
│       ├── cade/                # CADE（250 轮对比自编码器 + MAD + Gumbel-Concrete 事后解释）
│       └── efc/                 # EFC（30 分位逆 Potts 模型，冻结源域模型包）
├── splits/
│   ├── cse_cic_ids2018/         # 精确 30 秒时间箱划分方案（seed 42/43/44）、SHA-256 行号指纹与特征模板
│   └── raw_datasets_manifest.json # 官方公开数据集链接、原始 CSV 文件名与精确字节大小清单
├── weights/                     # 直接随仓库托管的轻量权重（~7.6 MB）+ Release v1.0.0 目标路径
│   ├── groupsplicenet/          # 主划分 seed_42 与多种子 seed_43、seed_44
│   ├── ablations/               # no_compact、no_group_swap、no_prototype_separation、random_groups
│   ├── baselines/seed_42/       # CE-MLP 骨干与校准文件（Deep kNN/Mahalanobis 大体积冻结包见 Release v1.0.0）
│   └── sota/                    # rpmnet_seed42、cade_seed42_cae250、efc_seed42_frozen（EFC 冻结包见 Release v1.0.0）
├── results/                     # 支撑论文全部表格的原始权威评测 JSON
│   ├── main_seed42/
│   ├── multiseed/
│   ├── ablations/
│   ├── calibration_strategies/
│   └── transfer/
├── reproduction/                # 基于已发布冻结权重的独立纯评测复现记录（65/65 论文表格断言全部通过）
├── scripts/
│   ├── verify_paper_tables.py   # 一键基于 results/ JSON 复核论文全部核心指标
│   └── download_release_weights.py # 自动下载并 SHA-256 校验 Release v1.0.0 中的两份大体积权重包
├── docs/                        # 论文架构图
├── environment.json             # 服务器 Python / PyTorch / NumPy / scikit-learn 精确环境快照
├── MANIFEST.json                # 权重、划分、结果与 Release 资产的完整 SHA-256 校验清单
├── requirements.txt
├── CITATION.cff                 # GitHub 原生引用元数据（支持仓库右侧一键复制 BibTeX / APA）
├── LICENSE                      # 知识共享署名 4.0 国际许可协议（CC BY 4.0）
├── THIRD_PARTY_LICENSES.md      # 第三方基线代码与公开数据集许可说明
├── README.md                    # 英文说明文档
└── README_zh.md                 # 中文说明文档（当前文件）
```

---

## 快速开始

### 1. 环境配置

本代码已在 Python 3.12.3、PyTorch 2.x、NumPy、pandas 与 scikit-learn 环境下测试通过（精确包版本见 [`environment.json`](environment.json)）：

```bash
git clone https://github.com/liyituo/groupsplicenet.git
cd groupsplicenet
pip install -r requirements.txt
```

### 2. 一键核验论文全部表格（无需下载原始数据集）

论文全部核心实验的权威 JSON 结果均已提交至 `results/` 目录，直接运行以下命令即可完成 65 项核心指标断言核验：

```bash
python scripts/verify_paper_tables.py
```

该脚本自动核验 CSE-CIC-IDS2018 基准划分（`seed=42` 与 `seed=43/44`）、4 项消融变体、推理阶段校准策略 A–D、三大 SOTA 方法（RPM-Net、CADE、EFC）以及 CICIDS2017 与 InSDN 跨数据集迁移结果。基于冻结权重的完整独立纯评测复现报告亦可直接查阅 [`reproduction/README.md`](reproduction/README.md)。

### 3. 自动下载大体积预训练冻结包（Release `v1.0.0`）

所有轻量神经网络权重（`GroupSpliceNet` 三组随机种子、4 项消融模型、`CE-MLP`、`RPM-Net` 与 `CADE`）均**已直接包含在仓库 `weights/` 目录中**。

为保持 `git clone` 轻量快捷，两份超过 50 MB 的冻结包托管于 **GitHub Release `v1.0.0`**：

| Release 资产 | 压缩 / 原始大小 | 解压后目标路径 | SHA-256（资产校验值） |
|---|---:|---|---|
| `baselines_seed42_freeze_bundle.pt` | 62.77 MB | `weights/baselines/seed_42/freeze_bundle.pt` | `5c3bb3ae871e414d5ed08ee278db7bff98decd2a3ec868979b741e4a965a9ec6` |
| `efc_seed42_frozen_freeze_bundle.pkl.gz` | 30.09 MB（解压后 561.97 MB） | `weights/sota/efc_seed42_frozen/freeze_bundle.pkl` | `2a370f7539c445a692d64503857f655806005574d37a33713f3d335f3b38bb24` |

运行以下脚本即可自动下载、解压并完成 SHA-256 完整性校验：

```bash
python scripts/download_release_weights.py
```

---

## 数据集与严格划分指纹

由于原始公开数据集 CSV 体积超过 8 GB 且受第三方许可约束，本仓库**不直接再分发原始 CSV**。请从官方地址下载后，对照 [`splits/raw_datasets_manifest.json`](splits/raw_datasets_manifest.json) 核验文件名与字节大小：

| 数据集 | 官方获取地址 | 建议本地存放目录 |
|---|---|---|
| **CSE-CIC-IDS2018** | [UNB CIC IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html) | `data/raw/`（10 个 CICFlowMeter CSV） |
| **CICIDS2017** | [UNB CIC IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) | `data/cicids2017/MachineLearningCVE/`（8 个 CSV） |
| **InSDN** | [UCD InSDN](https://aseados.ucd.ie/datasets/SDN/) | `data/insdn/InSDN_DatasetCSV/`（3 个 CSV） |

严格 30 秒时间箱划分（`group-splice-time30-known-stratified-v2`）的精确指纹位于 `splits/cse_cic_ids2018/`：

- `known_time_group_plan_seed_{42,43,44}.json`：全部 9,790 个已知 30 秒时间箱的精确子集归属方案。
- `split_identity_seed42.json`：GroupSpliceNet、全部通用 OOD 基线与 RPM-Net、CADE、EFC 共同使用的 SHA-256 行号指纹（`feature_hash`、`train_row_ids_sha256`、`val_row_ids_sha256`、`known_test_row_ids_sha256`、`unknown_test_row_ids_sha256`）。
- `splits_and_preprocessing.json`：仅在已知训练集拟合的缺失中位数填补、非负高偏度字段 $\log(1+x)$ 掩码与 Z-score 标准化参数。

---

## 主要实验结果汇总

### CSE-CIC-IDS2018 基准划分（`seed=42`，验证集 P95 阈值）

| 模型方法 | 拒识前已知 F1 | 拒识后已知 F1 | AUROC | AUPR-OUT | 总体未知召回 (%) | 四类等权召回 (%) | 已知误拒 FRR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw Mahalanobis | 0.7217 | 0.7451 | 0.5059 | 0.0247 | 3.32 | -- | 4.86 |
| CE-MLP + MSP | 0.8716 | 0.6798 | 0.6083 | 0.0365 | 1.60 | -- | 4.57 |
| CE-MLP + MaxLogit | 0.8716 | 0.8679 | 0.4238 | 0.0204 | 3.18 | -- | 5.01 |
| CE-MLP + Energy | 0.8716 | 0.8679 | 0.4238 | 0.0204 | 3.18 | -- | 5.01 |
| CE-MLP + Mahalanobis | 0.8716 | 0.8674 | 0.5857 | 0.0366 | 3.34 | -- | 4.93 |
| CE-MLP + Deep kNN | 0.8716 | 0.8690 | 0.8609 | 0.1166 | 41.51 | **45.11** | 4.78 |
| RPM-Net (Fisher=1) | 0.8887 | **0.8892** | 0.5600 | 0.0272 | 0.15 | 0.40 | **0.67** |
| CADE (250 轮 CAE) | 0.8647 | 0.7762 | 0.6935 | 0.0395 | 1.04 | 1.01 | 5.35 |
| EFC（最小类能量，全局 P95） | 0.6188 | 0.6127 | 0.5446 | 0.0609 | 39.10 | 43.38 | 4.89 |
| **GroupSpliceNet (seed=42)** | **0.8916** | 0.8543 | **0.8617** | **0.5738** | **58.08** | 25.26 | 5.34 |
| GroupSpliceNet（三种子均值 ± 标准差） | 0.8931 ± 0.0034 | 0.8715 ± 0.0164 | 0.8675 ± 0.0137 | 0.4987 ± 0.0941 | 62.40 ± 10.81 | 33.31 ± 15.97 | 5.24 ± 0.19 |

### 跨数据集迁移与免训练非参数重校准（冻结源域权重）

- **CSE-CIC-IDS2018 → CICIDS2017**（缺失 `Protocol` 字段）：零样本静态迁移 AUROC `0.5039` → 设定 1B 仅良性无监督重校准 `0.6912`（仅良性对未知）/ `0.6298`（全已知对未知）→ 设定 1 特征空间尺度重校准 **`0.6817`**（已知误拒 `4.54%`）。
- **CSE-CIC-IDS2018 → InSDN**（完整 71 维特征，不使用目标攻击子类标签）：零样本静态迁移 AUROC `0.5005` → 设定 1B 仅良性无监督重校准 `0.7939`（仅良性对未知）→ 设定 2 输入分布对齐与自归类重校准 **`0.7879`**（四类宏平均 AUROC `0.8052`，未知召回 `24.94%`，已知误拒 `3.95%`）。

---

## 复现实验脚本索引

- **GroupSpliceNet 主模型与多种子训练（`seed=42, 43, 44`）**：`src/train_group_splice.py`（多种子启动脚本见 `experiments/multiseed/start_lw5.sh`）
- **通用 OOD 检测基线**：`src/run_lw4_baselines.py`
- **四项消融实验**：`experiments/ablations/run_lw4_ablation.py` 与 `experiments/ablations/run_lw4_loss_ablations.py`
- **推理阶段校准策略 A–D 与组级归因审计**：`experiments/calibration/evaluate_lw4_rejection.py`
- **三大 SOTA 对比方法**：
  - RPM-Net：`experiments/sota/rpmnet/train_lw4_strict.py`
  - CADE：`experiments/sota/cade/train_cade_lw4_strict.py`
  - EFC：`experiments/sota/efc/fit_freeze_efc_lw4_strict.py`（运行前请先执行 `pip install -e experiments/sota/efc`）
- **跨数据集迁移评测（CICIDS2017 与 InSDN）**：`experiments/transfer/run_bc8.py` 与 `experiments/transfer/run_bc8_efc.py`

---

## 引用方式

若您在学术论文、技术报告或衍生项目中使用了本仓库的 GroupSpliceNet 代码、预训练权重、数据集划分指纹或评测脚本，**根据 CC BY 4.0 许可协议，您必须给出适当署名并引用本论文**（亦可点击 GitHub 仓库右侧栏 **Cite this repository** 直接复制）：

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

## 开源协议与第三方声明

本仓库中 GroupSpliceNet 原创代码、预训练权重、划分指纹及文档均采用 **知识共享署名 4.0 国际许可协议（Creative Commons Attribution 4.0 International, CC BY 4.0）** 发布（详见 [`LICENSE`](LICENSE)）。任何使用、分发或改编均须保留版权与署名说明并引用本论文（详见 [引用方式](#引用方式) 与 [`CITATION.cff`](CITATION.cff)）。第三方 SOTA 基线实现（`RPM-Net`、`CADE`、`EFC`）仍遵循其各自上游开源协议，详见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)。
