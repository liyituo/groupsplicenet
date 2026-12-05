from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import (
    ALL_CICIDS2017_LABELS,
    GROUP_FEATURES,
    GROUP_ORDER,
    ExperimentConfig,
    canonicalize_label,
    normalize_label_text,
    resolve_protocol,
)
from dataset import (
    CICIDSDataModule,
    DataLeakageError,
    DatasetError,
    FeaturePreprocessor,
    FeatureSchema,
    _build_group_ids,
    _group_aware_split,
    _temporal_split,
    build_feature_schema,
    deduplicate_and_report,
    inspect_csv_header,
)


def test_label_normalization_handles_unicode_spacing_and_case() -> None:
    variants = [
        "Web Attack – Brute Force",
        "Web Attack — Brute Force",
        "Web Attack � Brute Force",
        "  WEB   ATTACK - BRUTE   FORCE ",
    ]
    for value in variants:
        assert canonicalize_label(value) == "Web Attack-Brute Force"
    assert canonicalize_label("FTP Patator") == "FTP-Patator"
    assert canonicalize_label(" Not An Attack ") is None
    assert normalize_label_text("DoS Slowhttptest") == "dos slowhttptest"


def test_all_protocol_labels_are_recognized() -> None:
    for label in ALL_CICIDS2017_LABELS:
        assert canonicalize_label(label) == label


def test_feature_registry_groups_are_unique_and_nonempty() -> None:
    seen: dict[str, str] = {}
    for group in GROUP_ORDER:
        assert GROUP_FEATURES[group], f"{group} 不得为空"
        for feature in GROUP_FEATURES[group]:
            assert feature not in seen, f"{feature} 同时出现在 {seen.get(feature)} 与 {group}"
            seen[feature] = group
    assert "Protocol" in GROUP_FEATURES["tcp_flags_window"]


def test_protocol_b_rotation_disjoint_and_stable() -> None:
    known, unknown, meta = resolve_protocol("B", rotation=1)
    assert not set(known).intersection(unknown)
    assert "Heartbleed" in unknown
    assert meta["rotation"] == 1
    with pytest.raises(ValueError):
        resolve_protocol("B", rotation=99)


def test_schema_order_hash_and_compatibility() -> None:
    available = {
        group: list(GROUP_FEATURES[group])
        for group in GROUP_ORDER
    }
    schema, audit = build_feature_schema(available, include_destination_port=False)
    assert schema.input_dim == sum(len(values) for values in available.values())
    assert schema.feature_hash == FeatureSchema.compute_hash(schema.feature_names)
    schema.assert_compatible(schema.to_dict())
    changed = list(schema.feature_names)
    changed[0], changed[1] = changed[1], changed[0]
    with pytest.raises(ValueError, match="特征顺序"):
        schema.assert_compatible(
            {
                "feature_names": changed,
                "feature_hash": FeatureSchema.compute_hash(changed),
            }
        )
    assert audit["protocol_feature_absent"] is False


def test_preprocessor_fits_only_supplied_training_statistics() -> None:
    train = np.asarray(
        [
            [0.0, -1.0, 1.0],
            [1.0, 0.0, np.nan],
            [2.0, 2.0, 3.0],
            [100.0, 3.0, 4.0],
            [200.0, 4.0, 5.0],
            [np.inf, 5.0, 6.0],
        ],
        dtype=np.float32,
    )
    config = ExperimentConfig(use_log1p=True, log1p_mode="auto", log1p_skew_threshold=0.1)
    preprocessor, summary = FeaturePreprocessor.fit(
        train, ("skewed_nonnegative", "has_negative", "with_missing"), config
    )
    assert preprocessor.median[0] == 2.0
    assert bool(preprocessor.log1p_mask[0]) is True
    assert not preprocessor.log1p_mask[1]
    assert summary["fit_summary"]["fit_split"] == "known_training_only"
    assert summary["fit_summary"]["unknown_samples_used_for_fit"] == 0
    assert summary["fit_summary"]["n_inf_before_fit"] == 1
    validation = np.asarray([[np.nan, -10.0, 2.0], [-10.0, 1.0, 3.0]], dtype=np.float32)
    transformed, report = preprocessor.transform(validation, "known_val")
    assert np.isfinite(transformed).all()
    assert report["median_imputed_nan_values"] >= 1
    # 训练非负而验证出现负数时，不得直接 log1p；显式用训练中位数填补。
    assert report["negative_values_imputed_before_log1p"] >= 1


def test_preprocessor_rejects_all_missing_feature() -> None:
    train = np.asarray([[np.nan, 1.0], [np.nan, 2.0]], dtype=np.float32)
    config = ExperimentConfig()
    with pytest.raises(DatasetError, match="没有任何有限值"):
        FeaturePreprocessor.fit(train, ("all_missing", "ok"), config)


def test_deduplication_and_label_conflict_reporting() -> None:
    frame = pd.DataFrame(
        {
            "a": [1.0, 1.0, 2.0, 2.0, 3.0],
            "b": [4.0, 4.0, 5.0, 5.0, 6.0],
            "_label_canonical": ["BENIGN", "BENIGN", "Bot", "DDoS", "DDoS"],
        }
    )
    cleaned, audit = deduplicate_and_report(frame, ["a", "b"], conflict_policy="drop")
    assert len(cleaned) == 2  # 1 个同标签重复被删，冲突组的两行全部删除，剩余 2 行
    assert audit["same_label_exact_duplicates_removed"] == 1
    assert audit["conflicting_label_rows_removed"] == 2
    assert audit["conflicting_feature_groups"] == 1
    assert set(cleaned["_label_canonical"]) == {"BENIGN", "DDoS"}

    with pytest.raises(DataLeakageError, match="相同去重键"):
        deduplicate_and_report(frame, ["a", "b"], conflict_policy="error")


def test_group_aware_split_is_group_disjoint_and_covers_classes() -> None:
    labels = np.repeat(np.arange(3, dtype=np.int64), 100)
    group_ids = np.asarray([f"g{i // 10:03d}" for i in range(300)], dtype=object)
    config = ExperimentConfig(seed=7, min_val_per_class=2, min_test_per_class=2)
    positions, info = _group_aware_split(group_ids, labels, 3, config)
    all_positions = np.concatenate([positions["train"], positions["val"], positions["test"]])
    assert len(all_positions) == len(labels)
    assert len(np.unique(all_positions)) == len(labels)
    group_sets = {
        split: set(group_ids[subset].tolist()) for split, subset in positions.items()
    }
    assert not group_sets["train"] & group_sets["val"]
    assert not group_sets["train"] & group_sets["test"]
    assert not group_sets["val"] & group_sets["test"]
    for split in ("train", "val", "test"):
        counts = np.bincount(labels[positions[split]], minlength=3)
        assert np.all(counts > 0), (split, counts)
    assert info["num_groups"] == 30


def test_temporal_split_uses_timestamp_bins_and_keeps_groups_disjoint() -> None:
    groups = 60
    per_group = 5
    row_count = groups * per_group
    frame = pd.DataFrame(
        {
            "_source_file": ["capture.csv"] * row_count,
            "_source_row": np.arange(row_count),
            "_timestamp": np.repeat(
                pd.date_range("2017-07-03", periods=groups, freq="5min"), per_group
            ),
        }
    )
    labels = np.tile(np.asarray([0, 1, 2, 0, 1], dtype=np.int64), groups)
    config = ExperimentConfig(
        split_strategy="temporal",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        min_val_per_class=1,
        min_test_per_class=1,
    )
    group_ids, metadata = _build_group_ids(frame, np.arange(row_count), config)
    assert len(np.unique(group_ids)) == groups
    assert metadata["group_type"] == "source_file_plus_timestamp_bins"
    positions, info = _temporal_split(
        group_ids, labels, frame["_timestamp"], 3, config
    )
    assert sum(len(value) for value in positions.values()) == row_count
    assert info["group_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    group_sets = {
        split: set(group_ids[value].tolist()) for split, value in positions.items()
    }
    assert not group_sets["train"] & group_sets["val"]
    assert not group_sets["train"] & group_sets["test"]
    assert not group_sets["val"] & group_sets["test"]
    assert all(np.bincount(labels[value], minlength=3).min() > 0 for value in positions.values())
    # 70/15/15 的样本比例可近似达到（每个时间 Group 有 5 个样本）。
    assert abs(len(positions["train"]) / row_count - 0.70) <= 0.05


def test_ragged_rows_with_trailing_comma_do_not_shift_columns(tmp_path: Path) -> None:
    """回归测试：行尾多余逗号不得导致整列错位（标签被读成别的字段）。

    pandas 在首行字段数多于表头时会静默推断 index 并整体错位一列，
    导致标签列被读成特征值且不报错。这里必须正确裁剪并记录。
    """

    path = tmp_path / "trailing_comma.csv"
    header = (
        "Flow Duration,Total Fwd Packets,Fwd Packet Length Mean,Flow IAT Mean,"
        "Fwd Packets/s,SYN Flag Count,Init_Win_bytes_forward,Protocol,Active Mean,"
        "Idle Mean,Label\n"
    )
    lines = [header]
    for index in range(40):
        label = ["BENIGN", "DoS Hulk", "DDoS", "PortScan"][index % 4]
        row = f"{index},{10 + index},12.5,0.0,1.0,1,8192,6,0.0,0.0,{label}"
        if index % 5 == 0:
            row += ","  # 尾部多余逗号 -> 字段数比表头多 1
        lines.append(row + "\n")
    path.write_text("".join(lines), encoding="utf-8")

    config = ExperimentConfig(
        data_dir=tmp_path,
        output_dir=tmp_path / "out",
        known_classes=["BENIGN", "DoS Hulk", "DDoS", "PortScan"],
        unknown_classes=["Bot"],
        proxy_block_rows=5,
        min_val_per_class=1,
        min_test_per_class=1,
    )
    prepared = CICIDSDataModule(config).prepare()
    ragged = prepared.audit["file_audits"][0]["ragged_rows"]
    assert ragged["rows_total"] == 40
    assert ragged["rows_exact"] + ragged["rows_trailing_empty_trimmed"] == 40
    assert ragged["rows_trailing_empty_trimmed"] == 8
    assert ragged["rows_dropped_ragged"] == 0
    # 标签必须被正确解析为类别，而不是特征值。
    counts = prepared.audit["raw_label_counts"]
    assert set(counts) == {"BENIGN", "DoS Hulk", "DDoS", "PortScan"}
    assert sum(counts.values()) == 40
    assert prepared.audit["rows_with_unrecognized_label"] == 0


def test_misaligned_columns_raise_instead_of_silent_corruption(tmp_path: Path) -> None:
    """表头与数据列数永久不一致时必须显式报错，禁止静默错位。"""

    path = tmp_path / "misaligned.csv"
    header = (
        "Flow Duration,Total Fwd Packets,Fwd Packet Length Mean,Flow IAT Mean,"
        "Fwd Packets/s,SYN Flag Count,Init_Win_bytes_forward,Protocol,Active Mean,"
        "Idle Mean,Label\n"
    )
    lines = [header]
    for index in range(20):
        # 每行多出一个非空字段，无法安全裁剪 -> 视为损坏行并最终报错。
        lines.append(f"{index},10,12.5,0.0,1.0,1,8192,6,0.0,0.0,BENIGN,EXTRA{index}\n")
    path.write_text("".join(lines), encoding="utf-8")
    config = ExperimentConfig(
        data_dir=tmp_path,
        output_dir=tmp_path / "out",
        known_classes=["BENIGN"],
        unknown_classes=["Bot"],
        proxy_block_rows=2,
    )
    with pytest.raises(DatasetError, match="没有属于当前协议的类别样本"):
        CICIDSDataModule(config).prepare()


def test_group_split_matches_target_ratios_and_varies_with_seed() -> None:
    """Group split 必须逼近 70/15/15，且不同 seed 产生不同划分。"""

    rng = np.random.default_rng(0)
    num_groups, per_group = 120, 20
    labels: list[int] = []
    group_ids: list[str] = []
    for group_index in range(num_groups):
        labels.extend(
            rng.choice(4, size=per_group, p=[0.5, 0.2, 0.2, 0.1]).tolist()
        )
        group_ids.extend([f"g{group_index:04d}"] * per_group)
    labels_array = np.asarray(labels, dtype=np.int64)
    groups_array = np.asarray(group_ids, dtype=object)

    train_sets: dict[int, set[int]] = {}
    for seed in (42, 43, 44):
        config = ExperimentConfig(
            seed=seed, min_val_per_class=2, min_test_per_class=2
        )
        positions, _ = _group_aware_split(groups_array, labels_array, 4, config)
        ratios = {
            name: len(value) / labels_array.size for name, value in positions.items()
        }
        assert ratios["train"] == pytest.approx(0.70, abs=0.02)
        assert ratios["val"] == pytest.approx(0.15, abs=0.02)
        assert ratios["test"] == pytest.approx(0.15, abs=0.02)
        # 每个已知类在三个 split 中都必须有样本。
        for name in ("train", "val", "test"):
            counts = np.bincount(labels_array[positions[name]], minlength=4)
            assert np.all(counts > 0), (seed, name, counts)
        train_sets[seed] = set(positions["train"].tolist())

    # 不同 seed 必须给出不同的划分（否则多 seed 只是重复同一实验）。
    assert train_sets[42] != train_sets[43]
    assert train_sets[43] != train_sets[44]


def test_group_split_respects_group_indivisibility_with_pure_groups() -> None:
    """类别纯净的组（不可拆分）时，比例只能受组约束限制，且不得跨 split。"""

    labels: list[int] = []
    group_ids: list[str] = []
    for class_index in range(4):
        for group_index in range(10):
            labels.extend([class_index] * 10)
            group_ids.extend([f"c{class_index}_g{group_index:03d}"] * 10)
    labels_array = np.asarray(labels, dtype=np.int64)
    groups_array = np.asarray(group_ids, dtype=object)
    config = ExperimentConfig(seed=42, min_val_per_class=2, min_test_per_class=1)
    positions, info = _group_aware_split(groups_array, labels_array, 4, config)
    group_sets = {
        name: set(groups_array[value].tolist()) for name, value in positions.items()
    }
    assert not group_sets["train"] & group_sets["val"]
    assert not group_sets["train"] & group_sets["test"]
    assert not group_sets["val"] & group_sets["test"]
    for name in ("train", "val", "test"):
        counts = np.bincount(labels_array[positions[name]], minlength=4)
        assert np.all(counts > 0), (name, counts)
    ratios = {name: len(value) / labels_array.size for name, value in positions.items()}
    assert ratios["train"] == pytest.approx(0.70, abs=0.02)


def test_inspect_csv_header_detects_duplicate_columns(tmp_path: Path) -> None:
    path = tmp_path / "duplicate_header.csv"
    header = [
        "Flow Duration",
        "Total Fwd Packets",
        "Fwd Header Length",
        "Fwd Header Length",
        "Label",
        "Fwd Avg Bytes/Bulk",
    ]
    rows = [
        ["1", "2", "40", "40", "BENIGN", "0"],
        ["3", "4", "40", "41", "BENIGN", "0"],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    info = inspect_csv_header(path)
    assert any(len(group) >= 2 and 2 in group and 3 in group for group in info.duplicate_groups)
    assert "Fwd Avg Bytes/Bulk" in info.ungrouped_headers
    assert info.label_index == 4


def test_end_to_end_synthetic_group_split_isolates_unknown(tmp_path: Path) -> None:
    config = ExperimentConfig(
        smoke_test=True,
        data_dir=tmp_path / "synthetic_data",
        output_dir=tmp_path / "outputs",
        smoke_samples_per_class=18,
        smoke_unknown_samples_per_class=6,
        batch_size=32,
    )
    prepared = CICIDSDataModule(config).prepare()
    assert prepared.X_train.shape[1] == prepared.schema.input_dim
    assert np.isfinite(prepared.X_train).all()
    assert np.isfinite(prepared.X_val).all()
    assert np.isfinite(prepared.X_known_test).all()
    assert np.isfinite(prepared.X_unknown_test).all()
    assert prepared.audit["leakage_audit"]["all_required_checks_passed"]
    assert prepared.audit["leakage_audit"]["group_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }
    assert prepared.audit["leakage_audit"]["exact_duplicate_feature_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
        "known_unknown": 0,
    }
    assert set(prepared.y_unknown_names.tolist()) == set(prepared.unknown_classes)
    assert set(prepared.y_train.tolist()).issubset(set(range(prepared.num_classes)))
    assert prepared.audit["deduplication"]["rows_after_dedup"] < prepared.audit["deduplication"]["rows_before_dedup"]
    assert prepared.audit["deduplication"]["same_label_exact_duplicates_removed"] > 0
    assert prepared.audit["rows_with_configured_excluded_label"] > 0
    assert prepared.preprocessor.fit_summary["fit_split"] == "known_training_only"
    assert prepared.preprocessor.fit_summary["unknown_samples_used_for_fit"] == 0
    assert prepared.audit["unknown_isolation"]["unknown_never_in_train"]
    for split in ("train", "val", "test"):
        assert len(prepared.split_positions[split]) > 0
    manifest = prepared.manifest
    assert not set(
        manifest.loc[manifest["split"] == "train", "label"]
    ).intersection(prepared.unknown_classes)
    assert (tmp_path / "synthetic_data" / "SYNTHETIC_DATA_NOTICE.txt").exists()
