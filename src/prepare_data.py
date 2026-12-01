"""数据清洗 CLI：标签普查 → 防泄漏划分 → 清洗产物落盘。

用法：
    # 1) 只做标签普查（不划分、不落大数组），用于确认真实标签拼写
    python prepare_data.py --dataset CICIDS2018 --data-dir data/raw --census

    # 2) 完整清洗：审计 + 分组划分 + 训练集拟合预处理 + 落盘
    python prepare_data.py --dataset CICIDS2018 --data-dir data/raw \
        --protocol A --out data/cleaned

本脚本不训练模型，也不读取未知测试标签做任何选择。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATASET_LABELS, ExperimentConfig, resolve_protocol
from dataset import (
    CICIDSDataModule,
    DataLeakageError,
    DatasetError,
    ProtocolUnavailableError,
    discover_csv_files,
    inspect_csv_header,
    _iter_normalized_rows,
)
from engine import save_data_artifacts, save_manifest_notice
from utils import configure_console_utf8, configure_logger, save_json


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CIC-IDS 数据清洗与防泄漏划分（不训练）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=("CICIDS2017", "CICIDS2018"), default="CICIDS2018")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/cleaned"))
    parser.add_argument("--protocol", choices=("A", "B", "C"), default="A")
    parser.add_argument("--rotation", type=int, default=0)
    parser.add_argument("--split-strategy", choices=("group", "random", "temporal"), default="group")
    parser.add_argument("--group-key", choices=("time", "feature"), default="time")
    parser.add_argument("--proxy-block-rows", type=int, default=4096)
    parser.add_argument("--group-time-bin-seconds", type=int, default=300)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--include-destination-port", action="store_true")
    parser.add_argument("--allow-missing-groups", action="store_true")
    parser.add_argument("--no-log1p", action="store_true")
    parser.add_argument("--min-val-per-class", type=int, default=2)
    parser.add_argument("--min-test-per-class", type=int, default=1)
    parser.add_argument("--census", action="store_true", help="只统计原始标签分布后退出。")
    parser.add_argument("--skip-arrays", action="store_true", help="只写审计，不落特征数组。")
    return parser.parse_args(argv)


def label_census(data_dir: Path, dataset: str) -> dict:
    """只扫描 Label 列，输出每个文件与全局的原始标签计数。

    用于在确定开集协议前核验真实标签拼写，避免靠猜测写类别表。
    """

    files = discover_csv_files(data_dir)
    global_counts: dict[str, int] = {}
    per_file: dict[str, dict[str, int]] = {}
    total_rows = 0
    ragged_total = 0
    for path in files:
        info = inspect_csv_header(path)
        stats = {
            "rows_total": 0,
            "rows_exact": 0,
            "rows_trailing_empty_trimmed": 0,
            "rows_padded_missing_fields": 0,
            "rows_dropped_ragged": 0,
            "ragged_examples": [],
        }
        counts: dict[str, int] = {}
        rows_seen = 0
        for chunk, _rows in _iter_normalized_rows(
            path,
            delimiter=info.delimiter,
            encoding=info.encoding,
            expected_columns=len(info.raw_headers),
            chunk_size=200_000,
            stats=stats,
        ):
            for record in chunk:
                label = record[info.label_index].strip()
                if label:
                    counts[label] = counts.get(label, 0) + 1
            rows_seen += len(chunk)
        per_file[path.name] = {
            "rows": rows_seen,
            "ragged": stats,
            "labels": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        }
        for key, value in counts.items():
            global_counts[key] = global_counts.get(key, 0) + value
        total_rows += rows_seen
        ragged_total += stats["rows_dropped_ragged"]

    # 尝试用配置的规范化规则映射，明确哪些标签属于当前数据集
    from config import canonicalize_label

    mapped: dict[str, str | None] = {
        label: canonicalize_label(label, dataset=dataset) for label in global_counts
    }
    known_set = set(DATASET_LABELS[dataset])
    return {
        "dataset": dataset,
        "files": [path.name for path in files],
        "total_rows": total_rows,
        "ragged_rows_dropped": ragged_total,
        "per_file": per_file,
        "global_counts": dict(sorted(global_counts.items(), key=lambda kv: -kv[1])),
        "canonical_mapping": mapped,
        "recognized": {k: v for k, v in mapped.items() if v is not None},
        "unrecognized": {k: v for k, v in mapped.items() if v is None},
        "canonical_in_dataset": sorted(
            {v for v in mapped.values() if v in known_set}
        ),
    }


def _save_cleaned_arrays(prepared, out_dir: Path) -> dict[str, str]:
    """把清洗后的特征与标签落盘，供后续训练直接复用。"""

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    npz_path = out_dir / "cleaned_splits.npz"
    np.savez(
        npz_path,
        X_train=prepared.X_train,
        y_train=prepared.y_train,
        X_val=prepared.X_val,
        y_val=prepared.y_val,
        X_known_test=prepared.X_known_test,
        y_known_test=prepared.y_known_test,
        X_unknown_test=prepared.X_unknown_test,
        y_unknown_names=np.asarray(prepared.y_unknown_names, dtype=str),
        known_classes=np.asarray(prepared.known_classes, dtype=str),
        unknown_classes=np.asarray(prepared.unknown_classes, dtype=str),
        feature_names=np.asarray(prepared.schema.feature_names, dtype=str),
        group_dims=np.asarray(prepared.schema.group_dims, dtype=np.int64),
        feature_hash=np.asarray([prepared.schema.feature_hash], dtype=str),
        scaler_mean=prepared.preprocessor.scaler_mean,
        scaler_scale=prepared.preprocessor.scaler_scale,
        median=prepared.preprocessor.median,
        log1p_mask=prepared.preprocessor.log1p_mask,
    )
    paths["cleaned_splits"] = str(npz_path)

    rows: list[dict] = []
    for split in ("train", "val", "test"):
        counts = prepared.class_counts["split_by_class"][split]
        for label, count in counts.items():
            rows.append({"split": split, "class": label, "count": int(count)})
    for label, count in prepared.class_counts["unknown_test_by_class"].items():
        rows.append({"split": "unknown_test", "class": label, "count": int(count)})
    counts_path = out_dir / "cleaned_class_counts.csv"
    pd.DataFrame(rows).to_csv(counts_path, index=False, encoding="utf-8-sig")
    paths["cleaned_class_counts"] = str(counts_path)
    return paths


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    args = _parse_args(argv)

    if args.census:
        logger = configure_logger("pge.census")
        logger.info("标签普查开始：%s", args.data_dir)
        report = label_census(args.data_dir, args.dataset)
        args.out.mkdir(parents=True, exist_ok=True)
        save_json(report, args.out / "label_census.json")
        print("\n=== 全局原始标签计数 ===")
        for label, count in report["global_counts"].items():
            canon = report["canonical_mapping"].get(label)
            flag = "OK " if canon else "?? "
            print(f"  {flag} {count:>10,d}  {label!r}  -> {canon!r}")
        print(f"\n总行数: {report['total_rows']:,d}  丢弃的损坏行: {report['ragged_rows_dropped']:,d}")
        print(f"报告: {args.out / 'label_census.json'}")
        return 0

    logger = configure_logger(
        "pge.prepare",
        log_file=args.out / "prepare_data.log",
    )
    seeds = list(dict.fromkeys(int(s) for s in args.seeds))
    if not seeds:
        raise SystemExit("至少需要一个 seed")

    print("\n=== 清洗与划分 ===")
    print(f"dataset={args.dataset} protocol={args.protocol} split={args.split_strategy}")
    print(f"seeds={seeds} data={args.data_dir} out={args.out}")

    summary: dict[str, object] = {
        "dataset": args.dataset,
        "protocol": args.protocol,
        "split_strategy": args.split_strategy,
        "seeds": seeds,
        "runs": [],
    }
    for seed in seeds:
        config = ExperimentConfig(
            dataset=args.dataset,
            data_dir=args.data_dir,
            output_dir=args.out,
            protocol=args.protocol,
            rotation=args.rotation,
            seed=seed,
            split_strategy=args.split_strategy,
            group_key=args.group_key,
            proxy_block_rows=args.proxy_block_rows,
            group_time_bin_seconds=args.group_time_bin_seconds,
            include_destination_port=args.include_destination_port,
            allow_missing_groups=args.allow_missing_groups,
            use_log1p=not args.no_log1p,
            min_val_per_class=args.min_val_per_class,
            min_test_per_class=args.min_test_per_class,
        )
        _, unknown, metadata = resolve_protocol(
            args.protocol, rotation=args.rotation, dataset=args.dataset
        )
        logger.info("seed=%d 协议=%s", seed, metadata)
        prepared = CICIDSDataModule(config, logger=logger).prepare()

        run_dir = args.out / f"seed_{seed}"
        save_data_artifacts(prepared, run_dir)
        save_manifest_notice(run_dir, config.is_synthetic)
        save_json(prepared.audit, run_dir / "data_audit.json")
        array_paths: dict[str, str] = {}
        if not args.skip_arrays:
            array_paths = _save_cleaned_arrays(prepared, args.out)

        counts = prepared.class_counts
        print("\n" + "-" * 90)
        print(f"seed={seed} 清洗完成")
        print(
            f"  train={counts['train_total']:,d}  val={counts['val_total']:,d}  "
            f"known_test={counts['known_test_total']:,d}  "
            f"unknown_test={counts['unknown_test_total']:,d}"
        )
        print(
            "  实际比例: "
            + ", ".join(
                f"{name}={prepared.audit['split']['achieved'][name]['ratio']:.4f}"
                for name in ("train", "val", "test")
            )
        )
        print(f"  特征数={prepared.schema.input_dim}  组维度={prepared.schema.group_dims}")
        print(f"  特征哈希={prepared.schema.feature_hash[:24]}...")
        leak = prepared.audit["leakage_audit"]
        print(f"  分组交集={leak['group_overlap']}")
        print(f"  精确重复交集={leak['exact_duplicate_feature_overlap']}")
        print(f"  防泄漏检查通过={leak['all_required_checks_passed']}")
        print(f"  分组类型={prepared.audit['grouping']['group_type']}")
        dedup = prepared.audit["deduplication"]
        print(
            f"  去重: 原始={dedup['rows_before_dedup']:,d} -> "
            f"保留={dedup['rows_after_dedup']:,d} "
            f"(同标签重复删除={dedup['same_label_exact_duplicates_removed']:,d}, "
            f"标签冲突删除={dedup['conflicting_label_rows_removed']:,d})"
        )
        anomaly = prepared.audit["feature_audit"]
        print(
            "  数值异常: "
            f"非数字={sum(anomaly['coercion_counts'].values()):,d} "
            f"Inf={sum(anomaly['inf_counts'].values()):,d} "
            f"负数={sum(anomaly['negative_counts'].values()):,d}"
        )
        print(
            "  log1p 特征数: "
            f"{len(anomaly['log1p_features'])} / {prepared.schema.input_dim}"
        )
        if array_paths:
            print(f"  清洗数组: {array_paths['cleaned_splits']}")
        print("-" * 90)

        summary["runs"].append(
            {
                "seed": seed,
                "split_counts": {
                    "train": counts["train_total"],
                    "val": counts["val_total"],
                    "known_test": counts["known_test_total"],
                    "unknown_test": counts["unknown_test_total"],
                },
                "achieved_ratios": {
                    name: prepared.audit["split"]["achieved"][name]["ratio"]
                    for name in ("train", "val", "test")
                },
                "feature_hash": prepared.schema.feature_hash,
                "group_type": prepared.audit["grouping"]["group_type"],
                "leakage_checks_passed": leak["all_required_checks_passed"],
                "array_paths": array_paths,
            }
        )
        del prepared

    args.out.mkdir(parents=True, exist_ok=True)
    save_json(summary, args.out / "prepare_summary.json")
    print(f"\n完成。汇总：{args.out / 'prepare_summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DatasetError, DataLeakageError, ProtocolUnavailableError) as exc:
        print(f"\n[ABORTED] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
