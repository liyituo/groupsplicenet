"""命令行参数与单模型实验编排。"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from config import DEFAULT_SEEDS, ExperimentConfig, canonicalize_label, resolve_protocol
from dataset import CICIDSDataModule, save_json
from engine import (
    RunResult,
    save_data_artifacts,
    save_manifest_notice,
    train_and_evaluate,
)
from reporting import write_reports
from utils import (
    configure_console_utf8,
    configure_logger,
    environment_metadata,
    resolve_device,
    save_json as util_save_json,
    seed_everything,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    data = parser.add_argument_group("data & open-set protocol")
    data.add_argument("--dataset", choices=("CICIDS2017", "CICIDS2018"), default="CICIDS2017")
    data.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    data.add_argument("--output-dir", type=Path, default=Path("outputs"))
    data.add_argument("--protocol", choices=("A", "B", "C"), default="A")
    data.add_argument("--rotation", type=int, default=0)
    data.add_argument("--known-classes", nargs="+", default=None)
    data.add_argument("--unknown-classes", nargs="+", default=None)
    data.add_argument(
        "--split-strategy",
        choices=("group", "random", "temporal"),
        default="group",
        help="group=严格分组；random=对照参考；temporal=需要时间元数据。",
    )
    data.add_argument(
        "--group-key",
        choices=("time", "feature"),
        default="time",
        help="feature：相同特征向量强制同组，阻断同特征跨 split 泄漏。",
    )
    data.add_argument("--seeds", nargs="+", type=int, default=None)
    data.add_argument("--smoke-test", action="store_true")
    data.add_argument("--include-destination-port", action="store_true")
    data.add_argument("--allow-missing-groups", action="store_true")
    data.add_argument("--no-log1p", action="store_true")
    data.add_argument("--proxy-block-rows", type=int, default=4096)
    data.add_argument("--group-time-bin-seconds", type=int, default=300)
    data.add_argument("--threshold-target", type=float, default=0.05)
    data.add_argument("--min-val-per-class", type=int, default=2)
    data.add_argument("--min-test-per-class", type=int, default=1)

    train = parser.add_argument_group("training")
    train.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    train.add_argument("--stage1-epochs", type=int, default=None)
    train.add_argument("--max-epochs", "--epochs", dest="max_epochs", type=int, default=None)
    train.add_argument("--stage1-patience", type=int, default=None)
    train.add_argument("--patience", type=int, default=None)
    train.add_argument(
        "--min-delta",
        type=float,
        default=None,
        help="Stage3 判定「新最佳」所需的最小 Macro-F1 提升；设 1e-3 可避免噪声重置早停计数。",
    )
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--learning-rate", type=float, default=None)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--no-amp", action="store_true")
    train.add_argument("--amp-dtype", choices=("auto", "fp16", "bf16"), default="auto")
    train.add_argument("--cpu-threads", type=int, default=None)
    train.add_argument("--deterministic", action="store_true")
    train.add_argument("--prototype-mode", choices=("single", "mixture"), default=None)
    train.add_argument("--num-subprototypes", type=int, default=None)
    train.add_argument("--lambda-balance", type=float, default=None)
    figures = train.add_mutually_exclusive_group()
    figures.add_argument("--figures", action="store_true")
    figures.add_argument("--no-figures", action="store_true")


def _canonicalize(values: Sequence[str] | None, kind: str) -> tuple[str, ...] | None:
    if values is None:
        return None
    resolved, bad = [], []
    for value in values:
        canon = canonicalize_label(value)
        (resolved if canon else bad).append(canon if canon else value)
    if bad:
        raise ValueError(f"{kind} 含无法识别的类别：{bad}")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{kind} 存在重复类别。")
    return tuple(resolved)


def build_config_and_paths(args: argparse.Namespace) -> tuple[ExperimentConfig, list[int], Path]:
    if args.smoke_test:
        seeds = [int(args.seeds[0])] if args.seeds else [42]
    elif args.seeds:
        seeds = [int(s) for s in args.seeds]
    else:
        seeds = list(DEFAULT_SEEDS)
    if len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("seeds 必须是非负且互不重复的整数。")

    known_override = _canonicalize(args.known_classes, "known classes")
    unknown_override = _canonicalize(args.unknown_classes, "unknown classes")
    known, unknown, protocol_meta = resolve_protocol(
        args.protocol,
        rotation=args.rotation,
        known_classes=known_override,
        unknown_classes=unknown_override,
        dataset=args.dataset,
    )

    if args.smoke_test:
        data_dir = PROJECT_ROOT / "data" / "processed" / "synthetic_smoke"
        stage1_epochs, max_epochs = 3, 6
        stage1_patience, patience = 3, 3
        batch_size, proxy_block_rows = 128, 1024
        make_figures = not args.no_figures
    else:
        data_dir = Path(args.data_dir)
        stage1_epochs, max_epochs = 10, 100
        stage1_patience, patience = 6, 12
        batch_size, proxy_block_rows = 512, args.proxy_block_rows
        make_figures = True
    if args.stage1_epochs is not None:
        stage1_epochs = args.stage1_epochs
    if args.max_epochs is not None:
        max_epochs = args.max_epochs
    if args.stage1_patience is not None:
        stage1_patience = args.stage1_patience
    if args.patience is not None:
        patience = args.patience
    if args.batch_size is not None:
        batch_size = args.batch_size
    if args.figures:
        make_figures = True
    if args.no_figures:
        make_figures = False

    config = ExperimentConfig(
        data_dir=data_dir,
        output_dir=Path(args.output_dir),
        dataset=args.dataset,
        protocol=args.protocol,
        rotation=args.rotation,
        known_classes=tuple(known),
        unknown_classes=tuple(unknown),
        seed=seeds[0],
        split_strategy=args.split_strategy,
        group_key=args.group_key,
        proxy_block_rows=proxy_block_rows,
        group_time_bin_seconds=args.group_time_bin_seconds,
        include_destination_port=args.include_destination_port,
        allow_missing_groups=args.allow_missing_groups,
        use_log1p=not args.no_log1p,
        min_val_per_class=args.min_val_per_class,
        min_test_per_class=args.min_test_per_class,
        stage1_epochs=stage1_epochs,
        max_epochs=max_epochs,
        stage1_patience=stage1_patience,
        patience=patience,
        early_stop_min_delta=args.min_delta if args.min_delta is not None else 0.0,
        batch_size=batch_size,
        learning_rate=args.learning_rate if args.learning_rate is not None else 1e-3,
        prototype_mode=args.prototype_mode if args.prototype_mode is not None else "single",
        num_subprototypes=args.num_subprototypes if args.num_subprototypes is not None else 8,
        lambda_balance=args.lambda_balance if args.lambda_balance is not None else 0.01,
        num_workers=args.num_workers,
        amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        cpu_threads=args.cpu_threads,
        deterministic=args.deterministic,
        device=args.device,
        threshold_target=args.threshold_target,
        threshold_targets=(0.01, 0.05, 0.10),
        smoke_test=args.smoke_test,
        make_figures=make_figures,
    )

    if config.is_synthetic:
        run_root = config.output_dir / "smoke" / config.experiment_stem
    else:
        run_root = config.output_dir / "experiments" / config.experiment_stem
    for sub in ("checkpoints", "metrics", "figures", "logs", "artifacts", "predictions"):
        (run_root / sub).mkdir(parents=True, exist_ok=True)
    save_manifest_notice(run_root, config.is_synthetic)
    util_save_json(
        {
            "model_name": "PGE_MiTA_ProtoNet",
            "protocol_resolution": protocol_meta,
            "config": config.to_dict(),
            "seeds": seeds,
            "environment": environment_metadata(seeds[0], config.deterministic),
            "synthetic_notice": (
                "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS"
                if config.is_synthetic else None
            ),
        },
        run_root / "logs" / "planned_experiment.json",
    )
    return config, seeds, run_root


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    configure_console_utf8()
    config, seeds, run_root = build_config_and_paths(args)
    logger = configure_logger(
        f"pge.mita.{config.protocol}.{config.split_strategy}",
        log_file=run_root / "logs" / "experiment.log",
    )
    if config.cpu_threads is not None:
        torch.set_num_threads(config.cpu_threads)
    logger.info("torch threads = %d", torch.get_num_threads())
    device = resolve_device(config.device)
    logger.info("device = %s", device)
    if config.is_synthetic:
        logger.warning("SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS")

    results: list[RunResult] = []
    hashes: set[str] = set()
    started = time.perf_counter()
    for index, seed in enumerate(seeds, start=1):
        cfg = dataclasses.replace(config, seed=seed)
        seed_everything(seed, cfg.deterministic)
        logger.info("[%d/%d] 准备数据 seed=%d", index, len(seeds), seed)
        prepared = CICIDSDataModule(cfg, logger=logger).prepare()
        save_data_artifacts(prepared, run_root / "artifacts" / f"seed_{seed}")
        hashes.add(prepared.schema.feature_hash)
        logger.info(
            "数据划分：train=%d val=%d known_test=%d unknown_test=%d | group_overlap=%s | dup_overlap=%s",
            prepared.X_train.shape[0], prepared.X_val.shape[0],
            prepared.X_known_test.shape[0], prepared.X_unknown_test.shape[0],
            prepared.audit["leakage_audit"]["group_overlap"],
            prepared.audit["leakage_audit"]["exact_duplicate_feature_overlap"],
        )
        result = train_and_evaluate(
            prepared, cfg, run_root, device, logger, make_figures=cfg.make_figures
        )
        results.append(result)
        del prepared
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(hashes) != 1:
        raise RuntimeError(f"跨 seed 特征 Schema 不一致：{sorted(hashes)}")
    reports = write_reports(results, config, run_root, seeds=seeds)
    duration = time.perf_counter() - started
    save_json(
        {
            "model_name": "PGE_MiTA_ProtoNet",
            "seeds": seeds,
            "completed_runs": len(results),
            "wall_clock_seconds": float(duration),
            "feature_hash": next(iter(hashes)),
            "data_source": config.data_source,
            "synthetic_notice": (
                "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS"
                if config.is_synthetic else None
            ),
            "test_used_for_selection": False,
            "unknown_used_for_training": False,
            "threshold_calibration": "known_validation_only_before_test",
        },
        run_root / "metrics" / "run_manifest.json",
    )
    logger.info("实验完成：%d runs，总耗时 %.1f 秒。输出：%s", len(results), duration, run_root)
    print(f"\n输出目录：{run_root}")
    return {"config": config, "seeds": seeds, "run_root": run_root, "results": results, "reports": reports}


__all__ = ["add_common_arguments", "build_config_and_paths", "run_experiment"]
