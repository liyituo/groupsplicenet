"""只评测已有 checkpoint，不重新训练。

用途：
    1. 训练被中断后，用 ``model_best.pt`` / ``model_last.pt`` 直接产出指标；
    2. 重算阈值或换 ``--threshold-target`` 复评，不必再等几个小时训练。

评测路径与训练结束后的评测完全一致（共用 ``engine.evaluate_loaded_model``），
阈值仍然只用已知验证集校准，且在任何测试集被读取前冻结。

示例：
    python evaluate_checkpoint.py --dataset CICIDS2018 \
        --data-dir data/raw --protocol A --split-strategy group \
        --group-time-bin-seconds 30 --seeds 42 --device cuda \
        --batch-size 4096 --no-figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cli_common import add_common_arguments, build_config_and_paths
from dataset import CICIDSDataModule, save_json
from engine import evaluate_loaded_model, load_checkpoint, save_data_artifacts
from model import MODEL_NAME, PGEMiTAProtoNet
from reporting import write_reports
from utils import (
    configure_console_utf8,
    configure_logger,
    resolve_device,
    seed_everything,
)

CHECKPOINT_CHOICES = ("model_best", "model_last", "stage2_initialized", "stage1_best")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="仅评测已有 PGE_MiTA_ProtoNet checkpoint（不训练）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--checkpoint-tag",
        choices=CHECKPOINT_CHOICES,
        default="model_best",
        help="checkpoints/seed_<seed>/ 下的文件名（不含 .pt）。",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="显式指定 checkpoint 路径；给定后忽略 --checkpoint-tag。",
    )
    return parser


def _prototype_meta(checkpoint_dir: Path) -> dict:
    path = checkpoint_dir / "stage2_prototype_init.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_console_utf8()
    config, seeds, run_root = build_config_and_paths(args)
    if len(seeds) != 1:
        raise SystemExit("evaluate_checkpoint.py 一次只支持一个 seed；请用 --seeds 指定单个值。")

    logger = configure_logger(
        f"pge.mita.eval.{config.protocol}.{config.split_strategy}",
        log_file=run_root / "logs" / "eval_only.log",
    )
    if config.cpu_threads is not None:
        torch.set_num_threads(config.cpu_threads)
    device = resolve_device(config.device)
    seed_everything(config.seed, config.deterministic)
    logger.info("仅评测模式 | model=%s | checkpoint=%s", MODEL_NAME, args.checkpoint or args.checkpoint_tag)

    checkpoint_dir = run_root / "checkpoints" / f"seed_{config.seed}"
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else checkpoint_dir / f"{args.checkpoint_tag}.pt"

    logger.info("准备数据 seed=%d", config.seed)
    prepared = CICIDSDataModule(config, logger=logger).prepare()
    save_data_artifacts(prepared, run_root / "artifacts" / f"seed_{config.seed}")
    loaders, _ = prepared.build_dataloaders(device)

    model = PGEMiTAProtoNet(
        group_dims=prepared.schema.group_dims,
        num_classes=prepared.num_classes,
        config=config,
    ).to(device)
    checkpoint = load_checkpoint(
        checkpoint_path, model, prepared, expected_known_classes=prepared.known_classes
    )
    logger.info(
        "已加载 checkpoint：stage=%s epoch=%s",
        checkpoint.get("stage"),
        checkpoint.get("epoch"),
    )

    stage_epoch = int(checkpoint.get("epoch", 0) or 0)
    result = evaluate_loaded_model(
        model,
        prepared,
        loaders,
        config,
        run_root,
        device,
        logger,
        stage1_epoch=0,
        stage3_epoch=stage_epoch,
        training_seconds=float(checkpoint.get("training_seconds", 0.0) or 0.0),
        prototype_meta=_prototype_meta(checkpoint_dir),
        history_frames=None,
        make_figures=config.make_figures,
        checkpoint_dir=checkpoint_dir,
    )

    reports = write_reports([result], config, run_root, seeds=[config.seed])
    save_json(
        {
            "model_name": MODEL_NAME,
            "mode": "eval_only",
            "checkpoint": str(checkpoint_path),
            "checkpoint_stage": checkpoint.get("stage"),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "seed": config.seed,
            "feature_hash": prepared.schema.feature_hash,
            "test_used_for_selection": False,
            "unknown_used_for_training": False,
            "threshold_calibration": "known_validation_only_before_test",
            "synthetic_notice": (
                "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS"
                if config.is_synthetic else None
            ),
        },
        run_root / "metrics" / "eval_only_manifest.json",
    )
    logger.info("仅评测完成：输出 %s", run_root)
    print(f"\n输出目录：{run_root}")
    return 0 if reports else 0


if __name__ == "__main__":
    raise SystemExit(main())
