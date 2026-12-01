"""PGE_MiTA_ProtoNet 训练与评测入口。

示例：
    python train_and_eval.py --smoke-test
    python train_and_eval.py --dataset CICIDS2018 --data-dir ./data/raw --seeds 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cli_common import add_common_arguments, run_experiment
from dataset import DataLeakageError, DatasetError, ProtocolUnavailableError
from utils import configure_console_utf8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "PGE_MiTA_ProtoNet：协议语义分组 + MiTA 注意力 + 门控融合 + 证据原型，"
            "严格防泄漏的开集网络入侵检测。"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_console_utf8()
    args = build_parser().parse_args(argv)
    if not args.smoke_test and not Path(args.data_dir).exists():
        print(
            f"[ERROR] 数据路径不存在：{args.data_dir}\n"
            "没有真实 CSV 时请使用 --smoke-test。",
            file=sys.stderr,
        )
        return 2
    try:
        outcome = run_experiment(args)
    except (DatasetError, DataLeakageError, ProtocolUnavailableError, FileNotFoundError) as exc:
        print(f"[ABORTED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"[INVALID CONFIGURATION] {exc}", file=sys.stderr)
        return 2
    if outcome["config"].is_synthetic:
        print("SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
