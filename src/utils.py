"""可复现性、序列化与日志等通用工具。"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def configure_console_utf8() -> None:
    """尽早在 CLI 中设置 UTF-8 stdout/stderr，避免 Windows GBK 控制台乱码。

    文件日志始终使用 UTF-8；该设置不改变数据或评估协议。
    """

    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                # 某些被重定向的流不支持 reconfigure；保留原流而不静默改变结果。
                pass


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """固定 Python、NumPy、PyTorch 与 CUDA 随机源。

    deterministic=True 会开启 PyTorch 确定性算法并关闭 cuDNN benchmark。
    这会降低吞吐量，并可能使部分 CUDA 算子不可用；默认关闭，以性能和兼容性
    为先，但所有命令行脚本均提供 --deterministic 开关。
    """

    if seed < 0:
        raise ValueError("seed 必须为非负整数。")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
        except Exception as exc:  # pragma: no cover - 取决于 PyTorch/CUDA 版本
            raise RuntimeError(
                "无法开启严格确定性模式。请升级 PyTorch 或使用 --no-deterministic；"
                "禁止在实验记录中把非确定性运行标为严格可复现。"
            ) from exc
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def resolve_device(requested: str) -> torch.device:
    """解析 auto/cuda/cpu；请求 CUDA 但不可用时明确报错而不静默回退。"""

    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求使用 CUDA，但当前 PyTorch 未检测到可用 CUDA 设备。")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError("device 必须是 auto、cuda 或 cpu。")


def configure_logger(
    name: str,
    log_file: Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """创建不会重复注册 handler 的日志器。"""

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def save_json(data: Any, path: Path, *, indent: int = 2) -> None:
    """以 UTF-8 原子写出 JSON，避免中途失败留下半文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=indent, default=_json_default)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_metadata(seed: int, deterministic: bool) -> dict[str, Any]:
    """记录足以复现实验的环境信息。"""

    cuda_available = torch.cuda.is_available()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": package_version("pandas"),
        "scikit_learn": package_version("scikit-learn"),
        "torch": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(),
        "matplotlib": package_version("matplotlib"),
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_device_names": (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if cuda_available
            else []
        ),
        "seed": seed,
        "strict_determinism": deterministic,
    }


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def finite_tensor(tensor: torch.Tensor, name: str) -> None:
    """对训练中关键张量进行有限性检查，失败时给出明确诊断。"""

    if not torch.isfinite(tensor).all():
        finite = torch.isfinite(tensor).float().mean().item()
        raise FloatingPointError(
            f"张量 {name} 含 NaN/Inf（finite_ratio={finite:.6f}, "
            f"min={tensor.min().item() if tensor.numel() else 'empty'}）。"
            "已终止训练以避免保存损坏 checkpoint。"
        )


def finite_tensors(tensors: Mapping[str, torch.Tensor]) -> None:
    """合并有限性检查，正常路径只读取一次设备布尔值；错误时逐项诊断。"""

    if tensors and not bool(torch.stack([torch.isfinite(value).all() for value in tensors.values()]).all()):
        for name, value in tensors.items():
            finite_tensor(value, name)


def set_dataframe_seed(seed: int) -> None:
    """说明性占位：pandas 不使用独立随机源，划分由 NumPy/Torch 控制。"""

    np.random.seed(seed)


def maybe_mark_synthetic(root: Path, enabled: bool) -> None:
    """在合成实验输出目录中写入不可忽视的警示文件。"""

    if not enabled:
        return
    root.mkdir(parents=True, exist_ok=True)
    notice = (
        "SYNTHETIC_SMOKE_TEST — NOT REAL CICIDS2017 RESULTS\n"
        "本目录中所有数值都来自合成数据，仅用于验证代码路径。\n"
        "禁止把这些指标复制到任何论文表格或声称是 CIC-IDS2017 实验结果。\n"
    )
    (root / "SYNTHETIC_NOTICE.txt").write_text(notice, encoding="utf-8")
    marker = {
        "marker": "SYNTHETIC_SMOKE_TEST",
        "claim": "NOT REAL CICIDS2017 RESULTS",
        "paper_use": "PROHIBITED",
    }
    save_json(marker, root / "result_provenance.json")


def merge_nested_dict(*dicts: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for mapping in dicts:
        for key, value in mapping.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, Mapping):
                result[key] = merge_nested_dict(result[key], value)
            else:
                result[key] = value
    return result
