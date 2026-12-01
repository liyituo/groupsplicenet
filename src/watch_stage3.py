#!/usr/bin/env python3
"""Stage3 看门狗：平台期止损 + 指标落盘后关机（外部进程，不改进训练代码）。

判据与动作：
    1. 训练到 STOP_EPOCH 轮时，若历史最佳 Macro-F1 仍低于 TARGET_F1，
       终止训练并用 model_best.pt 转入「只评测」模式；
    2. 一旦发现本次运行产出的完成标记（run_manifest.json 或
       eval_only_manifest.json 且 mtime 晚于看门狗启动时间），说明指标
       已经全部写入磁盘，则同步磁盘并执行 ``shutdown -h +1`` 关闭实例；
    3. 训练进程异常消失且没有新指标文件时，**不关机**，保留现场排错。

用法：
    nohup python3 watch_stage3.py > logs/watch_stage3.log 2>&1 &
环境变量：STOP_EPOCH / TARGET_F1 / POLL_SECONDS / POST_WAIT_SECONDS / SHUTDOWN=0
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from pathlib import Path

PROJ = Path("/root/autodl-tmp/PGE-ProtoNet")
CODE = PROJ / "code"
LOG = PROJ / "logs" / "train.log"
RUN_ROOT = CODE / "outputs" / "experiments" / "CICIDS2018_A_group"
PYTHON = "/root/miniconda3/bin/python"

STOP_EPOCH = int(os.environ.get("STOP_EPOCH", "42"))
TARGET_F1 = float(os.environ.get("TARGET_F1", "0.9154"))
POLL_SECONDS = int(os.environ.get("POLL_SECONDS", "120"))
POST_WAIT_SECONDS = int(os.environ.get("POST_WAIT_SECONDS", "2400"))
SHUTDOWN_ENABLED = os.environ.get("SHUTDOWN", "1") != "0"
SHUTDOWN_DELAY_MINUTES = int(os.environ.get("SHUTDOWN_DELAY_MINUTES", "1"))

MANIFESTS = (
    RUN_ROOT / "metrics" / "run_manifest.json",
    RUN_ROOT / "metrics" / "eval_only_manifest.json",
)
PATTERN = re.compile(r"Stage3 (\d+)/\d+ \|.*macroF1=([0-9.]+)")

START_TS = time.time()
BASELINE = START_TS - 120.0


def log(message: str) -> None:
    print(f"[watchdog {time.strftime('%H:%M:%S')}] {message}", flush=True)


def training_pids() -> list[int]:
    out = subprocess.run(
        ["pgrep", "-f", "train_and_eval.py"], capture_output=True, text=True
    )
    return [int(x) for x in out.stdout.split()]


def eval_pids() -> list[int]:
    out = subprocess.run(
        ["pgrep", "-f", "evaluate_checkpoint.py"], capture_output=True, text=True
    )
    return [int(x) for x in out.stdout.split()]


def parse_log() -> list[tuple[int, float]]:
    if not LOG.exists():
        return []
    text = LOG.read_text(encoding="utf-8", errors="replace")
    return [(int(epoch), float(f1)) for epoch, f1 in PATTERN.findall(text)]


def fresh_manifest() -> Path | None:
    for path in MANIFESTS:
        try:
            if path.exists() and path.stat().st_mtime >= BASELINE:
                return path
        except OSError:
            continue
    return None


def wait_dead(pids: list[int], timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not any(Path(f"/proc/{p}").exists() for p in pids):
            return
        time.sleep(2.0)


def launch_eval() -> None:
    cmd = [
        PYTHON, "-u", "evaluate_checkpoint.py",
        "--dataset", "CICIDS2018",
        "--data-dir", str(PROJ / "data" / "raw"),
        "--protocol", "A",
        "--split-strategy", "group",
        "--group-time-bin-seconds", "30",
        "--seeds", "42",
        "--device", "cuda",
        "--batch-size", "4096",
        "--no-figures",
    ]
    out_path = PROJ / "logs" / "eval_only.log"
    with out_path.open("ab") as fh:
        subprocess.Popen(
            cmd, cwd=str(CODE), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True
        )
    log(f"已启动只评测：{' '.join(cmd)} -> {out_path}")


def schedule_shutdown(manifest: Path) -> None:
    marker = PROJ / "logs" / "shutdown_scheduled.txt"
    if not SHUTDOWN_ENABLED:
        log(f"SHUTDOWN=0，跳过关机（指标已就绪：{manifest}）")
        return
    message = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} 指标已落盘：{manifest}\n"
        f"执行 shutdown -h +{SHUTDOWN_DELAY_MINUTES}\n"
    )
    log(message.strip())
    try:
        marker.write_text(message, encoding="utf-8")
    except OSError:
        pass
    subprocess.run(["sync"], check=False)
    for argv in (
        ["shutdown", "-h", f"+{SHUTDOWN_DELAY_MINUTES}"],
        ["poweroff"],
    ):
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0:
            log(f"关机命令已提交：{' '.join(argv)}")
            return
        log(f"关机命令失败：{' '.join(argv)} -> {result.stderr.strip()}")
    log("所有关机命令均失败，实例保持运行，请手动关机。")


def main() -> int:
    log(
        f"启动：stop_epoch={STOP_EPOCH} target_f1={TARGET_F1} poll={POLL_SECONDS}s "
        f"shutdown={'on' if SHUTDOWN_ENABLED else 'off'} manifest={RUN_ROOT}"
    )
    eval_launched = False
    eval_launched_at = 0.0
    empty_since: float | None = None

    while True:
        manifest = fresh_manifest()
        if manifest is not None:
            log(f"检测到完成标记（指标已写盘）：{manifest}")
            time.sleep(15.0)
            schedule_shutdown(manifest)
            return 0

        pids = training_pids()
        if not pids:
            if not eval_launched:
                if empty_since is None:
                    empty_since = time.time()
                    log("训练进程已不在，先等 180 秒确认是否为正常收尾。")
                elif time.time() - empty_since > 180.0:
                    log("训练进程消失且始终没有新指标文件 → 不关机，保留现场。")
                    return 1
            else:
                if eval_pids():
                    pass
                elif time.time() - eval_launched_at > POST_WAIT_SECONDS:
                    log("只评测进程已退出但没有生成完成标记 → 不关机，保留现场。")
                    return 1
            time.sleep(POLL_SECONDS)
            continue

        empty_since = None
        rows = parse_log()
        if not rows:
            time.sleep(POLL_SECONDS)
            continue

        best_epoch, best_f1 = max(rows, key=lambda row: row[1])
        last_epoch = rows[-1][0]
        log(f"last_epoch={last_epoch} best={best_f1:.4f}@{best_epoch} target={TARGET_F1}")

        if last_epoch >= STOP_EPOCH and best_f1 < TARGET_F1:
            log(
                f"触发判据：epoch {last_epoch} 最佳仍为 {best_f1:.4f} < {TARGET_F1}，"
                "终止训练并转评测。"
            )
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            wait_dead(pids)
            time.sleep(10.0)
            launch_eval()
            eval_launched = True
            eval_launched_at = time.time()
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
