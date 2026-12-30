"""Measure held-out action error for each saved checkpoint of one train run.

Detached watcher: waits for a complete checkpoint, runs heldout_action_error.py
with batch size 1, and exits after training ends and every saved checkpoint is
measured. Does not start rollout evaluation and does not stop training.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "metrics" / "heldout"
SCRIPT = ROOT / "scripts" / "heldout_action_error.py"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.is_file():
        return False
    try:
        state = stat_path.read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def trainer_alive(pid_file: Path) -> bool:
    if not pid_file.is_file():
        return False
    try:
        pid = int(pid_file.read_text().strip())
    except ValueError:
        return False
    return pid_alive(pid)


def checkpoint_ready(path: Path) -> bool:
    model = path / "pretrained_model" / "model.safetensors"
    step = path / "training_state" / "training_step.json"
    return model.is_file() and step.is_file() and model.stat().st_size > 0


def measured(run: str, name: str) -> bool:
    path = OUT / f"{run}-{name}.json"
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("status") == "ok" and data.get("mae16") is not None and data.get("dims")


def saved_checkpoints(run_dir: Path) -> list[Path]:
    folder = run_dir / "checkpoints"
    if not folder.is_dir():
        return []
    items = []
    for path in sorted(folder.iterdir()):
        if path.name == "last" or not path.is_dir():
            continue
        items.append(path)
    return items


def measure(ckpt: Path, policy_type: str) -> int:
    cmd = [sys.executable, "-u", str(SCRIPT), str(ckpt / "pretrained_model"), policy_type]
    print(f"measure {ckpt.name}", flush=True)
    result = subprocess.run(cmd, cwd=ROOT)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--type", default="act")
    parser.add_argument("--pid-file", default="")
    args = parser.parse_args()
    run_dir = (ROOT / args.run).resolve()
    pid_file = Path(args.pid_file) if args.pid_file else run_dir.parent / f"{run_dir.name}.pid"
    print(f"watch {run_dir.name} pid_file={pid_file}", flush=True)
    idle_after_stop = 0
    while True:
        pending = [path for path in saved_checkpoints(run_dir) if checkpoint_ready(path) and not measured(run_dir.name, path.name)]
        for path in pending:
            code = measure(path, args.type)
            if code != 0:
                print(f"measure failed {path.name} code={code}", flush=True)
                time.sleep(20)
                break
        alive = trainer_alive(pid_file)
        pending = [path for path in saved_checkpoints(run_dir) if checkpoint_ready(path) and not measured(run_dir.name, path.name)]
        incomplete = [path.name for path in saved_checkpoints(run_dir) if not checkpoint_ready(path)]
        log_path = run_dir.parent / f"{run_dir.name}.train.log"
        finished = log_path.is_file() and "End of training" in log_path.read_text(errors="replace")
        if finished and not alive and not pending and not incomplete:
            idle_after_stop += 1
            if idle_after_stop >= 2:
                print("training ended; all saved checkpoints measured", flush=True)
                return 0
        else:
            idle_after_stop = 0
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
