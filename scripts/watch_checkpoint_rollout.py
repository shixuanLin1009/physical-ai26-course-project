"""Pause training at each saved checkpoint, run a short Toy Blocks rollout, then resume.

Training and Isaac Sim must not share the GPU. The watcher stops the trainer after a
complete checkpoint, measures nothing itself except by calling the existing rollout
script, and restarts training with --resume. Held-out measurement stays in
watch_heldout_checkpoints.py.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
    # A resumed trainer is a child of this watcher. After SIGTERM it can sit as a
    # zombie until reaped, and /proc plus kill(pid, 0) still look alive.
    return state != "Z"


def reap_children() -> None:
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def read_pid(pid_file: Path) -> int | None:
    if not pid_file.is_file():
        return None
    try:
        return int(pid_file.read_text().strip())
    except ValueError:
        return None


def checkpoint_ready(path: Path) -> bool:
    model = path / "pretrained_model" / "model.safetensors"
    step = path / "training_state" / "training_step.json"
    config = path / "pretrained_model" / "config.json"
    return (
        model.is_file()
        and step.is_file()
        and config.is_file()
        and model.stat().st_size > 0
    )


def saved_checkpoints(run_dir: Path) -> list[Path]:
    folder = run_dir / "checkpoints"
    if not folder.is_dir():
        return []
    return [path for path in sorted(folder.iterdir()) if path.name != "last" and path.is_dir()]


def rollout_done(run: str, name: str) -> bool:
    marker = ROOT / "outputs" / "metrics" / "rollout" / f"{run}-{name}.json"
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("status") == "ok" and data.get("episodes")


def heldout_busy() -> bool:
    result = subprocess.run(["pgrep", "-f", "heldout_action_error.py"], capture_output=True, text=True)
    return result.returncode == 0 and bool(result.stdout.strip())


def gpu_python_busy() -> bool:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    for line in result.stdout.splitlines():
        if "python" in line.lower():
            return True
    return False


def stop_trainer(pid: int) -> None:
    print(f"pause trainer pid={pid}", flush=True)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        reap_children()
        return
    for _ in range(60):
        reap_children()
        if not pid_alive(pid):
            break
        time.sleep(1)
    if pid_alive(pid):
        print(f"trainer pid {pid} still alive after SIGTERM; sending SIGKILL", flush=True)
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        for _ in range(10):
            reap_children()
            if not pid_alive(pid):
                break
            time.sleep(1)
    if pid_alive(pid):
        raise RuntimeError(f"trainer pid {pid} did not exit after SIGTERM")
    reap_children()
    for _ in range(30):
        if not gpu_python_busy():
            return
        time.sleep(1)
    raise RuntimeError("GPU still has a Python compute process after pausing training")


def deadline_passed(run: str) -> bool:
    path = ROOT / "outputs" / "train" / f"{Path(run).name}.deadline"
    if not path.is_file():
        return False
    try:
        return time.time() >= float(path.read_text().strip())
    except ValueError:
        return False


def training_finished(log_path: Path, target_steps: int) -> bool:
    if not log_path.is_file():
        return False
    text = log_path.read_text(errors="replace")
    return "End of training" in text


def resume_training(args: argparse.Namespace, ckpt: Path) -> int:
    config = ckpt / "pretrained_model" / "train_config.json"
    log_path = Path(args.log)
    cmd = [
        str(ROOT / ".venv" / "bin" / "python"),
        str(ROOT / "scripts" / "lerobot-train"),
        f"--config_path={config}",
        "--resume=true",
        f"--output_dir={args.run}",
        f"--steps={args.steps}",
        f"--save_freq={args.save_freq}",
        "--wandb.enable=false",
    ]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    env.pop("ACCELERATE_MIXED_PRECISION", None)
    mixed_path = ROOT / "outputs" / "train" / f"{Path(args.run).name}.mixed_precision"
    if mixed_path.is_file():
        precision = mixed_path.read_text().strip()
        if precision:
            env["ACCELERATE_MIXED_PRECISION"] = precision
    deadline_path = ROOT / "outputs" / "train" / f"{Path(args.run).name}.deadline"
    if deadline_path.is_file():
        env["ACT_WALL_DEADLINE"] = deadline_path.read_text().strip()
    print("resume " + " ".join(cmd), flush=True)
    with log_path.open("a") as log:
        log.write(f"\n[watch] resume from {ckpt.name} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    Path(args.pid_file).write_text(str(proc.pid) + "\n")
    return proc.pid


def run_rollout(args: argparse.Namespace, ckpt: Path) -> dict:
    ckpt_path = ckpt / "pretrained_model"
    log_path = ROOT / "outputs" / "rollout" / f"{Path(args.run).name}_{ckpt.name}_eval.log"
    cmd = [
        "python",
        "-u",
        "scripts/rollout.py",
        "--task=eval/toy_blocks_collection_eval.py",
        "--policy_type=lerobot-act",
        f"--policy_checkpoint_path={ckpt_path.relative_to(ROOT)}",
        "--device=cuda",
        "--enable_cameras",
        "--headless",
        f"--eval_rounds={args.episodes}",
        f"--num_envs={args.num_envs}",
        f"--seed={args.seed}",
        "--save_videos",
    ]
    print("rollout " + " ".join(cmd), flush=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    # Isaac Sim needs the project sim environment.
    shell = (
        "unset PYTHONPATH VIRTUAL_ENV; "
        f"source {ROOT / 'scripts' / 'sim_env.sh'} >/dev/null 2>&1; "
        + " ".join(cmd)
    )
    with log_path.open("w") as log:
        log.write(
            f"[eval] start {Path(args.run).name}-{ckpt.name} ckpt={ckpt_path.relative_to(ROOT)}\n"
        )
        result = subprocess.run(
            ["bash", "-lc", shell],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    text = log_path.read_text(errors="replace")
    jsonl = None
    for line in text.splitlines():
        if "per-episode log:" in line:
            jsonl = line.split("per-episode log:", 1)[1].strip()
    if result.returncode != 0 or not jsonl:
        raise RuntimeError(f"rollout failed for {ckpt.name} code={result.returncode} jsonl={jsonl}")
    rows = []
    for line in (ROOT / jsonl).read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            if item.get("type") == "episode":
                rows.append(item)
    grasped = {color: 0 for color in ("green", "blue", "red")}
    for row in rows:
        stages = row.get("stages") or {}
        for color in grasped:
            grasped[color] += bool((stages.get(color) or {}).get("grasped"))
    payload = {
        "status": "ok",
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "jsonl": jsonl,
        "episodes": len(rows),
        "succeeded": sum(row.get("status") == "succeeded" for row in rows),
        "grasped": grasped,
        "seed": args.seed,
    }
    marker = ROOT / "outputs" / "metrics" / "rollout" / f"{Path(args.run).name}-{ckpt.name}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--pid-file", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--save-freq", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--num-envs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_dir = (ROOT / args.run).resolve()
    pid_file = Path(args.pid_file)
    log_path = Path(args.log)
    print(f"watch rollout {run_dir.name}", flush=True)
    while True:
        reap_children()
        pending = [
            path
            for path in saved_checkpoints(run_dir)
            if checkpoint_ready(path) and not rollout_done(run_dir.name, path.name)
        ]
        pid = read_pid(pid_file)
        alive = bool(pid and pid_alive(pid))
        finished = training_finished(log_path, args.steps)
        if pending:
            if heldout_busy():
                time.sleep(10)
                continue
            if alive and pid is not None:
                stop_trainer(pid)
                alive = False
            if gpu_python_busy():
                time.sleep(5)
                continue
            try:
                run_rollout(args, pending[0])
            except Exception as exc:
                print(f"rollout error {pending[0].name}: {exc}", flush=True)
                time.sleep(20)
                continue
            finished = training_finished(log_path, args.steps)
            still_pending = [
                path
                for path in saved_checkpoints(run_dir)
                if checkpoint_ready(path) and not rollout_done(run_dir.name, path.name)
            ]
            if not finished and not still_pending and not deadline_passed(args.run):
                resume_training(args, pending[0])
            elif deadline_passed(args.run) and not finished and not still_pending:
                # Resume once so the trainer can write End of training and exit.
                resume_training(args, pending[0])
            continue
        if (finished or deadline_passed(args.run)) and not alive:
            print("training ended; checkpoint rollouts done", flush=True)
            return 0
        if not alive and not finished and not deadline_passed(args.run) and saved_checkpoints(run_dir):
            # Trainer died unexpectedly after a checkpoint; resume from the latest ready one.
            ready = [path for path in saved_checkpoints(run_dir) if checkpoint_ready(path)]
            if ready and all(rollout_done(run_dir.name, path.name) for path in ready):
                resume_training(args, ready[-1])
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
