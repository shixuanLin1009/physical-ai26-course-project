"""Held-out action L1 on reserved episodes, using the deployment inference path.

This is a diagnostic, not the success metric. Usage:
  python scripts/heldout_action_error.py <ckpt> <act|groot|pi05|...>
Writes outputs/metrics/heldout/<ckpt-name>.json
A train checkpoint path writes <run>-<step>.json so each saved step is kept.
Batch size is 1 so this can run beside training.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "outputs" / "metrics" / "heldout_split.json"
OUT = ROOT / "outputs" / "metrics" / "heldout"
ACTION_DIMS = [
    ("panda_joint1", "關節1"),
    ("panda_joint2", "關節2"),
    ("panda_joint3", "關節3"),
    ("panda_joint4", "關節4"),
    ("panda_joint5", "關節5"),
    ("panda_joint6", "關節6"),
    ("panda_joint7", "關節7"),
    ("gripper", "夾爪"),
]


def ckpt_name(path: str) -> str:
    parts = Path(path).parts
    if "train" in parts:
        return parts[parts.index("train") + 1]
    if "hf_models" in parts:
        return parts[parts.index("hf_models") + 1]
    return Path(path).name


def metric_stem(path: str) -> str:
    resolved = Path(path).resolve()
    parts = resolved.parts
    if "checkpoints" in parts:
        index = parts.index("checkpoints")
        run = parts[index - 1]
        step = parts[index + 1]
        if step != "pretrained_model":
            return f"{run}-{step}"
    return ckpt_name(path)


def trained_on_all_v1(ckpt: str) -> bool:
    text = str(ckpt)
    return any(
        name in text
        for name in (
            "toyblocks-v1",
            "act_toyblocks_v1",
            "groot_toyblocks_v1",
            "groot-n15-ep1",
            "pi05-ep1",
            "groot-n15-60k",
            "pi05-60k",
        )
    )


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: heldout_action_error.py <ckpt> <type>", file=sys.stderr)
        return 2
    ckpt, typ = sys.argv[1], sys.argv[2]
    if not SPLIT.is_file():
        print(f"missing split file {SPLIT}", file=sys.stderr)
        return 1
    split = json.loads(SPLIT.read_text())
    name = metric_stem(ckpt)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{name}.json"
    if trained_on_all_v1(ckpt) or trained_on_all_v1(name):
        payload = {
            "status": "missing",
            "checkpoint": ckpt,
            "reason": "這個檢查點訓練用了 toyblocks-v1 全部 334 回合，沒有真正未參與訓練的 held-out 回合。",
            "split": split,
        }
        dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        print(payload["reason"])
        return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds_root = ROOT / split["dataset_root"]
    ds = LeRobotDataset(
        split["repo_id"],
        root=str(ds_root),
        episodes=split["episodes"],
        delta_timestamps={"action": [i / 60 for i in range(50)]},
        video_backend="pyav",
    )
    pol = get_policy_class(typ).from_pretrained(ckpt, local_files_only=True).to(device).eval()
    pre, post = make_pre_post_processors(
        pol.config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": device}}
    )
    rows = []
    dim_rows = []
    seconds = split.get("seconds", [0, 2, 4, 6, 10, 18])
    for local_i, ep in enumerate(split["episodes"]):
        start = int(ds.meta.episodes[local_i]["dataset_from_index"])
        length = int(ds.meta.episodes[local_i]["dataset_to_index"]) - start
        for sec in seconds:
            frame = min(sec * 60, max(length - 1, 0))
            item = ds[start + frame]
            gt = item["action"].numpy()
            batch = {
                key: value.unsqueeze(0)
                for key, value in item.items()
                if key in ("observation.state", "observation.images.front", "observation.images.wrist")
            } | {"task": [item["task"]]}
            torch.manual_seed(0)
            with torch.inference_mode():
                raw = pol.predict_action_chunk(pre(batch))
            pred = np.stack([post(raw[:, i]).float().cpu().numpy()[0] for i in range(raw.shape[1])])
            n = min(16, len(pred), len(gt))
            width = min(len(ACTION_DIMS), pred.shape[1], gt.shape[1])
            err = np.abs(pred[:n, :width] - gt[:n, :width])
            rows.append(float(err.mean()))
            dim_rows.append(err.mean(axis=0))
    per_dim = np.mean(dim_rows, axis=0) if dim_rows else np.array([])
    payload = {
        "status": "ok",
        "checkpoint": ckpt,
        "policy_type": typ,
        "dataset": split["dataset_root"],
        "episodes": split["episodes"],
        "n_frames": len(rows),
        "mae16": float(np.mean(rows)) if rows else None,
        "dims": [
            {"name": ACTION_DIMS[i][0], "label": ACTION_DIMS[i][1], "mae16": float(per_dim[i])}
            for i in range(len(per_dim))
        ],
        "batch_size": 1,
        "path": "deployment predict_action_chunk; ACT uses z=0 at inference",
        "note": "診斷用，不是成功率。",
    }
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
