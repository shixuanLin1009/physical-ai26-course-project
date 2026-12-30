"""Compare saved checkpoints by closed-loop rollout success, never by train loss.

Usage: python scripts/judge_checkpoints.py
Writes outputs/metrics/judgment.json
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = ROOT / "outputs" / "rollout"
STAGES = ROOT / "outputs" / "metrics" / "stages"
HELDOUT = ROOT / "outputs" / "metrics" / "heldout"
OUT = ROOT / "outputs" / "metrics" / "judgment.json"
TOY = "Public-ToyBlocksCollection-Eval-v0"
NEAR_ZERO = 0.05
# Diagnostic variants, not the official seed 42/43/44 50-round protocol.
# Pre-index fallback for logs written before outputs/rollout/index.json existed.
EXCLUDE = {
    "20261220-173254",  # forced color text
    "20261221-185304",  # pi0.5 horizon 10
    "20261222-090506",  # green already done
}
INDEX = ROLLOUT / "index.json"


def load_index() -> dict:
    try:
        return json.loads(INDEX.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def short_ckpt(path: str | None) -> str:
    if not path:
        return "?"
    parts = Path(path).parts
    if "train" in parts:
        return parts[parts.index("train") + 1]
    if "hf_models" in parts:
        return parts[parts.index("hf_models") + 1]
    return Path(path).name


def load_run(path: Path) -> dict | None:
    header, episodes = None, []
    try:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("type") == "header":
                header = item
            elif item.get("type") == "episode":
                episodes.append(item)
    except (OSError, json.JSONDecodeError):
        return None
    if not header:
        return None
    succeeded = sum(ep.get("status") == "succeeded" for ep in episodes)
    return {
        "id": path.stem,
        "checkpoint": header.get("checkpoint"),
        "name": short_ckpt(header.get("checkpoint")),
        "seed": header.get("seed"),
        "task": header.get("task"),
        "episodes": len(episodes),
        "succeeded": succeeded,
        "success_rate": (succeeded / len(episodes)) if episodes else None,
        "stages": stage_summary(path.stem, episodes),
    }


def stage_summary(run_id: str, episodes: list[dict]) -> dict:
    rows = [ep.get("stages") for ep in episodes if ep.get("stages")]
    source = "rollout"
    if not rows:
        side = STAGES / f"{run_id}.json"
        if side.is_file():
            data = json.loads(side.read_text())
            rows = [ep.get("stages") for ep in data.get("episodes", []) if ep.get("stages")]
            source = data.get("source", "sidecar")
    if not rows:
        return {"status": "missing", "reason": "這次評估沒有階段成功率。"}
    colors = ("green", "blue", "red")
    n = len(rows)
    summary = {"status": "ok", "source": source, "episodes": n}
    for color in colors:
        summary[color] = {
            "grasped": sum(bool(row.get(color, {}).get("grasped")) for row in rows),
            "placed": sum(bool(row.get(color, {}).get("placed")) for row in rows),
        }
    summary["any_grasped"] = sum(bool(row.get("any_grasped")) for row in rows)
    summary["all_placed"] = sum(bool(row.get("all_placed")) for row in rows)
    return summary


def heldout_for(name: str) -> dict:
    path = HELDOUT / f"{name}.json"
    if path.is_file():
        return json.loads(path.read_text())
    return {"status": "missing", "reason": "還沒有 held-out 動作誤差。"}


def main() -> None:
    index = load_index()
    runs = []
    if ROLLOUT.is_dir():
        for path in sorted(ROLLOUT.glob("*.jsonl")):
            entry = index.get(path.name, {})
            # Newer logs: the wrapper already decided this is a diagnostic run.
            if entry.get("official") is False:
                continue
            run = load_run(path)
            if run and run["task"] == TOY and run["episodes"] >= 20 and run["id"] not in EXCLUDE:
                run["label"] = entry.get("name")
                runs.append(run)
    groups: dict[str, dict] = {}
    for run in runs:
        group = groups.setdefault(
            run["name"],
            {
                "checkpoint": run["name"],
                "label": None,
                "runs": [],
                "succeeded": 0,
                "episodes": 0,
                "official_succeeded": 0,
                "official_episodes": 0,
                "stage_runs": 0,
            },
        )
        group["runs"].append(
            {
                "id": run["id"],
                "seed": run["seed"],
                "succeeded": run["succeeded"],
                "episodes": run["episodes"],
                "success_rate": run["success_rate"],
                "stages": run["stages"],
            }
        )
        if run.get("label") and not group["label"]:
            group["label"] = run["label"]
        group["succeeded"] += run["succeeded"]
        group["episodes"] += run["episodes"]
        if run["episodes"] >= 50 and run["seed"] in (42, 43, 44):
            group["official_succeeded"] += run["succeeded"]
            group["official_episodes"] += run["episodes"]
        if run["stages"].get("status") == "ok":
            group["stage_runs"] += 1
    ranked = []
    for group in groups.values():
        official = group["official_episodes"]
        counted_ok = group["official_succeeded"] if official else group["succeeded"]
        counted_n = official if official else group["episodes"]
        rate = (counted_ok / counted_n) if counted_n else None
        near_zero = rate is not None and rate <= NEAR_ZERO
        ranked.append(
            {
                **group,
                "succeeded": counted_ok,
                "episodes": counted_n,
                "success_rate": rate,
                "near_zero": near_zero,
                "heldout": heldout_for(group["checkpoint"]),
                "use_stages": near_zero or group["stage_runs"] > 0 and (rate or 0) <= NEAR_ZERO,
                "stages_missing": group["stage_runs"] == 0,
            }
        )
    ranked.sort(key=lambda item: (-(item["success_rate"] or -1), item["checkpoint"]))
    best = next((item for item in ranked if item["official_episodes"] >= 50), None)
    payload = {
        "rule": "比較已存檢查點時看閉環滾動成功率，不看訓練 loss。最終成功率接近 0 時，階段成功率才是有用訊號。",
        "near_zero_threshold": NEAR_ZERO,
        "best_by_rollout": None
        if best is None
        else {
            "checkpoint": best["checkpoint"],
            "succeeded": best["official_succeeded"],
            "episodes": best["official_episodes"],
            "success_rate": (best["official_succeeded"] / best["official_episodes"]) if best["official_episodes"] else None,
        },
        "note": "不要用訓練 loss 最低或最後一步自動當最佳檢查點。",
        "groups": ranked,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(payload["rule"])
    if best:
        print(f"best by rollout: {best['checkpoint']} {best['succeeded']}/{best['episodes']}")
        if best["success_rate"] is not None and best["success_rate"] <= NEAR_ZERO:
            print("final success is near zero; compare stage grasped/placed")
    for item in ranked:
        rate = "—" if item["success_rate"] is None else f"{item['success_rate']:.3f}"
        print(f"  {item['checkpoint']}: {item['succeeded']}/{item['episodes']} ({rate})")


if __name__ == "__main__":
    main()
