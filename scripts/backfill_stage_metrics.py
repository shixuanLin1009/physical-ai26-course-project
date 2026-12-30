"""Fill stage metrics for past Toy Blocks evals from matched diagnostic traces.

Does not invent numbers: a run is written only when the trace success bits match the jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = ROOT / "outputs" / "rollout"
DIAG = ROOT / "outputs" / "diagnostics"
OUT = ROOT / "outputs" / "metrics" / "stages"
BOX = np.array([3.0, 0.8, 0.36348])
COLORS = ("green", "blue", "red")
# Official logs whose per-episode success bits match the named trace.
PAIRS = {
    "20261220-112143": "trace_groot-n15-60k",
    "20261220-120323": "trace_groot-n15-ep1",
    "20261220-124516": "trace_pi05-60k",
    "20261220-173254": "trace_groot-n15-ep1-colortext",
    "20261221-113546": "trace_pi05-ep1-s42",
    "20261221-120904": "trace_groot-n15-ep1-s43",
    "20261221-124925": "trace_pi05-ep1-s43",
    "20261221-131744": "trace_groot-n15-ep1-s44",
    "20261221-135845": "trace_pi05-ep1-s44",
    "20261221-185304": "trace_pi05-ep1-h10-s42",
    "20261227-120811": "trace_groot-v1v2-s42",
    "20261227-125104": "trace_groot-v1v2-s43",
    "20261228-104733": "trace_groot-v1v2-1ep-s42",
    "20261228-113231": "trace_groot-v1v2-1ep-s43",
    "20261228-121817": "trace_groot-v1v2-1ep-s44",
}


def load_ok(path: Path) -> list[bool]:
    ok = []
    for line in path.read_text().splitlines()[1:]:
        if line.strip():
            ok.append(json.loads(line).get("status") == "succeeded")
    return ok


def stages_from_trace(folder: Path) -> list[dict]:
    fails = list(__import__("csv").DictReader((folder / "failures.csv").open()))
    lifted_rows = []
    oks = []
    for npz in sorted(folder.glob("*.npz")):
        data = np.load(npz)
        trace, ok = data["trace"], data["ok"]
        for env in range(trace.shape[1]):
            t = trace[:, env]
            t = t[~np.isnan(t[:, 0, 0])]
            if len(t) < 61:
                continue
            rest = t[60]
            lifted_rows.append((t[60:, :, 2] > rest[:, 2] + 0.05).any(0))
            oks.append(bool(ok[env]))
    if len(fails) != len(lifted_rows):
        return []
    rows = []
    for fail, lifted, ok in zip(fails, lifted_rows, oks):
        stages = {}
        for i, color in enumerate(COLORS):
            placed = fail[color] == "in_box" or ok
            grasped = bool(lifted[i]) or placed or fail[color] == "lost"
            stages[color] = {"grasped": grasped, "placed": placed}
        stages["any_grasped"] = any(stages[color]["grasped"] for color in COLORS)
        stages["all_placed"] = all(stages[color]["placed"] for color in COLORS)
        rows.append({"ok": ok, "stages": stages})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    written = 0
    for run_id, trace_name in PAIRS.items():
        log = ROLLOUT / f"{run_id}.jsonl"
        folder = DIAG / trace_name
        if not log.is_file() or not folder.is_dir():
            print("skip missing", run_id, trace_name)
            continue
        log_ok = load_ok(log)
        rows = stages_from_trace(folder)
        if [row["ok"] for row in rows] != log_ok:
            print("skip mismatch", run_id, trace_name, sum(log_ok), sum(row["ok"] for row in rows), len(rows), len(log_ok))
            continue
        payload = {
            "run": run_id,
            "source": f"outputs/diagnostics/{trace_name}",
            "definition": "grasped = lifted > 5 cm or later placed; placed = failures.csv in_box, and all placed when the official episode succeeded",
            "episodes": [{"episode": i, "stages": row["stages"]} for i, row in enumerate(rows)],
        }
        (OUT / f"{run_id}.json").write_text(json.dumps(payload, indent=2) + "\n")
        written += 1
        grasped = {c: sum(row["stages"][c]["grasped"] for row in rows) for c in COLORS}
        placed = {c: sum(row["stages"][c]["placed"] for row in rows) for c in COLORS}
        print(run_id, trace_name, "grasped", grasped, "placed", placed)
    print("wrote", written)


if __name__ == "__main__":
    main()
