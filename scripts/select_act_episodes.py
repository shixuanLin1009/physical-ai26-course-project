"""Pick 100 coverage-oriented training episodes from toyblocks-v1 episodes 0-299.

Features are the true frame-0 start positions of the three blocks (read from
the data parquet: the meta ``stats/object_position.*/min`` columns are
whole-episode per-axis minima, not the start pose), rect-light intensity and
color temperature, episode length, and the task text. Selection is greedy
farthest-point sampling in the standardized feature space, seeded from the
episode nearest the training-set centroid. Episodes 300-333 stay reserved for
validation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "datasets/hf/toyblocks-v1/meta/episodes/chunk-000/file-000.parquet"
DATA = ROOT / "datasets/hf/toyblocks-v1/data/chunk-000/file-000.parquet"
OUT = ROOT / "outputs/metrics/act_v1_100frame0_episodes.json"
N_SELECT = 100
TRAIN_MAX = 299

FEATURE_NAMES = [
    "green_x",
    "green_y",
    "blue_x",
    "blue_y",
    "red_x",
    "red_y",
    "light_intensity",
    "light_temperature",
    "length",
    "task_color_words",
]


def frame0_starts() -> dict[int, dict[str, list[float]]]:
    """True start pose per episode: the frame_index == 0 rows of the data parquet.

    The meta ``stats/object_position.*/min`` columns are per-axis minima over the
    whole episode (for x that is close to where the block ends up in the box),
    not where the episode starts.
    """
    table = pq.read_table(
        DATA,
        columns=[
            "episode_index",
            "frame_index",
            "object_position.green_block",
            "object_position.blue_block",
            "object_position.red_block",
        ],
    )
    table = table.filter(pc.equal(table.column("frame_index"), 0))
    episodes = table.column("episode_index").to_pylist()
    starts: dict[int, dict[str, list[float]]] = {}
    for i, episode in enumerate(episodes):
        starts[int(episode)] = {
            block: [float(v) for v in table.column(f"object_position.{block}")[i].as_py()[:2]]
            for block in ("green_block", "blue_block", "red_block")
        }
    return starts


def load_rows(starts: dict[int, dict[str, list[float]]]) -> list[dict]:
    table = pq.read_table(META)
    rows = []
    for i in range(table.num_rows):
        episode = int(table.column("episode_index")[i].as_py())
        task = table.column("tasks")[i].as_py()[0]
        light = table.column("stats/lighting.rect_light/mean")[i].as_py()
        start = starts[episode]
        rows.append(
            {
                "episode": episode,
                "length": int(table.column("length")[i].as_py()),
                "task": task,
                "green": start["green_block"],
                "blue": start["blue_block"],
                "red": start["red_block"],
                "light": [float(v) for v in light],
            }
        )
    return rows


def feature_matrix(rows: list[dict]) -> np.ndarray:
    feats = []
    for row in rows:
        feats.append(
            [
                row["green"][0],
                row["green"][1],
                row["blue"][0],
                row["blue"][1],
                row["red"][0],
                row["red"][1],
                row["light"][0],
                row["light"][1],
                float(row["length"]),
                1.0 if "green object" in row["task"] else 0.0,
            ]
        )
    return np.asarray(feats, dtype=np.float64)


def standardize(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (feats - mean) / std, mean, std


def farthest_point_sample(z: np.ndarray, n_select: int) -> list[int]:
    centroid = z.mean(axis=0)
    start = int(np.argmin(np.linalg.norm(z - centroid, axis=1)))
    selected = [start]
    min_dist = np.linalg.norm(z - z[start], axis=1)
    min_dist[start] = -1.0
    while len(selected) < n_select:
        nxt = int(np.argmax(min_dist))
        selected.append(nxt)
        dist = np.linalg.norm(z - z[nxt], axis=1)
        min_dist = np.minimum(min_dist, dist)
        min_dist[selected] = -1.0
    return selected


def occupied_cells(xy: np.ndarray, bins: int = 4) -> dict[tuple[int, int], list[int]]:
    edges = [np.linspace(xy[:, d].min(), xy[:, d].max() + 1e-9, bins + 1) for d in range(2)]
    cells: dict[tuple[int, int], list[int]] = {}
    for i, point in enumerate(xy):
        ix = int(np.clip(np.digitize(point[0], edges[0]) - 1, 0, bins - 1))
        iy = int(np.clip(np.digitize(point[1], edges[1]) - 1, 0, bins - 1))
        cells.setdefault((ix, iy), []).append(i)
    return cells


def repair_coverage(z: np.ndarray, feats: np.ndarray, selected: list[int]) -> list[int]:
    """Keep the FPS set, then swap in episodes that cover empty start-position cells or range ends."""
    chosen = list(selected)
    chosen_set = set(chosen)

    protected: set[int] = set()

    def cell_counts() -> dict[tuple[int, int, int], int]:
        counts: dict[tuple[int, int, int], int] = {}
        for block, cols in enumerate(((0, 1), (2, 3), (4, 5))):
            cells = occupied_cells(feats[:, cols])
            for cell, members in cells.items():
                counts[(block, cell[0], cell[1])] = sum(i in chosen_set for i in members)
        return counts

    def episode_cells(idx: int) -> list[tuple[int, int, int]]:
        keys = []
        for block, cols in enumerate(((0, 1), (2, 3), (4, 5))):
            cells = occupied_cells(feats[:, cols])
            for cell, members in cells.items():
                if idx in members:
                    keys.append((block, cell[0], cell[1]))
        return keys

    def redundancy(idx: int) -> float:
        others = [j for j in chosen if j != idx]
        return float(np.linalg.norm(z[others] - z[idx], axis=1).min())

    def swap_in(candidate: int) -> None:
        if candidate in chosen_set:
            return
        counts = cell_counts()
        droppable = []
        for idx in chosen:
            if idx in protected:
                continue
            if any(counts[key] <= 1 for key in episode_cells(idx)):
                continue
            droppable.append(idx)
        if not droppable:
            droppable = [idx for idx in chosen if idx not in protected]
        drop = min(droppable, key=redundancy)
        chosen.remove(drop)
        chosen_set.remove(drop)
        chosen.append(candidate)
        chosen_set.add(candidate)
        protected.add(candidate)

    def cover_cells() -> None:
        for cols in ((0, 1), (2, 3), (4, 5)):
            cells = occupied_cells(feats[:, cols])
            for members in cells.values():
                if any(i in chosen_set for i in members):
                    continue
                pick = max(members, key=lambda i: float(np.linalg.norm(z[list(chosen_set)] - z[i], axis=1).min()))
                swap_in(pick)

    cover_cells()
    for col in range(feats.shape[1] - 1):
        for target in (int(np.argmin(feats[:, col])), int(np.argmax(feats[:, col]))):
            swap_in(target)
            protected.add(target)
    cover_cells()
    return chosen


def coverage_stats(z: np.ndarray, chosen: list[int]) -> dict:
    selected = z[chosen]
    dist = np.linalg.norm(z[:, None, :] - selected[None, :, :], axis=2)
    nearest = dist.min(axis=1)
    pair = np.linalg.norm(selected[:, None, :] - selected[None, :, :], axis=2)
    np.fill_diagonal(pair, np.inf)
    return {
        "mean_nn_to_selected": float(nearest.mean()),
        "median_nn_to_selected": float(np.median(nearest)),
        "p90_nn_to_selected": float(np.percentile(nearest, 90)),
        "max_nn_to_selected": float(nearest.max()),
        "min_selected_pair_distance": float(pair.min()),
        "mean_selected_pair_distance": float(pair[np.isfinite(pair)].mean()),
    }


def range_coverage(full: np.ndarray, subset: np.ndarray) -> dict:
    out = {}
    for i, name in enumerate(FEATURE_NAMES):
        full_min, full_max = float(full[:, i].min()), float(full[:, i].max())
        sub_min, sub_max = float(subset[:, i].min()), float(subset[:, i].max())
        span = full_max - full_min
        out[name] = {
            "full_min": full_min,
            "full_max": full_max,
            "selected_min": sub_min,
            "selected_max": sub_max,
            "range_fraction": 1.0 if span < 1e-12 else (sub_max - sub_min) / span,
            "full_mean": float(full[:, i].mean()),
            "selected_mean": float(subset[:, i].mean()),
        }
    return out


def grid_occupancy(full_xy: np.ndarray, sub_xy: np.ndarray, bins: int = 4) -> dict:
    occupied_full = set()
    occupied_sub = set()
    edges = [np.linspace(full_xy[:, d].min(), full_xy[:, d].max() + 1e-9, bins + 1) for d in range(2)]
    def cell(xy):
        ix = int(np.clip(np.digitize(xy[0], edges[0]) - 1, 0, bins - 1))
        iy = int(np.clip(np.digitize(xy[1], edges[1]) - 1, 0, bins - 1))
        return ix, iy
    for xy in full_xy:
        occupied_full.add(cell(xy))
    for xy in sub_xy:
        occupied_sub.add(cell(xy))
    return {
        "bins": bins,
        "full_occupied_cells": len(occupied_full),
        "selected_occupied_cells": len(occupied_sub),
        "occupied_cell_fraction": len(occupied_sub) / max(len(occupied_full), 1),
    }


def baseline_indices(n: int, kind: str) -> list[int]:
    if kind == "first100":
        return list(range(100))
    if kind == "stride3":
        return list(range(0, 300, 3))
    if kind == "random100":
        rng = np.random.default_rng(0)
        return sorted(rng.choice(n, size=100, replace=False).tolist())
    raise ValueError(kind)


def main() -> None:
    starts = frame0_starts()
    rows = [row for row in load_rows(starts) if row["episode"] <= TRAIN_MAX]
    rows.sort(key=lambda row: row["episode"])
    if [row["episode"] for row in rows] != list(range(300)):
        raise SystemExit("expected contiguous episodes 0-299")
    feats = feature_matrix(rows)
    z, mean, std = standardize(feats)
    chosen_local = repair_coverage(z, feats, farthest_point_sample(z, N_SELECT))
    chosen_local_sorted = sorted(chosen_local)
    episodes = [rows[i]["episode"] for i in chosen_local_sorted]
    selected_rows = [rows[i] for i in chosen_local_sorted]
    frames = int(sum(row["length"] for row in selected_rows))
    full_frames = int(sum(row["length"] for row in rows))

    baselines = {}
    for kind in ("first100", "stride3", "random100"):
        idx = baseline_indices(len(rows), kind)
        baselines[kind] = {
            "episodes": [rows[i]["episode"] for i in idx],
            "coverage": coverage_stats(z, idx),
            "frames": int(sum(rows[i]["length"] for i in idx)),
        }

    payload = {
        "dataset_root": "datasets/hf/toyblocks-v1",
        "repo_id": "lee3636/toyblocks-v1",
        "source_episodes": "0-299",
        "heldout_episodes": list(range(300, 334)),
        "n_select": N_SELECT,
        "method": {
            "name": "farthest_point_sampling",
            "seed": "episode nearest the standardized centroid of episodes 0-299",
            "features": FEATURE_NAMES,
            "standardization": "per-feature mean and std of episodes 0-299",
            "start_position": "frame-0 object_position from the data parquet (true start pose; meta stats min is a whole-episode per-axis minimum, not the start)",
            "lighting": "stats/lighting.rect_light/mean, constant within an episode",
            "note": "Greedy maximin, then swaps that cover every occupied 4x4 start-position cell and the min/max of each continuous feature.",
        },
        "episodes": episodes,
        "frames": frames,
        "full_train_frames": full_frames,
        "steps_per_epoch_batch32": int(np.ceil(frames / 32)),
        "task_counts": {
            "selected": {
                "shape_words": sum("bridge" in row["task"] for row in selected_rows),
                "color_words": sum("green object" in row["task"] for row in selected_rows),
            },
            "full_0_299": {
                "shape_words": sum("bridge" in row["task"] for row in rows),
                "color_words": sum("green object" in row["task"] for row in rows),
            },
        },
        "coverage": coverage_stats(z, chosen_local_sorted),
        "baselines": {kind: {"coverage": baselines[kind]["coverage"], "frames": baselines[kind]["frames"]} for kind in baselines},
        "range_coverage": range_coverage(feats, feats[chosen_local_sorted]),
        "xy_grid_4x4": {
            "green": grid_occupancy(feats[:, 0:2], feats[chosen_local_sorted][:, 0:2]),
            "blue": grid_occupancy(feats[:, 2:4], feats[chosen_local_sorted][:, 2:4]),
            "red": grid_occupancy(feats[:, 4:6], feats[chosen_local_sorted][:, 4:6]),
        },
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "selected_preview": [
            {
                "episode": row["episode"],
                "length": row["length"],
                "task": row["task"],
                "green_xy": row["green"][:2],
                "blue_xy": row["blue"][:2],
                "red_xy": row["red"][:2],
                "light": row["light"],
            }
            for row in selected_rows
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "wrote": str(OUT),
        "episodes": episodes,
        "frames": frames,
        "steps_per_epoch_batch32": payload["steps_per_epoch_batch32"],
        "coverage": payload["coverage"],
        "baselines": payload["baselines"],
        "task_counts": payload["task_counts"],
        "xy_grid_4x4": payload["xy_grid_4x4"],
        "range_fraction": {k: round(v["range_fraction"], 4) for k, v in payload["range_coverage"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
