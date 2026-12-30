"""Figures for the ACT and evaluation part of the report and the slides.

Run from the repository root:  .venv/bin/python report/figures.py
Writes report/figures/report/ (serif, sized for the text width) and
report/figures/slides/ (sans, larger type). Reads only files already on disk.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import re
from pathlib import Path

import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RUN = "act_v1_100frame0_te5h"
CKPT = 280000
META = ROOT / "datasets/hf/toyblocks-v1/meta/episodes/chunk-000/file-000.parquet"
DATA = ROOT / "datasets/hf/toyblocks-v1/data/chunk-000/file-000.parquet"
SEL = ROOT / "outputs/metrics/act_v1_100frame0_episodes.json"
TRAIN_LOG = ROOT / f"outputs/train/{RUN}.train.log"
WATCH_LOG = ROOT / f"outputs/train/{RUN}.rollout_watch.log"
HELDOUT = ROOT / "outputs/metrics/heldout"
ACT_RUNS = {42: "20261230-111811", 43: "20261230-113539", 44: "20261230-115320"}
GROOT_RUNS = ("20261228-152029", "20261229-104206")
GROOT_TRACES = ("trace_groot-n15-base-zeroshot-s42-r3", "trace_groot-1epoch-dit-unfreeze")
BLOCKS = ("green", "blue", "red")

BLOCK_COL = {"green": "#3a8f4a", "blue": "#3f6fb0", "red": "#c0392b"}
ACT, TUNED, ZERO = "#d55e00", "#7fa8cc", "#9a9a9a"
LIGHT, POOL, INK = "#d9d9d9", "#c4c4c4", "#333333"
SLIDES = False
OUT = ROOT / "report/figures"


def use(slides: bool):
    global SLIDES, OUT
    SLIDES = slides
    OUT = ROOT / "report/figures" / ("slides" if slides else "report")
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": ["Liberation Sans"] if slides else ["Liberation Serif"],
        "mathtext.fontset": "dejavusans" if slides else "stix",
        "font.size": 13 if slides else 9, "axes.titlesize": 13 if slides else 9,
        "axes.labelsize": 12 if slides else 9, "legend.fontsize": 11 if slides else 8,
        "xtick.labelsize": 11.5 if slides else 8, "ytick.labelsize": 11.5 if slides else 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "legend.frameon": False, "savefig.dpi": 220, "axes.edgecolor": INK,
    })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def episode_rows() -> list[dict]:
    t = pq.read_table(META)
    rows = []
    for i in range(t.num_rows):
        light = [float(v) for v in t.column("stats/lighting.rect_light/mean")[i].as_py()]
        rows.append({
            "episode": int(t.column("episode_index")[i].as_py()),
            "length": int(t.column("length")[i].as_py()),
            "task": t.column("tasks")[i].as_py()[0],
            "green": [float(v) for v in t.column("stats/object_position.green_block/min")[i].as_py()],
            "blue": [float(v) for v in t.column("stats/object_position.blue_block/min")[i].as_py()],
            "red": [float(v) for v in t.column("stats/object_position.red_block/min")[i].as_py()],
            "light": light,
        })
    return rows


def true_starts() -> dict:
    """First-frame block positions. The episode metadata only stores per-axis
    min/max/mean over a whole episode, so the start pose has to come from the
    data file itself."""
    t = pq.read_table(DATA, columns=[
        "object_position.green_block", "object_position.blue_block",
        "object_position.red_block", "frame_index", "episode_index"])
    fi = np.asarray(t.column("frame_index"))
    idx = np.where(fi == 0)[0]
    out = {"episode": np.asarray(t.column("episode_index"))[idx]}
    for c in ("green", "blue", "red"):
        out[c] = np.array(t.column(f"object_position.{c}_block").to_pylist())[idx][:, :2]
    return out


def nn_coverage(Z: np.ndarray, picked: np.ndarray) -> tuple[float, float, float]:
    d = np.linalg.norm(Z[:, None, :] - Z[picked][None, :, :], axis=2).min(1)
    return float(d.mean()), float(np.percentile(d, 90)), float(d.max())


def parse_loss():
    def num(s):
        if s.endswith("K"):
            return int(float(s[:-1]) * 1000)
        if s.endswith("M"):
            return int(float(s[:-1]) * 1_000_000)
        return int(float(s))
    steps, loss = [], []
    raw = TRAIN_LOG.read_text(errors="ignore")
    for chunk in re.split(r"[\r\n]", raw):
        m = re.search(r"step:([0-9.]+[KM]?)", chunk)
        l = re.search(r"loss:([0-9.]+)", chunk)
        if m and l:
            steps.append(num(m.group(1))); loss.append(float(l.group(1)))
    return np.array(steps), np.array(loss)


def episodes(run):
    rows = [json.loads(l) for l in open(ROOT / f"outputs/rollout/{run}.jsonl")]
    return [r for r in rows if r["type"] == "episode"]


def successes(run):
    e = episodes(run)
    assert len(e) == 50
    return sum(r["status"] == "succeeded" for r in e)


def placed(trace):
    rows = list(csv.DictReader(open(ROOT / f"outputs/diagnostics/{trace}/failures.csv")))
    assert len(rows) == 50
    return [sum(r[b] == "in_box" for r in rows) for b in BLOCKS]


def short_checks():
    out = {}
    for line in WATCH_LOG.read_text(errors="ignore").splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            out[int(re.search(r"checkpoints/(\d+)/", d["checkpoint"]).group(1))] = d["succeeded"]
    return out


def heldout():
    return {int(p[-11:-5]): json.loads(Path(p).read_text()) for p in glob.glob(str(HELDOUT / f"{RUN}-*.json"))}


def scatter(a, pts, pick, block, size):
    a.scatter(*(pts[~pick] * 100).T, s=size * 0.55, c=POOL, lw=0, label="not selected")
    a.scatter(*(pts[pick] * 100).T, s=size, c=BLOCK_COL[block], lw=0, label="selected")
    a.set_title(f"{block} block")
    a.set_xlabel("x (cm)")


def nn_bars(a, vals):
    b = a.bar(["ours", "first\n100", "random\n100"], vals, color=[ACT, LIGHT, LIGHT], width=0.6)
    a.bar_label(b, fmt="%.2f")
    a.set_ylim(0, 1); a.set_yticks([0, 0.5, 1])
    a.set_title("mean distance to\nnearest selected")


def fig_selection():
    ids = set(json.loads(SEL.read_text())["episodes"])
    st = true_starts()
    keep = st["episode"] <= 299
    pos = {c: st[c][keep] for c in BLOCKS}
    pick = np.array([e in ids for e in st["episode"][keep]])
    X = np.hstack([pos[c] for c in BLOCKS]); Z = (X - X.mean(0)) / X.std(0)
    first = np.arange(len(pick)) < 100
    rand = []
    for s in range(20):
        r = np.zeros(len(pick), bool); r[np.random.default_rng(s).choice(len(pick), 100, replace=False)] = True
        rand.append(nn_coverage(Z, r)[0])
    vals = [nn_coverage(Z, pick)[0], nn_coverage(Z, first)[0], float(np.mean(rand))]
    if SLIDES:
        fig, ax = plt.subplots(2, 2, figsize=(5.6, 4.7)); ax = ax.ravel()
        for a, c in zip(ax, BLOCKS):
            scatter(a, pos[c], pick, c, 16)
        ax[0].set_ylabel("y (cm)"); ax[2].set_ylabel("y (cm)"); ax[0].set_xlabel("")
        ax[1].set_xlabel("")
        nn_bars(ax[3], vals)
    else:
        fig, ax = plt.subplots(2, 3, figsize=(6.27, 3.9))
        for a, c in zip(ax[0], BLOCKS):
            scatter(a, pos[c], pick, c, 8)
        ax[0][0].set_ylabel("y (cm)")
        train = [r for r in episode_rows() if r["episode"] <= 299]
        for a, k, t in zip(ax[1], (0, 1), ("light intensity", "colour temperature (K)")):
            v = [r["light"][k] for r in train]; bins = np.linspace(min(v), max(v), 13)
            a.hist(v, bins=bins, color=LIGHT, label="all 300")
            a.hist([r["light"][k] for r in train if r["episode"] in ids], bins=bins, color=ACT, label="selected")
            a.set_xlabel(t); a.set_ylim(0, 38)
        ax[1][0].set_ylabel("episodes"); ax[1][0].legend(ncol=2, loc="upper center", handlelength=1, columnspacing=1)
        nn_bars(ax[1][2], vals)
    save(fig, "selection")


def loss_panel(a, steps, loss):
    a.plot(steps / 1000, loss, lw=1.1, color=INK)
    a.set_yscale("log"); a.set_xlabel("training step (thousands)"); a.set_ylabel("training loss")


def check_panel(a, short):
    x = np.array(sorted(short))
    a.bar(x / 1000, [short[s] for s in x], width=14, color=[ACT if s == CKPT else LIGHT for s in x])
    a.set_ylim(0, 10.8); a.set_xticks(range(20, 301, 40))
    a.set_xlabel("checkpoint (thousands of steps)"); a.set_ylabel("successes in 10 rollouts")


def fig_training():
    steps, loss = parse_loss(); short = short_checks(); held = heldout()
    if SLIDES:
        fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.55))
        loss_panel(ax[0], steps, loss)
        for s, dy in ((20000, 2.4), (140000, 2.4)):
            y = loss[np.argmin(abs(steps - s))]
            ax[0].plot(s / 1000, y, "o", color=ACT, ms=7)
            ax[0].annotate(f"{short[s]}/10", (s / 1000, y), (s / 1000 + 6, y * dy), color=ACT, fontsize=14)
        ax[0].set_title("Loss changes little after step 20000"); check_panel(ax[1], short)
        ax[1].set_title("Rollout success keeps changing")
        save(fig, "training")
        return
    fig, ax = plt.subplots(1, 2, figsize=(6.27, 2.2))
    loss_panel(ax[0], steps, loss)
    m = steps >= 100000
    ax[1].plot(steps[m] / 1000, loss[m], lw=0.7, color=INK); ax[1].set_xlabel("training step (thousands)")
    for a in ax:
        a.axvline(CKPT / 1000, color=ACT, ls="--", lw=1)
    save(fig, "loss")
    fig, a = plt.subplots(figsize=(5.6, 2.5))
    check_panel(a, short); b = a.twinx(); x = sorted(held)
    b.plot([s / 1000 for s in x], [held[s]["mae16"] for s in x], "o-", color=INK, ms=2.8, lw=1)
    b.set_ylabel("held-out action error"); b.set_ylim(0, 0.031); b.spines["right"].set_visible(True)
    save(fig, "checkpoints")


def fig_joint_err():
    d = heldout()[CKPT]
    fig, a = plt.subplots(figsize=(8.6, 3.5) if SLIDES else (5.6, 2.2))
    names = [x["name"].replace("panda_joint", "joint ") for x in d["dims"]]
    a.bar_label(a.bar(names, [x["mae16"] for x in d["dims"]], color=ACT, width=0.6), fmt="%.4f",
                fontsize=11 if SLIDES else 8)
    a.axhline(d["mae16"], color=INK, ls="--", lw=0.9)
    a.text(7.45, d["mae16"], f"mean\n{d['mae16']:.4f}", va="center")
    a.set_xlim(-0.5, 7.45); a.set_ylabel("action error")
    save(fig, "joint_err")


def fig_eval():
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4) if SLIDES else (6.27, 2.2))
    ax[0].bar_label(ax[0].bar([f"seed {s}" for s in ACT_RUNS], [successes(r) for r in ACT_RUNS.values()],
                              color=ACT, width=0.55))
    ax[0].set_title("Successful episodes per seed")
    v = [sum(r["stages"][b]["placed"] for run in ACT_RUNS.values() for r in episodes(run)) for b in BLOCKS]
    ax[1].bar_label(ax[1].bar(BLOCKS, v, color=[BLOCK_COL[b] for b in BLOCKS], width=0.55))
    ax[1].set_title("Block placed in the box, all seeds")
    for a, n in zip(ax, (50, 150)):
        a.set_ylim(0, n * 1.13); a.set_yticks([0, n / 2, n]); a.set_ylabel(f"episodes (of {n})")
    save(fig, "eval")


def fig_compare():
    names = ["GR00T\nzero-shot", "GR00T\n1 epoch", "ACT\n(ours)"]
    cols = [ZERO, TUNED, ACT]
    ok = [successes(r) for r in (*GROOT_RUNS, ACT_RUNS[42])]
    ci = [wilson(k, 50) for k in ok]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5) if SLIDES else (6.27, 2.4), width_ratios=[1, 1.25])
    ax[0].bar(names, [2 * k for k in ok], color=cols, width=0.55, capsize=3, ecolor=INK,
              yerr=[[2 * k - 100 * c[0] for k, c in zip(ok, ci)], [100 * c[1] - 2 * k for k, c in zip(ok, ci)]])
    for i, (k, c) in enumerate(zip(ok, ci)):
        ax[0].text(i, 100 * c[1] + 2, f"{k}/50", ha="center")
    ax[0].set_ylim(0, 116); ax[0].set_yticks([0, 50, 100]); ax[0].set_ylabel("success rate (%)")
    act = [sum(r["stages"][b]["placed"] for r in episodes(ACT_RUNS[42])) for b in BLOCKS]
    for i, v in enumerate([*map(placed, GROOT_TRACES), act]):
        ax[1].bar_label(ax[1].bar(np.arange(3) + (i - 1) * 0.27, v, 0.27, color=cols[i],
                                  label=names[i].replace("\n", " ")), fontsize=11 if SLIDES else 8)
    ax[1].set_xticks(range(3), [f"{b} block" for b in BLOCKS]); ax[1].set_ylim(0, 70); ax[1].set_yticks([0, 25, 50])
    ax[1].set_ylabel("placed in box (of 50)")
    ax[1].legend(ncol=3, loc="upper center", handlelength=1, columnspacing=1)
    ax[0].spines["left"].set_bounds(0, 100); ax[1].spines["left"].set_bounds(0, 50)
    save(fig, "compare")


def strip(rows, name, width):
    fig, ax = plt.subplots(len(rows), 6, figsize=(width, width * 0.124 * len(rows)), squeeze=False)
    for i, (label, run, ep, times) in enumerate(rows):
        v = iio.imread(ROOT / f"outputs/rollout/{run}/ep{ep:03d}.mp4")  # 5 frames per second
        for j, t in enumerate(times):
            a = ax[i][j]
            a.imshow(v[min(t * 5, len(v) - 1)]); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            a.text(0.04, 0.95, f"{t} s", transform=a.transAxes, va="top", fontsize=11 if SLIDES else 8,
                   bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
        ax[i][0].set_ylabel(label, fontsize=12 if SLIDES else 9)
    fig.subplots_adjust(left=0.035, right=0.999, top=0.995, bottom=0.005, wspace=0.03, hspace=0.05)
    fig.savefig(OUT / f"{name}.png"); plt.close(fig)


OK_ROW = ("Success", ACT_RUNS[42], 0, (0, 8, 15, 23, 30, 38))
FAIL_ROWS = [("Failure A", ACT_RUNS[42], 7, (0, 3, 6, 9, 30, 59)),
             ("Failure B", ACT_RUNS[44], 24, (0, 9, 18, 21, 36, 59))]


def main():
    for slides in (False, True):
        use(slides)
        fig_selection(); fig_training(); fig_joint_err(); fig_eval(); fig_compare()
        if slides:
            strip([OK_ROW, *FAIL_ROWS], "rollouts", 8.9)
        else:
            strip([OK_ROW], "success", 6.27); strip(FAIL_ROWS, "failure", 6.27)


if __name__ == "__main__":
    main()
