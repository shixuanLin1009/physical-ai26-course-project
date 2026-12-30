"""Start positions of dataset episodes and rollout runs. Usage: plot_rollouts.py <dataset dir> <out.png> <log.jsonl>..."""
import glob, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

COLORS = {"green_block": "tab:green", "blue_block": "tab:blue", "red_block": "tab:red"}
data, out, *logs = sys.argv[1:]
df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{data}/data/**/*.parquet", recursive=True)))
first = df.sort_values("frame_index").groupby("episode_index").first()
fig, axes = plt.subplots(1, len(logs), figsize=(6 * len(logs), 5), sharex=True, sharey=True, squeeze=False)
for ax, log in zip(axes[0], logs):
    head, *runs = [json.loads(l) for l in open(log)]
    runs = [r for r in runs if r["status"] != "aborted"]
    ok = np.array([r["status"] == "succeeded" for r in runs])
    for i, obj in enumerate(runs[0]["factors"]["object_position"]):
        color = COLORS.get(obj, f"C{i}")
        d = np.stack(first[f"object_position.{obj}"])
        p = np.array([r["factors"]["object_position"][obj] for r in runs])
        ax.scatter(*d[:, :2].T, s=14, c="0.6", label="dataset" if i == 0 else None)
        ax.scatter(*p[ok, :2].T, marker="o", s=60, c=color, label=f"{obj}: success")
        ax.scatter(*p[~ok, :2].T, marker="x", s=60, c=color, label=f"{obj}: failure")
    ax.set(title=f"{head['task']}\n{ok.sum()}/{len(ok)} succeeded", xlabel="x (m)", ylabel="y (m)", aspect="equal")
    ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=130)
