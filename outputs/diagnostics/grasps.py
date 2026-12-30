"""Every closing of the gripper: which block, how far off, did it lift. Needs traces with 'hand'. Usage: grasps.py <trace name>...
Offsets are measured from the median hand position of the successful grasps of the same block (all given traces together)."""
import glob, sys, numpy as np, pandas as pd
N = ["green", "blue", "red"]; rows = []
for name in sys.argv[1:]:
    rd = 0
    for f in sorted(glob.glob(f"outputs/diagnostics/trace_{name}/*.npz")):
        q = np.load(f); T, H = q["trace"], q["hand"]
        for e in range(T.shape[1]):
            n = int((~np.isnan(H[:, e, 0])).sum()); t, h = T[:n, e], H[:n, e]; w = h[:, 7]; i = 60
            while i < n - 1:
                if w[i] >= .07 > w[i + 1]:  # one closing = crossing 7 cm (fully open is 8 cm)
                    d = np.linalg.norm(t[i, :, :2] - h[i, :2], axis=1); d[t[i, :, 2] < .3] = 9; k = int(d.argmin())
                    j = i + 1
                    while j < n - 1 and w[j] < .07: j += 1  # until it opens again
                    held = (t[i:j + 1, k, 2] > t[i, k, 2] + .05).any()
                    up = np.argmax(h[i:j + 1, 2] > h[i, 2] + .01)
                    rows.append(dict(run=name, round=rd, s=i / 60, block=N[k], dx=h[i, 0] - t[i, k, 0], dy=h[i, 1] - t[i, k, 1], dz=h[i, 2] - t[i, k, 2], dist=d[k],
                                     held=held, grip=(np.abs(w[i:j + 1] - .03) < .01).sum() / 60, rise_s=up / 60 if up else np.nan, moved=np.linalg.norm(t[j, k, :2] - t[i, k, :2])))
                    i = j
                i += 1
            rd += 1
df = pd.DataFrame(rows); ref = df[df.held].groupby("block")[["dx", "dy", "dz"]].median(); print("reference (held):\n", ref.round(3).to_string(), "\n", df[df.held].groupby("block")[["dx", "dy", "dz"]].std().round(3).to_string())
for c in ("dx", "dy", "dz"): df["e" + c[1]] = (df[c] - df.block.map(ref[c])) * 100
df["exy"] = np.hypot(df.ex, df.ey)
for name in sys.argv[1:]:  # offsets use the joint reference, but each trace keeps its own CSV
    df[df.run == name].to_csv(f"outputs/diagnostics/trace_{name}/grasps.csv", index=False)
if __name__ == "__main__":
    for r, g in df.groupby("run"):
        print(f"\n== {r}: {g['round'].nunique()} rounds with a closing, {len(g)} closings, {g.held.sum()} held")
        print(g.groupby(["block", "held"])[["exy", "ex", "ey", "ez", "rise_s", "s"]].median().round(2).assign(n=g.groupby(["block", "held"]).size()).to_string())
        print("closings per round:", np.bincount(g.groupby("round").size()))
