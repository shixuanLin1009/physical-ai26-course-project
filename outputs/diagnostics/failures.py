"""Name the failure of every round. Usage: failures.py <trace name>...
Writes trace_<name>/failures.csv and trace_<name>/failures.png (picture around the moment of failure).
Per block: in_box / lost (lifted > 5 cm, not in the box at the end) / off_table / touched (moved > 1 cm, never lifted) / untouched.
Main cause of a round = the failed block that was contacted first; with no contact, "untouched"."""
import glob, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

N = ["green", "blue", "red"]; BOX = np.array([3.0, .8, .36348])
# Optional override for another table layout: failures.py <trace name>... --box x,y,z (in-box bounds stay fixed)
if "--box" in sys.argv:
    _i = sys.argv.index("--box"); _b = sys.argv[_i + 1]; del sys.argv[_i:_i + 2]
    BOX = np.array([float(v) for v in _b.split(",")])
CAUSES = ["untouched", "touched", "off_table", "lost"]

def classify(t, ok):
    rest = t[60]; out = {}
    for k, o in enumerate(N):
        p = t[60:, k]; off = p - BOX  # box yawed 90 deg: box x = world y, box y = -world x
        inb = (off[:, 1] > -.1425) & (off[:, 1] < .1332) & (off[:, 0] > -.0932) & (off[:, 0] < .0959) & (off[:, 2] > 0) & (off[:, 2] < .11)
        up = p[:, 2] > rest[k, 2] + .05; mv = np.linalg.norm(p[:, :2] - rest[k, :2], axis=1) > .01
        first = np.argmax(mv | up) + 60 if (mv | up).any() else np.nan
        if ok or inb[-1]: s, when = "in_box", np.nan
        elif up.any(): s, when = "lost", len(up) - np.argmax(up[::-1]) + 59
        elif p[-1, 2] < .3: s, when = "off_table", first
        elif mv.any(): s, when = "touched", first
        else: s, when = "untouched", np.nan
        out |= {o: s, o + "_first": first / 60, o + "_when": when / 60, o + "_end_x": p[-1, 0], o + "_end_y": p[-1, 1], o + "_end_z": p[-1, 2]}
    return out

if __name__ == "__main__":
    table = {}
    for name in sys.argv[1:]:
        D = f"outputs/diagnostics/trace_{name}"; rows = []; pics = []
        for f in sorted(glob.glob(f"{D}/*.npz")):
            q = np.load(f); T, ok, fr = q["trace"], q["ok"], q["frames"]; every = int(q["every"]) if "every" in q else 60 if "wrist" in q else 120
            wr = q["wrist"] if "wrist" in q else None
            for e in range(T.shape[1]):
                t = T[:, e]; t = t[~np.isnan(t[:, 0, 0])]
                r = dict(round=len(rows), ok=bool(ok[e]), secs=len(t) / 60) | classify(t, ok[e])
                bad = [o for o in N if r[o] != "in_box"]; hit = [o for o in bad if r[o] != "untouched"]
                b = min(hit, key=lambda o: r[o + "_first"]) if hit else (bad[0] if bad else "")
                r |= dict(block=b, cause=r[b] if b else "success"); rows.append(r)
                if b:
                    when = r[b + "_when"] if hit else len(t) / 60 - 1
                    ks = [min(max(int((when + d) * 60 // every), 0), min(len(fr) - 1, (len(t) - 1) // every)) for d in (-2, 0, 2)]
                    pics.append((r, [np.concatenate([fr[k, e]] + ([wr[k, e]] if wr is not None else []), 0) for k in ks], when))
        df = pd.DataFrame(rows); df.to_csv(f"{D}/failures.csv", index=False)
        table[name] = df.groupby(["block", "cause"]).size()
        print(f"\n== {name}: {df.ok.sum()}/{len(df)} | blocks in box per round:", np.bincount((df[N] == "in_box").sum(1), minlength=4))
        print(pd.crosstab(df.block, df.cause).to_string())
        print(pd.DataFrame({o: df[o].value_counts() for o in N}).fillna(0).astype(int).to_string())
        shown = []
        for c in CAUSES: shown += [p for p in pics if p[0]["cause"] == c][:3]
        if not shown: continue
        fig, ax = plt.subplots(len(shown), 3, figsize=(9, len(shown) * (4.6 if wr is not None else 2.4)), squeeze=False)
        for a, (r, im, when) in zip(ax, shown):
            for j in range(3):
                a[j].imshow(im[j]); a[j].axis("off"); a[j].set_title(f"round {r['round']} {r['block']} {r['cause']} t={when + (j - 1) * 2:.0f}s", fontsize=8)
        fig.tight_layout(); fig.savefig(f"{D}/failures.png", dpi=70); plt.close(fig)
