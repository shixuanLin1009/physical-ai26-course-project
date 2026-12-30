"""Same observation, two task texts: GR00T action-chunk error vs the demonstration. Usage: offline_text.py <ckpt> <n_episodes>"""
import sys, torch, numpy as np, pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.groot.modeling_groot import GrootPolicy
from lerobot.policies.factory import make_pre_post_processors
ckpt, n_ep = sys.argv[1], int(sys.argv[2])
TXT = {"name": "pick up the bridge, the cylinder and the triangle and place them into the storage box.",
       "color": "pick up the green object, the blue object and the red object and place them into the storage box."}
pol = GrootPolicy.from_pretrained(ckpt).to("cuda").eval()
pre, post = make_pre_post_processors(pol.config, pretrained_path=ckpt)
H = pol.config.chunk_size
ds = LeRobotDataset("lee3636/toyblocks-v1", root="datasets/hf/toyblocks-v1", delta_timestamps={"action": [i / 60 for i in range(H)]})
eps = ds.meta.episodes
rng = np.random.default_rng(0); pick = rng.choice(len(eps), n_ep, replace=False)
rows = []
for e in pick:
    start = int(eps[int(e)]["dataset_from_index"])
    for sec in (4.0, 5.0, 6.0):  # approaching / grasping the green block (demo lift ~6.9 s)
        item = ds[start + int(sec * 60)]
        gt = item["action"].numpy()[:16]  # GR00T predicts 16 steps
        out = {}
        for k, txt in TXT.items():
            b = {kk: (v.unsqueeze(0) if torch.is_tensor(v) else v) for kk, v in item.items() if kk.startswith("observation")}
            b["task"] = [txt]
            torch.manual_seed(0)
            with torch.inference_mode():
                raw = pol.predict_action_chunk(pre(b)); a = np.stack([post(raw[:, i]).float().cpu().numpy()[0] for i in range(raw.shape[1])])
            out[k] = a
        r = dict(ep=int(e), sec=sec, recorded_text=item["task"])
        for k, a in out.items():
            r[f"{k}_joint_mae"] = np.abs(a[:, :7] - gt[:, :7]).mean()
            r[f"{k}_grip_agree"] = (np.sign(a[:, 7]) == np.sign(gt[:, 7])).mean()
        r["name_vs_color_mae"] = np.abs(out["name"][:, :7] - out["color"][:, :7]).mean()
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv("outputs/diagnostics/offline_text.csv", index=False)
pd.set_option("display.width", 200)
print(df[[c for c in df.columns if c.endswith(("mae", "agree"))]].describe().round(4))
print(df.groupby("sec")[["name_joint_mae", "color_joint_mae", "name_vs_color_mae", "name_grip_agree", "color_grip_agree"]].mean().round(4))
print("frames where color text closer to demo:", (df.color_joint_mae < df.name_joint_mae).mean().round(2))
