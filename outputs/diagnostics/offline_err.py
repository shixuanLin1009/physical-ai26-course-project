"""Open-loop error on training frames, in the rollout environment. Usage: offline_err.py <ckpt> <type> <n_episodes>"""
import sys, torch, numpy as np, pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
ckpt, typ, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
pol = get_policy_class(typ).from_pretrained(ckpt, local_files_only=True).to("cuda").eval()
pre, post = make_pre_post_processors(pol.config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cuda"}})
import os; DS = os.environ.get("DS", "toyblocks-v1"); ds = LeRobotDataset("lee3636/" + DS, root="datasets/hf/" + DS, delta_timestamps={"action": [i / 60 for i in range(50)]}, video_backend="pyav")
rows = []
for e in np.random.default_rng(0).choice(len(ds.meta.episodes), n, replace=False):
    s0 = int(ds.meta.episodes[int(e)]["dataset_from_index"])
    for sec in (0, 2, 4, 5, 6, 7, 10, 18, 20):
        it = ds[s0 + sec * 60]; gt = it["action"].numpy()
        b = {k: v.unsqueeze(0) for k, v in it.items() if k in ("observation.state", "observation.images.front", "observation.images.wrist")} | {"task": [it["task"]]}
        torch.manual_seed(0)
        with torch.inference_mode(): raw = pol.predict_action_chunk(pre(b))
        a = np.stack([post(raw[:, i]).float().cpu().numpy()[0] for i in range(raw.shape[1])]); m = min(16, len(a))
        hold = np.abs(it["observation.state"].numpy()[:7] - gt[:m, :7]).mean()
        rows.append(dict(sec=sec, mae16=np.abs(a[:m, :7] - gt[:m, :7]).mean(), mae_all=np.abs(a[:, :7] - gt[:len(a), :7]).mean(), hold16=hold, grip=(np.sign(a[:m, 7]) == np.sign(gt[:m, 7])).mean()))
df = pd.DataFrame(rows); print("RES", typ, "steps", raw.shape[1]); print(df.groupby("sec").mean().round(4).to_string()); print("RES mean", df.mean().round(4).to_dict())
