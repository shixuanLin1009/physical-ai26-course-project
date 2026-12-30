"""Does the policy use the images? Keep the state, take the images from another episode at the same second (green >= 6 cm away), and compare.
Also the reverse (state from the other episode). Usage: image_swap.py <ckpt> <type> <n>"""
import sys, torch, numpy as np, pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
ckpt, typ, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
pol = get_policy_class(typ).from_pretrained(ckpt, local_files_only=True).to("cuda").eval()
pre, post = make_pre_post_processors(pol.config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cuda"}})
ds = LeRobotDataset("lee3636/toyblocks-v1", root="datasets/hf/toyblocks-v1", delta_timestamps={"action": [i / 60 for i in range(50)]}, video_backend="pyav")
E = np.random.default_rng(1).permutation(len(ds.meta.episodes)); s0 = lambda e: int(ds.meta.episodes[int(e)]["dataset_from_index"])
pos = {int(e): ds.hf_dataset[s0(e)]["object_position.green_block"].numpy()[:2] for e in E[:3 * n]}
def pred(state, img, task):
    b = {"observation.state": state["observation.state"][None], "task": [task]} | {k: img[k][None] for k in ("observation.images.front", "observation.images.wrist")}
    torch.manual_seed(0)
    with torch.inference_mode(): raw = pol.predict_action_chunk(pre(b))
    return np.stack([post(raw[:, i]).float().cpu().numpy()[0] for i in range(min(16, raw.shape[1]))])[:, :7]
rows = []
for e in E[:n]:
    o = next(int(x) for x in E[:3 * n] if np.linalg.norm(pos[int(x)] - pos[int(e)]) > .06)
    for sec in (1, 2, 3, 4):
        A, B = ds[s0(e) + sec * 60], ds[s0(o) + sec * 60]; g = A["action"].numpy()[:16, :7]; gb = B["action"].numpy()[:16, :7]
        p, q, r = pred(A, A, A["task"]), pred(A, B, A["task"]), pred(B, A, A["task"]); m = lambda x, y: np.abs(x - y).mean()
        rows.append(dict(sec=sec, err=m(p, g), err_img_swapped=m(q, g), err_state_swapped=m(r, g), demos_differ=m(g, gb), img_effect=m(p, q), state_effect=m(p, r)))
d = pd.DataFrame(rows); print("RES", typ); print(d.groupby("sec").mean().round(4).to_string()); print("RES mean", d.mean().round(4).to_dict())
