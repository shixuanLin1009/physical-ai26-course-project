"""Gripper command each model predicts on v1 training frames around the first grasp (closing starts at frame c).
Usage (in .venv-sim): grip_test.py <ckpt>... ; prints share of 'close' commands over the 16-step chunk."""
import sys,torch,numpy as np,pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
ds=LeRobotDataset("lee3636/toyblocks-v1",root="datasets/hf/toyblocks-v1",video_backend="pyav")
eps=np.random.default_rng(1).choice(len(ds.meta.episodes),16,replace=False)
import os
OFF=(-30,-10,0,5,10,20,40,80)
EMPTY=os.environ.get("EMPTY")  # set: fingers forced shut (nothing held) from the closing frame on
for ck in sys.argv[1:]:
    pol=get_policy_class("groot").from_pretrained(ck,local_files_only=True).to("cuda").eval()
    pre,post=make_pre_post_processors(pol.config,pretrained_path=ck,preprocessor_overrides={"device_processor":{"device":"cuda"}})
    rows=[]
    for e in eps:
        s0=int(ds.meta.episodes[int(e)]["dataset_from_index"]);s1=int(ds.meta.episodes[int(e)]["dataset_to_index"])
        st=np.stack([ds.hf_dataset[i]["observation.state"].numpy() for i in range(s0+300,s0+420)]);w=st[:,7]+st[:,8]
        c=s0+300+int(np.argmax(w<.07))
        for o in OFF:
            it=ds[c+o];it=dict(it)
            if EMPTY and o>=0: it["observation.state"]=it["observation.state"].clone(); it["observation.state"][7:9]=0.0
            b={k:v.unsqueeze(0) for k,v in it.items() if k in ("observation.state","observation.images.front","observation.images.wrist")}|{"task":[it["task"]]}
            torch.manual_seed(0)
            with torch.inference_mode(): raw=pol.predict_action_chunk(pre(b))
            g=np.array([post(raw[:,i]).float().cpu().numpy()[0,7] for i in range(raw.shape[1])])
            rows.append(dict(off=o,width=float(it["observation.state"][7]+it["observation.state"][8]),close=(g<0).mean(),gt_close=float(it["action"][7]<0)))
    R=pd.DataFrame(rows);print("RES",ck);print(R.groupby("off")[["width","gt_close","close"]].mean().round(2).to_string())
