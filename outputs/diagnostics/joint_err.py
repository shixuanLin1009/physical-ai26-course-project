"""Per-joint open-loop error on v1 training frames, in rad and in each model's own min-max units. Usage (.venv-sim): joint_err.py <ckpt>..."""
import sys,torch,numpy as np
from safetensors.torch import load_file
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
ds=LeRobotDataset("lee3636/toyblocks-v1",root="datasets/hf/toyblocks-v1",delta_timestamps={"action":[i/60 for i in range(16)]},video_backend="pyav")
eps=np.random.default_rng(0).choice(len(ds.meta.episodes),12,replace=False)
for ck in sys.argv[1:]:
    st=load_file(f"{ck}/policy_postprocessor_step_0_groot_action_unpack_unnormalize_v1.safetensors");rng=(st["action.max"]-st["action.min"]).numpy()[:7]
    pol=get_policy_class("groot").from_pretrained(ck,local_files_only=True).to("cuda").eval()
    pre,post=make_pre_post_processors(pol.config,pretrained_path=ck,preprocessor_overrides={"device_processor":{"device":"cuda"}})
    E=[]
    for e in eps:
        s0=int(ds.meta.episodes[int(e)]["dataset_from_index"])
        for sec in (1,3,5,6,8,12,16,20,24,28,32):
            it=ds[s0+sec*60];gt=it["action"].numpy()[:16,:7]
            b={k:v.unsqueeze(0) for k,v in it.items() if k in ("observation.state","observation.images.front","observation.images.wrist")}|{"task":[it["task"]]}
            torch.manual_seed(0)
            with torch.inference_mode(): raw=pol.predict_action_chunk(pre(b))
            a=np.stack([post(raw[:,i]).float().cpu().numpy()[0,:7] for i in range(raw.shape[1])]);E.append(np.abs(a-gt).mean(0))
    E=np.array(E).mean(0);print("RES",ck.split("/")[-1],"rad",E.round(4).tolist(),"| range",rng.round(2).tolist(),"| normalized",(E/rng*2).round(4).tolist(),"| mean rad %.4f norm %.4f"%(E.mean(),(E/rng*2).mean()))
