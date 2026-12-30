"""v2 demos: gripper state vs gripper action around the planned miss; where the hand waits during the retry.
Rollout of v1+v2 step 208040: where the hand hovers relative to green, how the gripper chatters."""
import glob,numpy as np,pandas as pd
exec(open("outputs/diagnostics/demo_grasp.py").read().split("N=[")[0])
N=["green","blue","red"]
for name in ("toyblocks-v1","toyblocks-v2-retry"):
    df=pd.concat([pd.read_parquet(f,columns=["episode_index","observation.state","action"]+[f"object_position.{o}_block" for o in N]) for f in sorted(glob.glob(f"datasets/hf/{name}/data/**/*.parquet",recursive=True))])
    S=np.stack(df["observation.state"].values);A=np.stack(df.action.values);w=S[:,7]+S[:,8]
    closing=(w<.07);act_open=A[:,7]>0
    print(f"\n== {name}: frames with fingers < 7 cm: {closing.mean():.1%}; of those, action says OPEN: {(closing&act_open).sum()/closing.sum():.1%}")
    if "v2" not in name: continue
    R=[]
    for ep,d in df.groupby("episode_index"):
        s=np.stack(d["observation.state"]);a=np.stack(d.action);ww=s[:,7]+s[:,8];c=np.nonzero((ww[:-1]>=.07)&(ww[1:]<.07))[0]
        b=np.array([d[f"object_position.{o}_block"].iloc[0] for o in N])
        for i in c:
            h=fk(s[i,:7]);k=int(np.argmin(np.linalg.norm(b[:,:2]-h[:2],axis=1)))
            j=i+1
            while j<len(ww)-1 and ww[j]<.07: j+=1
            # empty close = gripper reaches ~0 width (nothing between fingers)
            empty=ww[i:j].min()<.005
            R.append(dict(ep=ep,block=N[k],is_empty=empty,act_open_during=(a[i:j,7]>0).mean(),dur=(j-i)/60,dx=(h-b[k])[0]*100,dy=(h-b[k])[1]*100,dz=(h-b[k])[2]*100))
    R=pd.DataFrame(R);print(R.groupby("is_empty")[["act_open_during","dur","dx","dy","dz"]].median().round(2).assign(n=R.groupby("is_empty").size()).to_string())
    print("empty closes per block",R[R.is_empty].block.value_counts().to_dict())
