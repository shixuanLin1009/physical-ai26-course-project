import numpy as np,glob,pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S="outputs/diagnostics/h_sweep"; N=["green","blue","red"]
d=pd.concat(pd.read_parquet(f) for f in glob.glob("datasets/local/toyblocks_evalrange/data/**/*.parquet",recursive=True)).sort_values(["episode_index","frame_index"])
ep=d[d.episode_index==0]
for i,o in enumerate(N):
    z=np.stack(ep[f"object_position.{o}_block"]); m=np.where(z[:,2]>z[60,2]+.05)[0]; print("demo",o,"lifted t=",m[0]/60,"-",m[-1]/60)
for h in(100,30):
    tot=[]
    for f in sorted(glob.glob(f"{S}/trace_h{h}/*.npz")):
        q=np.load(f); T=q["trace"]
        for e in range(T.shape[1]):
            t=T[:,e]; t=t[~np.isnan(t[:,0,0])]
            rest=t[60]; end=t[-1]
            lift=(t[60:,:,2]>rest[:,2]+.05).any(0)
            off=end-np.array([3.0,.8,.36348]) # box yawed 90deg: local x=world y, local y=-world x
            inb=(abs(off[:,1])<.135)&(abs(off[:,0])<.094)&(off[:,2]>0)&(off[:,2]<.11)
            first=[(np.where(t[60:,k,2]>rest[k,2]+.05)[0][0]/60+1 if lift[k] else np.nan) for k in range(3)]
            moved=np.linalg.norm(end[:,:2]-rest[:,:2],axis=1)
            tot.append((lift,inb,moved)); print(h,f[-7:-4],e,"ok" if q["ok"][e] else "--","lift",lift.astype(int),"in",inb.astype(int),"tlift",np.round(first,1),"moved",moved.round(2),"len",round(len(t)/60,1))
    print(h,"n",len(tot),"lifted",dict(zip(N,sum(x[0].astype(int) for x in tot))),"in box",dict(zip(N,sum(x[1].astype(int) for x in tot))),"count in",np.bincount([x[1].sum() for x in tot],minlength=4))
q=np.load(sorted(glob.glob(f"{S}/trace_h100/*.npz"))[0])["frames"]; print(q.shape)
fig,ax=plt.subplots(5,8,figsize=(20,10))
for e in range(5):
    for j,k in enumerate(np.linspace(0,len(q)-1,8).astype(int)): ax[e,j].imshow(q[k,e]);ax[e,j].set_title(f"ep{e} t={k*2}s",fontsize=8);ax[e,j].axis("off")
plt.tight_layout();plt.savefig(S+"/frames.png",dpi=70)
