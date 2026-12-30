"""Per-episode factors and failure details. Usage: deep.py <trace name> <rollout log> -> prints tables, writes <trace dir>/episodes.csv"""
import sys, glob, json, numpy as np, pandas as pd
name, log = sys.argv[1:3]; D=f"outputs/diagnostics/trace_{name}"
N=["green","blue","red"]
head,*eps=[json.loads(l) for l in open(log)]
ds=pd.concat(pd.read_parquet(f,columns=["episode_index","frame_index"]+[f"object_position.{o}_block" for o in N]) for f in glob.glob("datasets/hf/toyblocks-v1/data/**/*.parquet",recursive=True))
first=ds.sort_values("frame_index").groupby("episode_index").first()
demo={o:np.stack(first[f"object_position.{o}_block"])[:,:2] for o in N}
rows=[]; i=0
for f in sorted(glob.glob(f"{D}/*.npz")):
    q=np.load(f); T=q["trace"]
    for e in range(T.shape[1]):
        t=T[:,e]; t=t[~np.isnan(t[:,0,0])]; r=t[60]; ep=eps[i]; i+=1
        fx=ep["factors"]; lift=(t[60:,:,2]>r[:,2]+.05)
        d=dict(ep=ep["episode"], ok=ep["status"]=="succeeded", secs=len(t)/60,
               intensity=fx["lighting"]["rect_light"][0], temp=fx["lighting"]["rect_light"][1],
               color_text="green object" in ep["instruction"])
        for k,o in enumerate(N):
            lifted=lift[:,k].any(); disp=np.linalg.norm(t[60:,k,:2]-r[k,:2],axis=1)
            pre=disp[:np.argmax(lift[:,k])] if lifted else disp
            p=np.array(fx["object_position"][f"{o}_block"][:2])
            d|={f"{o}_lift_s":(np.argmax(lift[:,k])+60)/60 if lifted else np.nan,
                f"{o}_touched":bool((pre>0.01).any()) , f"{o}_pushed_cm":pre.max()*100 if len(pre) else 0,
                f"{o}_nn_cm":np.min(np.linalg.norm(demo[o]-p,axis=1))*100,
                f"{o}_n3cm":int((np.linalg.norm(demo[o]-p,axis=1)<0.03).sum())}
        rows.append(d)
df=pd.DataFrame(rows); df.to_csv(f"{D}/episodes.csv",index=False)
pd.set_option("display.width",200)
print(f"== {name}: {df.ok.sum()}/{len(df)}")
g=df.green_lift_s.notna()
print("green: lifted",g.sum(),"| not lifted but touched(>1cm)",(~g&df.green_touched).sum(),"| untouched",(~g&~df.green_touched).sum())
print("green lift time s: median",df.green_lift_s.median().round(1),"range",df.green_lift_s.min().round(1),df.green_lift_s.max().round(1))
print("success finish s:",np.sort(df.secs[df.ok].round(1).values))
for col in ["color_text"]:
    print("by",col, df.groupby(col).ok.agg(["sum","count"]).to_dict("index"))
df["int_bin"]=pd.cut(df.intensity,[2500,4333,6167,8000]); df["temp_bin"]=pd.cut(df.temp,[3000,4167,5333,6500])
print(df.groupby("int_bin",observed=True).agg(ok=("ok","sum"),n=("ok","size"),green=("green_lift_s",lambda s:s.notna().sum())))
print(df.groupby("temp_bin",observed=True).agg(ok=("ok","sum"),n=("ok","size"),green=("green_lift_s",lambda s:s.notna().sum())))
print("green start: nearest demo cm / demos within 3cm, by green lifted")
print(df.groupby(g).agg(nn=("green_nn_cm","median"),n3=("green_n3cm","median"),count=("ok","size")))
