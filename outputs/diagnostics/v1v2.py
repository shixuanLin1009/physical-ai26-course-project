"""Compare GR00T ep1 with the v1+v2 checkpoints: offline error, success, green touched, closings per round. Figure v1v2.png."""
import glob,numpy as np,pandas as pd,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Noto Sans CJK JP";plt.rcParams["axes.unicode_minus"]=False
D="outputs/diagnostics/"
M={"GR00T ep1":(["groot-n15-ep1","groot-n15-ep1-s43","groot-n15-ep1-s44"],0.0111),"v1+v2 step 104020":(["groot-v1v2-s42","groot-v1v2-s43"],0.0271),"v1+v2 step 208040":(["groot-v1v2-1ep-s42","groot-v1v2-1ep-s43","groot-v1v2-1ep-s44"],0.0231)}
rows=[]
for m,(runs,off) in M.items():
    F=pd.concat([pd.read_csv(D+f"trace_{r}/failures.csv") for r in runs]);cl=[]
    for r in runs:
        for f in sorted(glob.glob(D+f"trace_{r}/*.npz")):
            q=np.load(f)
            if "hand" not in q: continue
            w=q["hand"][:,:,7];cl+=list(((w[:-1]>=.07)&(w[1:]<.07)).sum(0))
    rows.append(dict(m=m,off=off,n=len(F),ok=int(F.ok.sum()),green_touched=int((F.green!="untouched").sum()),green_in=int((F.green=="in_box").sum()),closings=np.median(cl)))
R=pd.DataFrame(rows);print(R.to_string())
fig,ax=plt.subplots(1,3,figsize=(14,3.8));c=["#2a78d6","#b9b8b2","#8a8a85"]
ax[0].bar(R.m,R.off,color=c);ax[0].axhline(.0285,ls="--",color="#c0262b");ax[0].text(2.45,.0289,"手臂不動 0.0285",ha="right",color="#c0262b",fontsize=9);ax[0].set_title("離線預測誤差（rad，越低越好）",loc="left",fontsize=11)
ax[1].bar(R.m,R.green_in/R.n,color=c);[ax[1].text(i,v/n+.01,f"{v}/{n}",ha="center") for i,(v,n) in enumerate(zip(R.green_in,R.n))];ax[1].set_title("綠色進盒比例",loc="left",fontsize=11);ax[1].set_ylim(0,.7)
ax[2].bar(R.m,R.closings,color=c);[ax[2].text(i,v+1,f"{v:.0f}",ha="center") for i,v in enumerate(R.closings)];ax[2].set_title("每回合夾爪閉合次數（中位數）",loc="left",fontsize=11)
for a in ax:[a.spines[s].set_visible(False) for s in ("top","right")];a.tick_params(axis="x",labelsize=9)
fig.tight_layout();fig.savefig(D+"v1v2.png",dpi=120)
