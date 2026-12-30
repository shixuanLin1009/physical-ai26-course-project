import numpy as np,pandas as pd,glob,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
cj=[f.name for f in fm.fontManager.ttflist if "CJK" in f.name];plt.rcParams["font.family"]=(cj[:1] or ["DejaVu Sans"]);print("font",cj[:1]);plt.rcParams["axes.unicode_minus"]=False
D="outputs/diagnostics/";g=pd.read_csv(D+"grasps.csv")
# slope of closing position on block position
def hands(run):
    out=[];k=0
    for f in sorted(glob.glob(D+f"trace_{run}/*.npz")):
        q=np.load(f);T,H=q["trace"],q["hand"]
        for e in range(T.shape[1]):
            w=H[:,e,7]
            for n,i in enumerate(np.nonzero((w[:-1]>=.07)&(w[1:]<.07))[0]): out.append([run,k,n,i/60,*H[i,e,:3],*T[60,e,:,:2].ravel()])
            k+=1
    return out
C=pd.DataFrame(sum([hands(r) for r in g.run.unique()],[]),columns="run round n s hx hy hz gx gy bx by rx ry".split());C["m"]=C.run.str[:4]
for m in ("groo","pi05"):
    f=C[(C.m==m)&(C.n==0)];print(m,"first closing n",len(f),"hand xy median",f[["hx","hy","hz","s"]].median().round(3).to_dict(),"std",f[["hx","hy"]].std().round(3).to_dict())
    for a in "xy":
        X=np.c_[np.ones(len(f)),f["g"+a],f["b"+a],f["r"+a]];b,*_=np.linalg.lstsq(X,f["h"+a],rcond=None);r=f["h"+a]-X@b;print("  ",a,"slope green/blue/red",b[1:].round(2),"R2 %.2f"%(1-r.var()/f["h"+a].var()))
C.to_csv(D+"closings_xy.csv",index=False)
dm=pd.read_csv(D+"demo_grasp.csv");dm=dm[dm.block=="green"]
f=g[g.run.str.startswith("groot")&(g.block=="green")&(g.dist<.06)].groupby(["run","round"]).head(1)
fig,ax=plt.subplots(2,1,figsize=(8,5.2),sharex=True,height_ratios=[1,1.5])
ax[0].hist(dm.dy,bins=np.arange(-2.5,1.6,.1),color="#8a8a85");ax[0].set_ylabel("示範次數");ax[0].set_title("示範資料：夾綠色時夾爪相對積木的 y 偏移（334 次）",loc="left",fontsize=11)
rng=np.random.default_rng(0)
for h,c,l,y in ((True,"#2a78d6","夾起",1),(False,"#e34948","夾空",0)):
    q=f[f.held==h];ax[1].scatter(q.dy*100,y+rng.uniform(-.25,.25,len(q)),c=c,s=26,alpha=.8);ax[1].text(1.5,y,f"{l} {len(q)} 次",color=c,va="center",ha="right")
ax[1].set_yticks([]);ax[1].set_ylim(-.5,1.5);ax[1].set_xlim(-2.5,1.6);ax[1].set_xlabel("夾爪 y − 積木 y（cm）");ax[1].set_title("GR00T ep1：每回合第一次夾綠色（seed 43、44，100 次）",loc="left",fontsize=11)
for a in ax: a.axvline(dm.dy.median(),color="#52514e",ls="--",lw=1);[a.spines[s].set_visible(False) for s in ("top","right")]
fig.tight_layout();fig.savefig(D+"green_offset.png",dpi=130)
y=f.dy*100;print(f.groupby(pd.cut(y,[-3,-1,-.6,-.3,0,1.1])).held.agg(["size","sum"]))
# montage
R=pd.read_csv(D+"fail_kinds.csv")
def pic(run,rd,ts):
    q=np.load(sorted(glob.glob(D+f"trace_{run}/*.npz"))[rd//5]);return [np.concatenate([q["frames"][min(int(t),len(q["frames"])-1),rd%5],q["wrist"][min(int(t),len(q["frames"])-1),rd%5]],1) for t in ts]
S="groot-n15-ep1-s43";P="pi05-ep1-s43"
F=lambda r,k,b:int(R[(R.run==r)&(R.cause==k)&(R.block==b)]["round"].iloc[0])
def first(run,rd,b): return pd.read_csv(D+f"trace_{run}/failures.csv").loc[rd,b+"_when"]
a=F(S,"touched","green");bb=F(P,"off_table","blue");t1=first(S,a,"green");t2=first(P,bb,"blue")
c=C[(C.run==P)&(C["round"]==F(P,"untouched","green"))].iloc[0]
rows=[("GR00T：夾空，綠色被擠開",S,a,[t1-1,t1,t1+2]),("GR00T：夾空後停在籃子上方不動",S,a,[20,40,58]),("pi0.5：在離積木很遠處閉合",P,int(c["round"]),[c.s-1,c.s,c.s+2]),("pi0.5：碰到藍色，滾下桌",P,bb,[t2-1,t2,t2+2])]
fig,ax=plt.subplots(4,3,figsize=(13,8))
for r,(l,run,rd,ts) in enumerate(rows):
    for j,im in enumerate(pic(run,rd,ts)): ax[r,j].imshow(im);ax[r,j].axis("off");ax[r,j].set_title((l+"　" if j==0 else "")+f"{ts[j]:.0f} 秒",fontsize=10,loc="left")
fig.tight_layout();fig.savefig(D+"failure_montage.png",dpi=100)
