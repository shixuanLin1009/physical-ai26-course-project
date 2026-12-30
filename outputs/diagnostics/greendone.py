"""Green-already-placed test (seed 43) vs the baseline seed 43 rounds where green ended in the box. Figure greendone.png."""
import glob,numpy as np,pandas as pd,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Noto Sans CJK JP";plt.rcParams["axes.unicode_minus"]=False
from baseline import fisher_exact
D="outputs/diagnostics/";B=["green","blue","red"]
def closings(run,t0):
    out=[];k=0
    for f in sorted(glob.glob(D+f"trace_{run}/*.npz")):
        q=np.load(f);T,H=q["trace"],q["hand"]
        for e in range(T.shape[1]):
            w=H[:,e,7];i=np.nonzero((w[:-1]>=.07)&(w[1:]<.07))[0];i=i[i>t0]
            out.append(dict(round=k,hx=H[i[0],e,0] if len(i) else np.nan,hy=H[i[0],e,1] if len(i) else np.nan,s=i[0]/60 if len(i) else np.nan,bx=T[61,e,1,0],by=T[61,e,1,1],gx=T[61,e,0,0] if t0 else np.nan));k+=1
    return pd.DataFrame(out)
n=pd.read_csv(D+"trace_greendone-arm-s43/failures.csv");b=pd.read_csv(D+"trace_groot-n15-ep1-s43/failures.csv")
p=pd.read_csv(D+"trace_greendone-arm-s43_partial25/failures.csv")
cn=closings("greendone-arm-s43",0).merge(n,on="round");cb=closings("groot-n15-ep1-s43",8*60).merge(b,on="round");cb=cb[cb.green=="in_box"]
def kind(d): return np.where(d.blue=="in_box","in",np.where(d.blue=="untouched","untouched","miss"))
cn["k"]=kind(cn);cb["k"]=kind(cb);p["k"]=kind(p)
for nm,d in (("test",cn),("rerun25",p),("baseline|green",cb)): print(nm,len(d),d.k.value_counts().to_dict(),"ok",int(d.ok.sum()),"red in",int((d.red=="in_box").sum()))
t=[[int((cn.k=="in").sum()),int((cn.k!="in").sum())],[int((cb.k=="in").sum()),int((cb.k!="in").sum())]];print("blue in, fisher",t,fisher_exact(t)[1])
t=[[int((cn.k=="untouched").sum()),len(cn)-int((cn.k=="untouched").sum())],[int((cb.k=="untouched").sum()),len(cb)-int((cb.k=="untouched").sum())]];print("untouched, fisher",t,fisher_exact(t)[1])
u=cn[cn.k=="untouched"];print("untouched first closing x",u.hx.round(3).tolist(),"blue x",u.bx.round(3).tolist(),"s",u.s.round(1).tolist())
hi=cn.by>=.835;print("test blue by y>=.835",cn[hi].k.value_counts().to_dict(),"else",cn[~hi].k.value_counts().to_dict())
print("paired with baseline green-in rounds:",pd.crosstab(cn.set_index("round").k.reindex(cb["round"]).values,cb.k.values))
fig,ax=plt.subplots(1,2,figsize=(13,4.8),width_ratios=[1,1.3])
lab={"in":"藍色進盒","miss":"碰到但沒進盒","untouched":"沒碰到藍色"};col={"in":"#2a78d6","miss":"#eb6834","untouched":"#c0262b"}
rows=[("原本：綠色自己放好的回合",cb),("測試：綠色直接放好",cn)]
for i,(l,d) in enumerate(rows):
    left=0
    for k in ("in","miss","untouched"):
        v=(d.k==k).mean();ax[0].barh(i,v,left=left,color=col[k],label=lab[k] if i==0 else None)
        if v>.05: ax[0].text(left+v/2,i,f"{(d.k==k).sum()}/{len(d)}",ha="center",va="center",color="white",fontsize=10)
        left+=v
ax[0].set_yticks(range(2),[r[0] for r in rows]);ax[0].set_xlim(0,1);ax[0].set_xlabel("回合比例（seed 43）");ax[0].legend(fontsize=9,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.18));ax[0].set_title("藍色這一關的結果",loc="left",fontsize=11)
ax[1].scatter(cn.gx if cn.gx.notna().any() else [],[],s=0)
from json import loads
A=pd.read_pickle(D+"baseline_rounds.pkl");A=A[A.run=="groot-n15-ep1-s43"].reset_index(drop=True)
G=np.array([loads(x)["factors"]["object_position"]["green_block"][:2] for x in A.raw])
ax[1].scatter(G[:,0],G[:,1],s=70,c="#7fbf7f",alpha=.3,lw=0,label="綠色原本的起點");ax[1].scatter(cn.bx,cn.by,s=70,c="#9ec5f4",alpha=.4,lw=0,label="藍色起點")
for k,m in (("in","o"),("miss","s"),("untouched","X")): q=cn[cn.k==k];ax[1].scatter(q.hx,q.hy,c=col[k],marker=m,s=36,label=f"{lab[k]}（{len(q)}）")
ax[1].set_xlabel("x（m）");ax[1].set_ylabel("y（m）");ax[1].legend(fontsize=8,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.14));ax[1].set_title("測試中夾爪第一次閉合的位置",loc="left",fontsize=11)
for a in ax:[a.spines[s].set_visible(False) for s in ("top","right")]
fig.tight_layout();fig.savefig(D+"greendone.png",dpi=120)
