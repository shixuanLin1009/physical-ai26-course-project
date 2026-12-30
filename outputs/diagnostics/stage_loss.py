"""Figure stage_loss.png: funnel, blue/red closing positions, blue success vs blue y. Prints checks per seed, demo density, sample size."""
import glob,json,numpy as np,pandas as pd,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Noto Sans CJK JP";plt.rcParams["axes.unicode_minus"]=False
D="outputs/diagnostics/";A=pd.read_pickle(D+"baseline_rounds.pkl");A=A[A.m=="groo"].reset_index(drop=True)
P=[json.loads(x)["factors"]["object_position"] for x in A.raw]
for b in ("green","blue","red"):
    for i,a in enumerate("xy"): A[b[0]+a]=[p[b+"_block"][i] for p in P]
g,b,r=[A[c]=="in_box" for c in ("green","blue","red")]
Q=A[g].assign(bin=b[g]);Q["hi"]=Q.by>=.835
print("blue by y, per seed:\n",Q.groupby(["run","hi"]).bin.agg(["size","sum"]))
S=A[b].assign(rin=r[b]);S["lo"]=S.rx<S.rx.median();print("red x median",S.rx.median(),"\n",S.groupby(["run","lo"]).rin.agg(["size","sum"]))
d=pd.concat([pd.read_parquet(f,columns=["episode_index","object_position.blue_block","object_position.red_block"]) for f in sorted(glob.glob("datasets/hf/toyblocks-v1/data/**/*.parquet",recursive=True))]).groupby("episode_index").first()
bl=np.stack(d["object_position.blue_block"]);rd=np.stack(d["object_position.red_block"])
near=lambda X,x,y,R:int((np.hypot(X[:,0]-x,X[:,1]-y)<R).sum())
Q["nd"]=[near(bl,x,y,.03) for x,y in zip(Q.bx,Q.by)];S["nd"]=[near(rd,x,y,.03) for x,y in zip(S.rx,S.ry)]
print("demos within 3 cm: blue hi/lo",Q.groupby("hi").nd.median().to_dict(),"by result",Q.groupby("bin").nd.median().to_dict(),"| red lo/hi",S.groupby("lo").nd.median().to_dict())
# ceiling if a stage were perfect; sample size
pg,pb,pr=g.mean(),b[g].mean(),r[b].mean();print("stages %.2f %.2f %.2f"%(pg,pb,pr),"| perfect g %.2f b %.2f r %.2f | g&b %.2f"%(pb*pr,pg*pr,pg*pb,pr))
rng=np.random.default_rng(0);from baseline import fisher_exact
for n in (50,150,300):
    print(n,{p:round(np.mean([fisher_exact([[k,n-k],[c,n-c]])[1]<.05 for k,c in zip(rng.binomial(n,p,400),rng.binomial(n,.233,400))]),2) for p in (.3,.35,.4,.5)})
C=pd.read_csv(D+"closings_xy.csv");C=C[C.run.isin(["groot-n15-ep1-s43","groot-n15-ep1-s44"])].drop(columns=["bx","by","rx","ry","gx","gy","m"]).merge(A,on=["run","round"])
B=C[(C.s_x>15 if "s_x" in C else C.s>15)&(C.green=="in_box")].groupby(["run","round"]).head(1)
fig,ax=plt.subplots(1,3,figsize=(15,4.8),width_ratios=[.9,1.25,1])
v=[150,g.sum(),b.sum(),r.sum()];ax[0].bar(range(4),v,color=["#b9b8b2"]+["#2a78d6"]*3,width=.65)
for i,x in enumerate(v): ax[0].text(i,x+2,f"{x}"+(f"\n(過關 {x/v[i-1]:.0%})" if i else ""),ha="center",fontsize=10)
ax[0].set_xticks(range(4),["全部回合","綠進盒","藍進盒","紅進盒"]);ax[0].set_ylim(0,175);ax[0].set_yticks([]);ax[0].set_title("每一關都掉三到四成五",loc="left",fontsize=11)
for x,y,c,l in ((A.gx,A.gy,"#7fbf7f","綠色起點"),(A.bx,A.by,"#9ec5f4","藍色起點")): ax[1].scatter(x,y,s=70,c=c,alpha=.25,lw=0,label=l)
for k,c,m,l in (("in_box","#1a4f91","o","夾藍成功"),("miss","#eb6834","s","碰到／滾走／掉落"),("untouched","#c0262b","X","沒碰到藍色")):
    q=B[B.blue.isin(["touched","off_table","lost"])] if k=="miss" else B[B.blue==k];ax[1].scatter(q.hx,q.hy,c=c,marker=m,s=36,label=f"{l}（{len(q)}）")
ax[1].set_xlabel("x（m）");ax[1].set_ylabel("y（m）");ax[1].legend(fontsize=8,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.14));ax[1].set_title("綠色放好後，夾爪在哪裡閉合（seed 43、44）",loc="left",fontsize=11)
q=Q.groupby(pd.cut(Q.by,[.789,.805,.82,.835,.851]),observed=True).bin.agg(["size","sum"]);print(q)
ax[2].bar(range(len(q)),q["sum"]/q["size"],color="#2a78d6",width=.65);ax[2].set_xticks(range(len(q)),["79–80.5","80.5–82","82–83.5","83.5–85"][:len(q)])
for i,(n,s) in enumerate(zip(q["size"],q["sum"])): ax[2].text(i,s/n+.02,f"{s}/{n}",ha="center")
ax[2].set_ylim(0,1);ax[2].set_xlabel("藍色起點 y（cm）");ax[2].set_ylabel("藍色進盒比例");ax[2].set_title("藍色越靠 +y 越常失敗（三個 seed）",loc="left",fontsize=11)
for a in ax:[a.spines[s].set_visible(False) for s in ("top","right")]
fig.tight_layout();fig.savefig(D+"stage_loss.png",dpi=120)
