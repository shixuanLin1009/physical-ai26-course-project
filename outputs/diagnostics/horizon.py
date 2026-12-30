"""pi0.5 ep1, seed 42: replanning every 50 vs every 10 steps. Writes horizon.png"""
import glob,json,numpy as np,pandas as pd,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Noto Sans CJK JP";plt.rcParams["axes.unicode_minus"]=False
D="outputs/diagnostics/";N=["green","blue","red"];R={"每 50 步":"pi05-ep1-s42","每 10 步":"pi05-ep1-h10-s42"};col=["#8a8a85","#2a78d6"]
g=pd.read_csv(D+"grasps_h10.csv")
a,b=[[json.dumps({k:json.loads(x)[k] for k in ("factors","instruction")}) for x in open(f"outputs/rollout/{l}.jsonl") if '"type": "episode"' in x] for l in ("20261221-113546","20261221-185304")]
def near(x,y):
    x,y=json.loads(x),json.loads(y);p=lambda q:np.array(sum(q["factors"]["object_position"].values(),[]));return x["instruction"]==y["instruction"] and np.abs(p(x)-p(y)).max()<1e-3
print("same start conditions:",sum(near(x,y) for x,y in zip(a,b)),"/ 50")
fig,ax=plt.subplots(1,3,figsize=(13,4))
for i,(l,r) in enumerate(R.items()):
    f=pd.read_csv(D+f"trace_{r}/failures.csv");lift=f[N].isin(["in_box","lost"]);n=np.bincount(lift.sum(axis=1),minlength=4);q=g[g.run==r]
    C=[];idle=[];k=0;path=[]
    for p in sorted(glob.glob(D+f"trace_{r}/*.npz")):
        z=np.load(p);T,H=z["trace"],z["hand"]
        for e in range(H.shape[1]):
            w=H[:,e,7];c=np.nonzero((w[:-1]>=.07)&(w[1:]<.07))[0]
            if len(c):C.append([*H[c[0],e,:2],*T[60,e,:,:2].ravel()])
            h=H[:,e];h=h[~np.isnan(h[:,0])];far=np.linalg.norm(h[:,:3]-h[-1,:3],axis=1)>.02;idle.append((len(h)-1-np.max(np.nonzero(far)[0]))/60)
    C=np.array(C);r2=[]
    for d in (0,1):
        X=np.c_[np.ones(len(C)),C[:,2+d],C[:,4+d],C[:,6+d]];y=C[:,d];b_,*_=np.linalg.lstsq(X,y,rcond=None);r2.append(1-(y-X@b_).var()/y.var())
    # rounds whose blocks were lifted by first close-by attempt
    print(l,"success",f.ok.sum(),"| lifted 0/1/2/3",n,"| lifted green/blue/red",lift.sum().tolist(),"| blue off table",(f.blue=="off_table").sum(),"| closings",len(q),"far>6cm",(q.dist>.06).sum(),"median dist cm %.1f"%(q.dist.median()*100),"held",q.held.sum(),"| R2 xy",np.round(r2,2),"| idle>=10s",(np.array(idle)>=10).sum(),"median %.1f"%np.median(idle))
    print("   first closing block",q.groupby("round").head(1).block.value_counts().to_dict(),"dist %.1f cm"%(q.groupby("round").head(1).dist.median()*100),"| causes",f.cause.value_counts().to_dict())
    ax[0].bar(np.arange(4)+(i-.5)*.38,n,.36,color=col[i],label=l);[ax[0].text(j+(i-.5)*.38,v+.5,v,ha="center",fontsize=9) for j,v in enumerate(n)]
    x=np.sort(q.dist*100);ax[1].plot(x,np.arange(1,len(x)+1)/len(x)*100,color=col[i],label=f"{l}（{len(x)} 次）")
    v=[(f.blue=="off_table").sum(),lift.green.sum(),lift.blue.sum(),lift.red.sum()];ax[2].bar(np.arange(4)+(i-.5)*.38,v,.36,color=col[i]);[ax[2].text(j+(i-.5)*.38,u+.3,u,ha="center",fontsize=9) for j,u in enumerate(v)]
ax[0].set_xticks(range(4),[f"{j} 塊" for j in range(4)]);ax[0].set_ylabel("回合數");ax[0].set_title("每回合夾起幾塊",loc="left");ax[0].legend(frameon=False)
ax[1].set_xlabel("夾爪閉合時離最近積木（cm）");ax[1].set_ylabel("累積比例（%）");ax[1].set_title("閉合位置離積木多遠",loc="left");ax[1].axvline(6,color="#52514e",ls="--",lw=1);ax[1].legend(frameon=False)
ax[2].set_xticks(range(4),["藍滾下桌","夾起綠","夾起藍","夾起紅"]);ax[2].set_title("回合數",loc="left")
[a.spines[s].set_visible(False) for a in ax for s in ("top","right")];fig.tight_layout();fig.savefig(D+"horizon.png",dpi=110)
