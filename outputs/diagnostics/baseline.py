import pandas as pd,numpy as np,json,glob
from math import comb
def fisher_exact(t):
    (a,b),(c,d)=t;n=a+b+c+d;r=a+b;k=a+c;P=lambda x:comb(k,x)*comb(n-k,r-x)/comb(n,r);p0=P(a)
    return None,sum(P(x) for x in range(max(0,r+k-n),min(r,k)+1) if P(x)<=p0*(1+1e-9))
class _R: pass
def mannwhitneyu(a,b,B=20000):  # permutation test on the difference of means
    a,b=np.asarray(a),np.asarray(b);x=np.r_[a,b];rng=np.random.default_rng(0);d=abs(a.mean()-b.mean());r=_R()
    r.pvalue=(1+sum(abs((y:=rng.permutation(x))[:len(a)].mean()-y[len(a):].mean())>=d-1e-12 for _ in range(B)))/(B+1);return r
from math import sqrt
D="outputs/diagnostics/"
def wil(k,n,z=1.96):
    p=k/n;c=(p+z*z/2/n)/(1+z*z/n);h=z*sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n);return f"{k}/{n} {p:.1%} [{c-h:.1%},{c+h:.1%}]"
print("GR00T",wil(35,150),"| pi",wil(0,150),"| fisher",fisher_exact([[35,115],[0,150]])[1])
# run name -> (checkpoint short name, seed, legacy log id); log id now comes from outputs/rollout/index.json when available
def _short(p):
    parts=p.split("/")
    return parts[parts.index("train")+1] if "train" in parts else (parts[parts.index("hf_models")+1] if "hf_models" in parts else parts[-1])
IDX={}
try:
    for _id,_v in json.load(open("outputs/rollout/index.json")).items():
        if isinstance(_v,dict) and _v.get("checkpoint"): IDX[(_short(_v["checkpoint"]),_v.get("seed"))]=_id
except (OSError,ValueError): pass
FALLBACK={"groot-n15-ep1":("groot-n15-ep1",42,"20261220-120323"),"groot-n15-ep1-s43":("groot-n15-ep1",43,"20261221-120904"),"groot-n15-ep1-s44":("groot-n15-ep1",44,"20261221-131744"),"pi05-ep1-s42":("pi05-ep1",42,"20261221-113546"),"pi05-ep1-s43":("pi05-ep1",43,"20261221-124925"),"pi05-ep1-s44":("pi05-ep1",44,"20261221-135845")}
logs={r:IDX.get((ck,seed),l) for r,(ck,seed,l) in FALLBACK.items()}
A=[]
for r,l in logs.items():
    L=[json.loads(x) for x in open(f"outputs/rollout/{l}.jsonl")];H=L[0];E=[x for x in L if x["type"]=="episode"]
    f=pd.read_csv(D+f"trace_{r}/failures.csv"); assert len(f)==len(E)==50 and all((e["status"]!="failed")==o for e,o in zip(E,f.ok)),r
    if r=="groot-n15-ep1": print("factor keys",list(E[0]["factors"]), H["checkpoint"])
    f["text"]=[json.dumps({k:v for k,v in e["factors"].items() if k!="object_position"}) for e in E];f["raw"]=[json.dumps(e) for e in E]
    f["run"]=r;f["m"]=r[:4];A.append(f)
A=pd.concat(A,ignore_index=True);A.to_pickle("outputs/diagnostics/baseline_rounds.pkl")
print(A.raw.iloc[0][:900])
print(pd.crosstab([A.m,A.block],A.cause))
for b in ("green","blue","red"): print(b,A.groupby("m")[b].value_counts().unstack().to_string())
g=pd.concat([pd.read_csv(D+f"trace_{r}/grasps.csv") for r in logs],ignore_index=True);g["m"]=g.run.str[:4]
q=g[(g.m=="groo")&(g.block=="green")&(g.dist<.06)].copy()
q["n"]=q.groupby(["run","round"]).cumcount()
print("green attempts by index (n, held):",q.groupby("n").held.agg(["size","sum"]).T.to_string())
f=q[q.n==0]; print("first green: abs ey / signed ey / rise", f.groupby("held")[["ex","ey","ez","rise_s"]].describe().T.to_string())
for c in ("ex","ey","ez"): print(c,"MWU",mannwhitneyu(f[f.held][c],f[~f.held][c]).pvalue, "abs",mannwhitneyu(f[f.held][c].abs(),f[~f.held][c].abs()).pvalue)
print("held rate by |exy| bin:",f.groupby(pd.cut(f.exy,[0,.5,1,1.5,2,3,6])).held.agg(["size","mean"]).round(2).to_string())
print("by ey bin:",f.groupby(pd.cut(f.ey,[-6,-2,-1,-.5,0,.5,1,2,6])).held.agg(["size","mean"]).round(2).to_string())
p=g[g.m=="pi05"].copy();p["n"]=p.groupby(["run","round"]).cumcount()
print("pi first 5 closings:",p[p.n<5].groupby("n")[["s","dist","ex","ey","held"]].median(numeric_only=True).round(2).to_string());print(pd.crosstab(p[p.n<3].n,p[p.n<3].block))
print("\n#### text");A["color"]=A.raw.str.contains('"instruction": "[^"]*(?:green|blue|red)')
G=A[A.m=="groo"];print(G.groupby("color").raw.first().str.extract('instruction": "([^"]*)').to_string())
for nm,s in (("s42",G[G.run=="groot-n15-ep1"]),("s43+44",G[G.run!="groot-n15-ep1"]),("all",G)):
    for lab,v in (("success",s.ok),("green in",s.green=="in_box")):
        t=[[int(v[s.color==c].sum()),int((~v[s.color==c]).sum())] for c in (True,False)];print(nm,lab,"colour",t[0],"name",t[1],"p=%.3f"%fisher_exact(t)[1])
print("\n#### end of round: idle time and closest approach to first failed block")
rows=[]
for r in A.run.unique():
    if r=="groot-n15-ep1":continue
    s=A[A.run==r].reset_index(drop=True);k=0
    for f in sorted(glob.glob(D+f"trace_{r}/*.npz")):
        q=np.load(f);T,H=q["trace"],q["hand"]
        for e in range(T.shape[1]):
            a=s.loc[k];k+=1
            if a.ok:continue
            n=int((~np.isnan(H[:,e,0])).sum());h=H[:n,e];far=np.linalg.norm(h[:,:3]-h[-1,:3],axis=1)>.02
            idle=(n-1-np.max(np.nonzero(far)[0]))/60;b=["green","blue","red"].index(a.block)
            low=h[:,2]<T[:n,e,b,2]+.16;d=np.linalg.norm(h[:,:2]-T[:n,e,b,:2],axis=1);rows.append(dict(m=a.m,run=r,round=k-1,block=a.block,cause=a.cause,idle=idle,near=d[low].min()*100 if low.any() else 99,nin=sum(a[x]=="in_box" for x in ("green","blue","red"))))
R=pd.DataFrame(rows);g["ncl"]=g.dist<.06
c=g[g.ncl].groupby(["run","round","block"]).size();R["closed_near"]=[c.get((x.run,x["round"],x.block),0) for _,x in R.iterrows()]
R["kind"]=np.where(R.cause!="untouched",R.cause,np.where(R.closed_near>0,"closed_near_missed","never_reached"))
print(pd.crosstab([R.m,R.block],R.kind));print(R.groupby(["m","kind"])[["idle","near","nin"]].median().round(1))
print("idle>=10s at end:",R.groupby("m").idle.agg([lambda x:(x>=10).sum(),"size","median"]))
R.to_csv(D+"fail_kinds.csv",index=False)
