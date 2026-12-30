"""Where the hand is and what blocks did in rounds that stopped at blue/red; start-condition effects."""
import json,glob,numpy as np,pandas as pd
D="outputs/diagnostics/";A=pd.read_pickle(D+"baseline_rounds.pkl");A=A[A.m=="groo"].reset_index(drop=True);B=["green","blue","red"]
G=pd.read_csv(D+"grasps.csv")
rows=[]
for run in ("groot-n15-ep1-s43","groot-n15-ep1-s44"):
    s=A[A.run==run].reset_index(drop=True);k=0
    for f in sorted(glob.glob(D+f"trace_{run}/*.npz")):
        q=np.load(f);T,H=q["trace"],q["hand"]
        for e in range(T.shape[1]):
            a=s.loc[k];k+=1
            if a.green!="in_box" or a.ok: continue
            n=int((~np.isnan(H[:,e,0])).sum());h=H[:n,e];t=T[:n,e];nx="blue" if a.blue!="in_box" else "red";b=B.index(nx)
            far=np.linalg.norm(h[:,:3]-h[-1,:3],axis=1)>.02;idle=(n-1-np.nonzero(far)[0].max())/60
            c=G[(G.run==run)&(G["round"]==k-1)&(G.s>8)];c=[(round(x.s,1),x.block,round(x.ex,1),round(x.ey,1),bool(x.held)) for x in c.itertuples()]
            rows.append(dict(run=run[-3:],rd=k-1,stuck=nx,state=a[nx],idle=round(idle),end=h[-1,:3].round(2).tolist(),grip=round(float(h[-1,-1]),3),blockstart=t[60,b,:2].round(3).tolist(),blockend=t[-1,b,:3].round(2).tolist(),moved_cm=round(100*np.linalg.norm(t[-1,b,:2]-t[60,b,:2]),1),closings=c))
R=pd.DataFrame(rows)
for x in R.sort_values(["stuck","state"]).to_dict("records"): print(x)
# start conditions: logistic-free check, permutation on point-biserial correlation
print("\nstart conditions")
F=pd.DataFrame([{**{o+c:json.loads(x)["factors"]["object_position"][o+"_block"][i] for o in B for i,c in enumerate("xy")},**dict(zip(("temp","inten"),json.loads(x)["factors"]["lighting"]["rect_light"]))} for x in A.raw])
rng=np.random.default_rng(0);out=[]
for lab,m,y in (("green in",slice(None),A.green=="in_box"),("blue|green",A.green=="in_box",A.blue=="in_box"),("red|blue",A.blue=="in_box",A.red=="in_box"),("success",slice(None),A.ok)):
    X=F[m];Y=y[m].astype(float).values
    for c in F:
        x=X[c].values;r=np.corrcoef(x,Y)[0,1];p=(1+sum(abs(np.corrcoef(x,rng.permutation(Y))[0,1])>=abs(r) for _ in range(4000)))/4001;out.append((lab,c,round(r,2),round(p,4)))
O=pd.DataFrame(out,columns=["stage","factor","r","p"]).sort_values("p");print(len(O),"tests, Bonferroni",.05/len(O));print(O.head(10).to_string())
for o,m,y in (("green",slice(None),A.green=="in_box"),):
    for c in (O.iloc[0].factor,O.iloc[1].factor,"temp","inten"): print(pd.DataFrame(dict(q=pd.qcut(F[c],3),g=A.green=="in_box",ok=A.ok)).groupby("q",observed=True)[["g","ok"]].agg(["size","sum"]).to_string())
F.to_csv(D+"start_factors.csv",index=False)
