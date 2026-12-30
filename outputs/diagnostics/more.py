"""GR00T ep1 baseline: stage funnel, what-if ceiling, start-condition effects, blue/red grasp offsets."""
import json,numpy as np,pandas as pd
D="outputs/diagnostics/";A=pd.read_pickle(D+"baseline_rounds.pkl");A=A[A.m=="groo"].reset_index(drop=True)
B=["green","blue","red"]
E=[json.loads(x) for x in A.raw];print(json.dumps(E[0])[:900])
print("success secs",A[A.ok].secs.describe().round(1).to_dict())
g=A.green=="in_box";b=A.blue=="in_box";r=A.red=="in_box"
print("in box: g",g.sum(),"b",b.sum(),"r",r.sum(),"| g&b",(g&b).sum(),"g&b&r",(g&b&r).sum(),"| b without g",(b&~g).sum(),"r without b",(r&~b).sum())
print(A.groupby([g.rename("g"),b.rename("b"),r.rename("r")]).size())
print("per run",A.assign(g=g,b=b,r=r).groupby("run")[["g","b","r","ok"]].sum())
print("blue state | green in",A[g].blue.value_counts().to_dict(),"| red state | g&b",A[g&b].red.value_counts().to_dict())
G=pd.read_csv(D+"grasps.csv");G=G[G.run.str.startswith("groot")&(G.dist<.06)].copy();G["n"]=G.groupby(["run","round","block"]).cumcount()
d=pd.read_csv(D+"demo_grasp.csv")
for k in B:
    f=G[(G.block==k)&(G.n==0)];print("\n",k,"first closings",len(f),"held",f.held.sum(),"| demo med",d[d.block==k][["dx","dy","dz"]].median().round(2).to_dict())
    print(f.groupby("held")[["ex","ey","ez"]].agg(["median","std"]).round(2).to_string())
    for c in ("ex","ey"): print(f.groupby(pd.cut(f[c],[-6,-2,-1,-.5,0,.5,1,2,6]),observed=True).held.agg(["size","sum"]).T.to_string())
    print("retries",G[(G.block==k)&(G.n>0)].held.agg(["size","sum"]).to_dict())
