"""Where the demos hold each block: hand xyz minus block xyz at the moment the gripper closes (7 cm), from joint angles (Franka FK)."""
import glob,numpy as np,pandas as pd
DH=[(0,.333,0),(0,0,-np.pi/2),(0,.316,np.pi/2),(.0825,0,np.pi/2),(-.0825,.384,-np.pi/2),(0,0,np.pi/2),(.088,0,np.pi/2)]
def fk(q):
    T=np.eye(4)
    for (a,d,al),t in zip(DH,q):
        c,s,ca,sa=np.cos(t),np.sin(t),np.cos(al),np.sin(al);T=T@np.array([[c,-s,0,a],[s*ca,c*ca,-sa,-d*sa],[s*sa,c*sa,ca,d*ca],[0,0,0,1]])
    p=(T@np.array([0,0,.107,1]))[:3];return np.array([3.3-p[1],.35+p[0],.28+p[2]])  # base yawed 90 deg
N=["green","blue","red"];rows=[]
df=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("datasets/hf/toyblocks-v1/data/**/*.parquet",recursive=True))])
fps=30
for ep,d in df.groupby("episode_index"):
    s=np.stack(d["observation.state"]);w=s[:,7]+s[:,8];b=[np.array(d[f"object_position.{o}_block"].iloc[0]) for o in N]
    n=0
    for i in np.nonzero((w[:-1]>=.07)&(w[1:]<.07))[0]:
        h=fk(s[i,:7]);k=int(np.argmin([np.linalg.norm(h[:2]-x[:2]) for x in b]));rows.append(dict(ep=ep,n=n,block=N[k],t=d.timestamp.iloc[i],dx=(h-b[k])[0]*100,dy=(h-b[k])[1]*100,dz=(h-b[k])[2]*100,dist=np.linalg.norm((h-b[k])[:2])*100));n+=1
R=pd.DataFrame(rows);R.to_csv("outputs/diagnostics/demo_grasp.csv",index=False)
print(R.groupby("ep").size().value_counts().to_dict());print(pd.crosstab(R.n,R.block))
print(R.groupby("block")[["dx","dy","dz","dist"]].describe(percentiles=[.05,.5,.95]).T.round(2).to_string())
g=pd.read_csv("outputs/diagnostics/grasps.csv");g=g[g.run.str.startswith("groot")&(g.dist<.06)];g[["dx","dy","dz"]]*=100
f=g[g.block=="green"].groupby(["run","round"]).head(1);print("GR00T first green\n",f.groupby("held")[["dx","dy","dz"]].describe(percentiles=[.05,.5,.95]).T.round(2).to_string())
print("GR00T others\n",g[g.block!="green"].groupby(["block","held"])[["dx","dy","dz"]].median().round(2))
r=g[g.block=="green"].groupby(["run","round"]).held.apply(list);print(r.astype(str).value_counts())
