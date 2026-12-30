"""Time per round (success / failure), when each block entered the box, when failed rounds stopped moving."""
import glob,numpy as np,pandas as pd
D="outputs/diagnostics/";BOX=np.array([3.0,.8,.36348]);N=["green","blue","red"];R=[]
for run in ("groot-n15-ep1","groot-n15-ep1-s43","groot-n15-ep1-s44","pi05-ep1-s42","pi05-ep1-s43","pi05-ep1-s44"):
    F=pd.read_csv(D+f"trace_{run}/failures.csv");k=0
    for f in sorted(glob.glob(D+f"trace_{run}/*.npz")):
        q=np.load(f);T=q["trace"];H=q["hand"] if "hand" in q else None
        for e in range(T.shape[1]):
            n=int((~np.isnan(T[:,e,0,0])).sum());r=dict(run=run,m=run[:4],ok=bool(F.ok[k]),secs=n/60)
            for b,o in enumerate(N):
                off=T[:n,e,b]-BOX;inb=(off[:,1]>-.1425)&(off[:,1]<.1332)&(off[:,0]>-.0932)&(off[:,0]<.0959)&(off[:,2]>0)&(off[:,2]<.11)
                r[o]=(n-np.argmax(~inb[::-1]))/60 if inb[-1] else np.nan  # entered the box for good
            if H is not None and not r["ok"]:
                h=H[:n,e,:3];far=np.linalg.norm(h-h[-1],axis=1)>.02;r["idle_from"]=(np.nonzero(far)[0].max()+1)/60
            R.append(r);k+=1
R=pd.DataFrame(R);R.to_csv(D+"timing.csv",index=False)
for m,g in R.groupby("m"):
    print(m,"success",g.ok.sum(),"secs mean %.1f median %.1f range %.1f-%.1f"%(g[g.ok].secs.mean(),g[g.ok].secs.median(),g[g.ok].secs.min(),g[g.ok].secs.max()) if g.ok.any() else "","| fail",(~g.ok).sum(),"secs mean %.1f min %.1f"%(g[~g.ok].secs.mean(),g[~g.ok].secs.min()))
    for o in N: s=g[o].dropna();print("  ",o,"in box: n",len(s),"mean %.1f median %.1f"%(s.mean(),s.median()) if len(s) else "", "| in succ rounds mean %.1f"%g[g.ok][o].mean() if g.ok.any() else "")
    i=g.idle_from.dropna();print("   failed: stopped moving from mean %.1f median %.1f s (n %d), idle mean %.1f s"%(i.mean(),i.median(),len(i),(g.loc[i.index,"secs"]-i).mean()))
