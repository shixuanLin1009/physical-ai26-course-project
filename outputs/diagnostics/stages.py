"""Per-block lift / in-box counts from trace dirs. Usage: stages.py <trace dir>... ; frames figure for each dir -> <dir>/frames.png"""
import numpy as np,glob,sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
N=["green","blue","red"]; BOX=np.array([3.0,.8,.36348])
for D in sys.argv[1:]:
    rows=[]
    for f in sorted(glob.glob(f"{D}/*.npz")):
        q=np.load(f); T=q["trace"]
        for e in range(T.shape[1]):
            t=T[:,e]; t=t[~np.isnan(t[:,0,0])]; rest=t[60]
            lift=(t[60:,:,2]>rest[:,2]+.05).any(0)
            off=t[-1]-BOX  # box yawed 90 deg: box x = world y, box y = -world x
            inb=(off[:,1]>-.1425)&(off[:,1]<.1332)&(-off[:,0]>-.0959)&(-off[:,0]<.0932)&(off[:,2]>0)&(off[:,2]<.11)
            fell=(t[-1,:,2]<0.3)  # knocked off the table
            rows.append((lift,inb,fell,bool(q["ok"][e]),len(t)/60))
    L=np.array([r[0] for r in rows]); I=np.array([r[1] for r in rows]); F=np.array([r[2] for r in rows]); ok=np.array([r[3] for r in rows])
    print(f"{D.split('trace_')[-1]}: n={len(rows)} success={ok.sum()}")
    print("  lifted     ", dict(zip(N,L.sum(0))), " none lifted:", (~L.any(1)).sum())
    print("  in box end ", dict(zip(N,I.sum(0))), " #blocks in box per episode:", np.bincount(I.sum(1),minlength=4))
    print("  off table  ", dict(zip(N,F.sum(0))))
    fr=np.load(sorted(glob.glob(f"{D}/*.npz"))[0])["frames"]
    fig,ax=plt.subplots(5,8,figsize=(20,10))
    for e in range(5):
        for j,k in enumerate(np.linspace(0,len(fr)-1,8).astype(int)): ax[e,j].imshow(fr[k,e]);ax[e,j].set_title(f"ep{e} t={k*2}s",fontsize=8);ax[e,j].axis("off")
    plt.tight_layout();plt.savefig(f"{D}/frames.png",dpi=70);plt.close()
