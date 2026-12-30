"""Why v1+v2 step 208040 is worse than ep1: per-joint error (numbers from joint_err.py), hand path, gripper chatter. Figure v1v2_why.png."""
import glob,numpy as np,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Noto Sans CJK JP";plt.rcParams["axes.unicode_minus"]=False
D="outputs/diagnostics/"
e1=np.array([.0059,.0141,.0083,.0098,.0072,.0134,.0175]);e2=np.array([.0107,.0343,.0188,.0202,.0125,.0210,.0276])
r1=np.array([1.28,1.49,1.36,1.47,.74,1.45,4.46]);r2=np.array([2.03,2.14,2.94,2.69,1.29,1.46,4.53])
same=e2/r2*r1  # v1+v2 error if its normalized error were mapped back with v1's ranges
print("mean rad ep1 %.4f v1v2 %.4f v1v2-at-v1-range %.4f -> share of gap from range %.0f%%"%(e1.mean(),e2.mean(),same.mean(),100*(e2.mean()-same.mean())/(e2.mean()-e1.mean())))
fig,ax=plt.subplots(1,3,figsize=(15,4.2),width_ratios=[1.2,1,1])
x=np.arange(7);ax[0].bar(x-.27,e1,.27,color="#2a78d6",label="GR00T ep1");ax[0].bar(x,same,.27,color="#9ec5f4",label="v1+v2，換回 v1 的範圍");ax[0].bar(x+.27,e2,.27,color="#8a8a85",label="v1+v2 step 208040")
ax[0].set_xticks(x,[f"joint{i+1}\n×{r2[i]/r1[i]:.1f}" for i in x],fontsize=8);ax[0].set_ylabel("離線誤差（rad）");ax[0].legend(fontsize=8);ax[0].set_title("各關節誤差（×為正規化範圍被撐大的倍數）",loc="left",fontsize=10)
for runs,c,l in ((["groot-n15-ep1-s43","groot-n15-ep1-s44"],"#2a78d6","GR00T ep1"),(["groot-v1v2-1ep-s43","groot-v1v2-1ep-s44"],"#8a8a85","v1+v2 step 208040")):
    X=[];Z=[]
    for r in runs:
        for f in sorted(glob.glob(D+f"trace_{r}/*.npz")):
            q=np.load(f);H,T=q["hand"],q["trace"];X.append(((H[:900,:,0]-T[60,:,0,0])*100).T);Z.append((H[:900,:,2]*100).T)
    X=np.concatenate(X);Z=np.concatenate(Z);t=np.arange(900)/60
    ax[1].plot(t,np.nanmedian(X,0),c=c,label=l);ax[2].plot(t,np.nanmedian(Z,0),c=c,label=l)
ax[1].axhline(0,ls=":",c="#52514e");ax[1].set_xlabel("秒");ax[1].set_ylabel("夾爪 x − 綠色 x（cm）");ax[1].set_title("前 15 秒夾爪的 x 位置（中位數）",loc="left",fontsize=10);ax[1].legend(fontsize=8)
q=np.load(sorted(glob.glob(D+"trace_groot-v1v2-1ep-s43/*.npz"))[0]);p=np.load(sorted(glob.glob(D+"trace_groot-n15-ep1-s43/*.npz"))[0])
ax[2].cla();ax[2].plot(np.arange(900)/60,p["hand"][:900,0,7]*100,c="#2a78d6",label="GR00T ep1");ax[2].plot(np.arange(900)/60,q["hand"][:900,0,7]*100,c="#8a8a85",label="v1+v2 step 208040")
ax[2].set_xlabel("秒");ax[2].set_ylabel("手指開口（cm）");ax[2].set_title("夾爪開口（seed 43 第 1 回合）",loc="left",fontsize=10);ax[2].legend(fontsize=8)
for a in ax:[a.spines[s].set_visible(False) for s in ("top","right")]
fig.tight_layout();fig.savefig(D+"v1v2_why.png",dpi=120)
