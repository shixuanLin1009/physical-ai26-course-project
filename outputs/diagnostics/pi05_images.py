import numpy as np,pandas as pd,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Noto Sans CJK JP"
fig,ax=plt.subplots(1,2,figsize=(11,3.9));c=["#8a8a85","#2a78d6"]
for i,(l,v) in enumerate({"原本的畫面":[.0073,.0106],"換成別回合的畫面":[.0163,.0112]}.items()):  # image_swap.py, 24 episodes x seconds 1-4
    ax[0].bar(np.arange(2)+(i-.5)*.38,v,.36,color=c[i],label=l);[ax[0].text(j+(i-.5)*.38,x+.0003,f"{x:.4f}",ha="center",fontsize=9) for j,x in enumerate(v)]
ax[0].set_xticks([0,1],["GR00T ep1","pi0.5 ep1"]);ax[0].set_ylabel("關節預測誤差（rad）");ax[0].set_ylim(0,.021);ax[0].set_title("換掉畫面後，預測誤差變多少",loc="left");ax[0].legend(frameon=False)
g=pd.read_csv("outputs/diagnostics/grasps_h10.csv")
for i,(l,r) in enumerate({"每 50 步重新規劃":"pi05-ep1-s42","每 10 步重新規劃":"pi05-ep1-h10-s42"}.items()):
    x=np.sort(g[g.run==r].dist*100);ax[1].plot(x,np.arange(1,len(x)+1)/len(x)*100,color=c[i],label=f"{l}（{len(x)} 次）")
ax[1].set_xlabel("夾爪閉合時離最近積木（cm）");ax[1].set_ylabel("累積比例（%）");ax[1].set_title("pi0.5 閉合位置離積木多遠（seed 42）",loc="left");ax[1].legend(frameon=False,loc="lower right")
[a.spines[s].set_visible(False) for a in ax for s in ("top","right")];fig.tight_layout();fig.savefig("outputs/diagnostics/pi05_images.png",dpi=120)
