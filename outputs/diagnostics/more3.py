import json,glob,numpy as np,pandas as pd
D="outputs/diagnostics/";c=pd.read_csv(D+"closings_xy.csv");c=c[c.run.isin(["groot-n15-ep1-s43","groot-n15-ep1-s44"])]
f=pd.concat([pd.read_csv(D+f"trace_{r}/failures.csv").assign(run=r) for r in c.run.unique()])
c=c.merge(f[["run","round","green","blue","red","ok"]],on=["run","round"])
c["g0x"]=np.nan
A=pd.read_pickle(D+"baseline_rounds.pkl");P={(r,i):json.loads(x)["factors"]["object_position"] for r,i,x in zip(A.run,A["round"],A.raw)}
for b in "green","blue","red":
    for i,a in enumerate("xy"): c[f"{b[0]}{a}0"]=[P[r,n][b+"_block"][i] for r,n in zip(c.run,c["round"])]
late=c[(c.s>15)&(c.green=="in_box")]
bl=late.groupby(["run","round"]).first().reset_index()
bl["d_green0"]=np.hypot(bl.hx-bl.gx0,bl.hy-bl.gy0)*100;bl["d_blue0"]=np.hypot(bl.hx-bl.bx0,bl.hy-bl.by0)*100;bl["d_red0"]=np.hypot(bl.hx-bl.rx0,bl.hy-bl.ry0)*100
print(bl[["run","round","s","hx","hy","gx0","gy0","bx0","by0","rx0","ry0","d_green0","d_blue0","d_red0","blue"]].sort_values("blue").round(3).to_string())
x=bl[bl.d_blue0<5]
for h,o in (("hx","bx0"),("hy","by0")): k=np.polyfit(x[o],x[h],1);print(h,"slope",k[0].round(2),"r2",round(np.corrcoef(x[o],x[h])[0,1]**2,2),len(x))
rd=c[(c.s>26)&(c.blue=="in_box")].groupby(["run","round"]).first().reset_index();rd["dr"]=np.hypot(rd.hx-rd.rx0,rd.hy-rd.ry0)*100
print(rd[["run","round","s","hx","hy","rx0","ry0","bx0","by0","gx0","gy0","dr","red"]].sort_values("red").round(3).to_string())
