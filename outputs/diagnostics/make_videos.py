"""Failure videos from the 1-frame-per-second rollout traces: front | wrist, time, gripper opening. Writes outputs/videos/*.mp4."""
import glob,numpy as np,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
D="outputs/diagnostics/";F=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",20);FB=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",24)
CASES=[("01_groot_綠色夾空後停在盒子上方","groot-n15-ep1-s43",1,"GR00T ep1：綠色夾空 → 手移到盒子上方後停住不動"),
("02_groot_藍色被推下桌","groot-n15-ep1-s43",2,"GR00T ep1：綠色放好，夾藍色時把圓柱推下桌"),
("03_groot_放好綠色後又回到綠色那側","groot-n15-ep1-s43",0,"GR00T ep1：綠色放好後，又回到綠色原本位置閉合"),
("04_groot_紅色夾偏","groot-n15-ep1-s43",19,"GR00T ep1：綠、藍都放好，紅色夾偏約 3 cm"),
("05_groot_成功對照","groot-n15-ep1-s43",4,"GR00T ep1：成功的回合（對照）"),
("06_綠色已放好測試_仍去夾綠色","greendone-arm-s43",0,"綠色已放好測試：手仍去綠色原本的位置"),
("07_v1v2_衝過頭並反覆開合","groot-v1v2-1ep-s43",0,"v1+v2 step 208040：衝過綠色 10 cm，夾爪反覆開合"),
("08_pi05_在遠處閉合","pi05-ep1-s43",0,"pi0.5 ep1：夾爪在離積木很遠處閉合"),
("09_pi05_藍色滾下桌","pi05-ep1-s43",8,"pi0.5 ep1：碰到藍色圓柱，滾下桌")]
for name,run,rd,title in CASES:
    q=np.load(sorted(glob.glob(D+f"trace_{run}/*.npz"))[rd//5]);e=rd%5;H=q["hand"][:,e];fr,wr=q["frames"][:,e],q["wrist"][:,e]
    n=int((~np.isnan(H[:,0])).sum());secs=min(len(fr),(n-1)//60+1);out=[]
    for s in range(secs):
        im=np.concatenate([fr[s],wr[s]],1);img=Image.new("RGB",(im.shape[1],im.shape[0]+70),"white");img.paste(Image.fromarray(im),(0,70));d=ImageDraw.Draw(img)
        g=H[min(s*60,n-1),7]*100;d.text((10,4),title,fill="black",font=FB);d.text((10,38),f"{s} 秒　夾爪開口 {g:.1f} cm　（左：front　右：wrist）",fill="#444",font=F)
        out.append(np.array(img))
    imageio.mimwrite(f"outputs/videos/{name}.mp4",out,fps=3,codec="libx264",quality=8,macro_block_size=2);print(name,secs,"s")
