from pathlib import Path
import sys,cv2,numpy as np,json
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from restore_engine import RestorationEngine,RestoreSettings,expand_mask
from restore_runtime import diagnostics
out=root/'黑条实测'
def detect(rgb):
    black=cv2.inRange(rgb,(0,0,0),(5,5,5))
    core=cv2.morphologyEx(black,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(core,8)
    result=np.zeros_like(black,bool)
    for i in np.flatnonzero(stats[1:,4]>=150)+1:
        y,x=np.where(labels==i)
        rect=cv2.minAreaRect(np.column_stack((x,y)).astype('f'))
        w,h=sorted(rect[1])
        if w<4 or h<32 or not 2<=h/w<=40:continue
        if len(x)/((w+1)*(h+1))<.90:continue
        if len(x)>.15*black.size:continue
        result[y,x]=1
        hull=np.zeros_like(black)
        cv2.fillConvexPoly(hull,np.rint(cv2.boxPoints(rect)).astype(np.int32),1)
        result |= (hull>0) & (black>0)
    return expand_mask(result,2)
engine=RestorationEngine()
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
panel=Image.new('RGB',(1260,1040),'#121925')
draw=ImageDraw.Draw(panel)
for n in [0,1]:
    for j,s in enumerate(['人工遮挡','现版自动','几何检测 + LaMa']):
        draw.text((8+n*630+j*208,6),s,font=font,fill='white')
rows=[]
for i,(region,x,y) in enumerate([('face',250,239),('face',250,266),('fabric',256,256),('background',256,256),('photo',222,103),('photo',164,372)],1):
    path=root/'.verification/diffusion/astronaut.png' if region=='photo' else root/f'.verification/user-mosaic-20261028/{region}_reference.png'
    im=Image.open(out/f'{i}_input.png')
    m=detect(np.array(im))
    new=engine.automatic(im,RestoreSettings(mode='bar',inpaint_model='lama'),override_mask=m).image
    new.save(out/f'{i}_geometry.png')
    ref=np.array(Image.open(path).convert('RGB'))
    truth=(np.array(im)!=ref).any(2)
    rows.append([i,int(detect(ref).sum()),int((truth&~m).sum()),int((np.array(new)[truth].max(1)==0).sum()),round(float(abs(np.array(new)[truth].astype(float)-ref[truth]).mean()),2)])
    for j,obj in enumerate([im,Image.open(out/f'{i}_auto.png'),new]):
        top=max(0,y-110)
        panel.paste(obj.crop((x-110,top,x+110,top+220)).resize((204,204),Image.Resampling.LANCZOS),((i-1)//3*630+j*208+4,40+(i-1)%3*218))
panel.crop((0,0,1260,697)).save(out/'自动检测对比.png')
print(rows,diagnostics())
(out/'geometry.json').write_text(json.dumps(rows))
