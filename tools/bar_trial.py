"""Blind auto bar detection vs known masks on local copies."""
from pathlib import Path
import sys,json,time
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from restore_engine import RestorationEngine,RestoreSettings,expand_mask
from restore_runtime import diagnostics
out=root/'黑条实测'
out.mkdir(exist_ok=True)
raw=root/'.verification/user-mosaic-20261028'
engine=RestorationEngine()
settings=RestoreSettings(mode='bar',inpaint_model='lama')
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
rows=[]
clean={}
tests=[('face','插画眼睛 · 横条',(250,239),170,14,0),('face','插画五官 · 宽条',(250,266),176,64,0),('fabric','衣褶 · 斜条',(256,256),160,18,28),('background','背景 · 竖条',(256,256),150,16,90),('photo','照片眼睛 · 横条',(222,103),105,16,0),('photo','照片衣物 · 斜条',(164,372),146,26,-25)]
for index,(key,label,(x,y),length,width,angle) in enumerate(tests):
    path=root/'.verification/diffusion/astronaut.png' if key=='photo' else raw/(key+'_reference.png')
    im=Image.open(path).convert('RGB')
    ref=np.array(im)
    shape=np.zeros(ref.shape[:2],np.uint8)
    cv2.fillConvexPoly(shape,np.rint(cv2.boxPoints(((x,y),(length-1,width-1),angle))).astype('int32'),1)
    truth=shape>0
    damaged=ref.copy()
    damaged[truth]=0
    image=Image.fromarray(damaged)
    t=time.perf_counter()
    result=engine.automatic(image,settings)
    elapsed=time.perf_counter()-t
    exact=engine.automatic(image,settings,override_mask=expand_mask(truth,2))
    auto=np.array(result.image)
    manual=np.array(exact.image)
    assert np.array_equal(auto[~result.mask],damaged[~result.mask])
    def error(a):return round(float(abs(a[truth].astype('f')-ref[truth]).mean()),2)
    rec=dict(name=label,coverage=round(float(result.mask[truth].mean()),5),miss=int((truth&~result.mask).sum()),remaining_black=int((auto[truth].max(1)==0).sum()),beyond_margin=int((result.mask&~exact.mask).sum()),review=int(result.review_mask.sum()),mae=[error(damaged),error(auto),error(manual)],seconds=round(elapsed,2))
    print(rec,flush=True)
    rows.append(rec)
    for suffix,a in [('input',damaged),('auto',auto),('known',manual)]:
        Image.fromarray(a).save(out/f'{index+1}_{suffix}.png')
    if index%3==0:
        panel=Image.new('RGB',(1280,1110),'#141b28')
        draw=ImageDraw.Draw(panel)
        for c,heading in enumerate(('原图','人工遮挡','软件自动修复','提供准确选区后')):
            draw.text((10+c*320,8),heading,font=font,fill='white')
    top=42+index%3*354
    draw.text((10,top),label+'    自动覆盖 '+format(rec['coverage'],'.1%'),font=font,fill='#a2dfff')
    l=max(0,x-111);u=max(0,y-111)
    for c,a in enumerate((ref,damaged,auto,manual)):
        panel.paste(Image.fromarray(a[u:u+222,l:l+222]).resize((312,312),Image.Resampling.LANCZOS),(4+c*320,top+30))
    if index%3==2:panel.save(out/('插画.png' if index<3 else '背景和照片.png'))
    if key not in clean:
        clean[key]=int(engine.automatic(im,settings).mask.sum())
        print('clean',key,clean[key],flush=True)
(out/'results.json').write_text(json.dumps(dict(rows=rows,clean=clean,runtime=diagnostics()),ensure_ascii=False,indent=2),encoding='utf8')
print(diagnostics())
