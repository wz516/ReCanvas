import sys,json,time,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from restore_engine import RestorationEngine,RestoreSettings
from restore_runtime import diagnostics
old=root/'.verification/user-mosaic-20261028'
meta=json.loads((old/'results.json').read_text(encoding='utf8'))
source=Path(meta['source'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['source_sha256']
out=root/'质量对比'
out.mkdir(exist_ok=True)
engine=RestorationEngine()
mask=np.zeros((512,512),bool)
mask[192:320,192:320]=1
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
rows=[]
for key,name in zip(('face','fabric','background'),('面部','衣服','背景')):
 ref=Image.open(old/f'{key}_reference.png').convert('RGB')
 panel=Image.new('RGB',(1400,950),'#131925')
 draw=ImageDraw.Draw(panel)
 for i,title in enumerate(('原图','打码','原版恢复','忠实还原','高清重建')):
  draw.text((56+i*276,12),title,font=font,fill='white')
 for j,b in enumerate((4,8,16)):
  base=f'{key}_block{b}_'
  damaged=Image.open(old/(base+'input.png')).convert('RGB')
  images=[ref,damaged,Image.open(old/(base+'current.png')).convert('RGB')]
  stats=dict(region=key,block=b)
  for q in ('faithful','hd'):
   start=time.perf_counter()
   result=engine.automatic(damaged,RestoreSettings(mode='mosaic',quality=q),override_mask=mask)
   stats[q+'_s']=round(time.perf_counter()-start,3)
   stats['summary']=result.summary
   assert np.array_equal(np.asarray(result.image)[~mask],np.asarray(damaged)[~mask])
   result.image.save(out/(base+q+'.png'))
   images.append(result.image)
  for i,im in enumerate(images):
   panel.paste(im.crop((166,166,346,346)).resize((270,270),Image.Resampling.LANCZOS),(12+i*276,48+j*300))
   if i>=2:
    delta=np.asarray(im,dtype=float)[mask]-np.asarray(ref,dtype=float)[mask]
    stats[('old','faithful','hd')[i-2]]=round(10*np.log10(255**2/np.mean(delta**2)),3)
  draw.text((14,318+j*300),f'{b} px',font=font,fill='#8bcbff')
  rows.append(stats)
  print(stats,flush=True)
 panel.save(out/(name+'.png'))
(out/'results.json').write_text(json.dumps(dict(rows=rows,runtime=diagnostics()),indent=2,ensure_ascii=False),encoding='utf8')
print(diagnostics())
