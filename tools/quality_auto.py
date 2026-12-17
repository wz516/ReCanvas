import sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import numpy as np
from PIL import Image
from restore_engine import RestorationEngine,RestoreSettings
from restore_runtime import diagnostics
old=root/'.verification/user-mosaic-20261028'
meta=json.loads((old/'results.json').read_text(encoding='utf8'))
source=Path(meta['source'])
out=root/'质量对比'
engine=RestorationEngine()
src=Image.open(source).convert("RGB")
truth=np.zeros((src.height,src.width),bool)
for (key,(x,y)),b in zip(meta['region_centers'].items(),(4,8,16)):
 im=Image.open(old/f'{key}_block{b}_input.png')
 src.paste(im.crop((192,192,320,320)),(x-64,y-64))
 truth[y-64:y+64,x-64:x+64]=1
src.save(out/'4K-input.png',compress_level=2)
original=engine.automatic(Image.open(source).convert("RGB"),RestoreSettings(mode="mosaic"))
print("Original selected",int(original.mask.sum()),flush=True)
res=engine.automatic(src,RestoreSettings(mode='mosaic'))
print(res.summary,diagnostics(),flush=True)
print([round(res.mask[y-64:y+64,x-64:x+64].mean(),3) for x,y in meta['region_centers'].values()],int((res.mask & ~truth).sum()),flush=True)
res.image.save(out/'4K-auto.png',compress_level=2)
for q in ('faithful','hd'):
 result=engine.automatic(src,RestoreSettings(mode="mosaic",quality=q),override_mask=truth)
 assert np.array_equal(np.asarray(result.image)[~truth],np.asarray(src)[~truth])
 result.image.save(out/f'4K-{q}.png',compress_level=2)
