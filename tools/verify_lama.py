"""Reproducible, limited synthetic comparison, not a real-art quality claim."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,time
import numpy as np
from PIL import Image,ImageDraw
from restore_engine import RestorationEngine
from restore_lama import fill
from restore_runtime import diagnostics

out=Path('.verification/lama');out.mkdir(parents=True,exist_ok=True)
engine=RestorationEngine(); records=[]
for case in ('flat','line_art','screentone'):
    target=Image.new('RGB',(512,512),(226,207,181)); draw=ImageDraw.Draw(target)
    if case=='line_art':
        for y in range(100,450,70):draw.line((0,y,511,y-80),fill=(40,45,50),width=4)
        draw.ellipse((120,100,390,420),outline=(60,60,60),width=5)
    if case=='screentone':
        for y in range(0,512,12):
            for x in range(0,512,12):draw.ellipse((x,y,x+3,y+3),fill=(70,70,70))
    mask=np.zeros((512,512),bool);mask[236:270,120:392]=True
    damaged=np.array(target);damaged[mask]=0;damaged=Image.fromarray(damaged)
    target.save(out/f'{case}_reference.png');damaged.save(out/f'{case}_input.png')
    row={'case':case}
    images=[target,damaged]
    for name,operation in [('legacy',lambda:engine.neural_fill(damaged,mask)),('lama',lambda:fill(engine,damaged,mask))]:
        start=time.perf_counter();result=operation();elapsed=time.perf_counter()-start
        pixels=np.array(result)
        np.testing.assert_array_equal(pixels[~mask],np.array(damaged)[~mask])
        row[name]={'seconds':elapsed,'masked_mae':float(np.abs(pixels[mask].astype(float)-np.array(target)[mask]).mean())}
        result.save(out/f'{case}_{name}.png');images.append(result)
    panel=Image.new('RGB',(512*4,512))
    for i,image in enumerate(images):panel.paste(image,(i*512,0))
    panel.save(out/f'{case}_comparison.png')
    records.append(row);print(row,flush=True)
assert diagnostics()['devices'].get('lama-manga.onnx')=='GPU',diagnostics()
(out/'comparison.json').write_text(json.dumps({'columns':['reference','damaged','legacy','lama'],'cases':records,'runtime':diagnostics()},indent=2),encoding='utf-8')
