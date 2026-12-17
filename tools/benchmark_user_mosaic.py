"""Controlled pixelation benchmark; never modifies the reference input."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, json, hashlib, time
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image,ImageDraw
from restore_engine import RestorationEngine
from restore_lama import fill
from restore_runtime import diagnostics

parser=argparse.ArgumentParser()
parser.add_argument('input');parser.add_argument('output')
args=parser.parse_args()
source=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
checksum=hashlib.sha256(source.read_bytes()).hexdigest()
with Image.open(source) as opened: original=opened.convert('RGB')
assert original.size==(3840,2160),original.size
regions={'face':(1768,728),'fabric':(1860,1410),'background':(2620,700)}
engine=RestorationEngine();records=[]
columns=['Reference','Mosaic','Bicubic baseline','Current mosaic','Mosaic / no blend','LaMa (not demosaic)']
overview=original.copy();mark=ImageDraw.Draw(overview)
for region,(cx,cy) in regions.items():
    box=(cx-256,cy-256,cx+256,cy+256)
    ref=original.crop(box);ref.save(out/f'{region}_reference.png')
    truth=np.array(ref);mask=np.zeros((512,512),bool);mask[192:320,192:320]=True
    mark.rectangle((cx-64,cy-64,cx+63,cy+63),outline='yellow',width=4)
    mark.text((cx-64,cy-90),region,fill='yellow',stroke_width=1)
    panel=Image.new('RGB',(6*256,3*282+30),'white');draw=ImageDraw.Draw(panel)
    for i,title in enumerate(columns):draw.text((i*256+5,6),title,fill='black')
    for row,block in enumerate((4,8,16)):
        target=ref.crop((192,192,320,320))
        low=target.resize((128//block,128//block),Image.Resampling.BOX)
        damaged=ref.copy();damaged.paste(low.resize((128,128),Image.Resampling.NEAREST),(192,192))
        damaged.save(out/f'{region}_block{block}_input.png')
        baseline=damaged.copy();baseline.paste(low.resize((128,128),Image.Resampling.BICUBIC),(192,192))
        def raw():
            with patch('restore_engine.harmonize_patch',side_effect=lambda original,predicted,*args:predicted):
                return engine.neural_fill(damaged,mask,mosaic=True)
        operations=[('mosaic',lambda:damaged),('bicubic',lambda:baseline),
                    ('current',lambda:engine.neural_fill(damaged,mask,mosaic=True)),
                    ('no_blend',raw),('lama',lambda:fill(engine,damaged,mask))]
        results=[ref]
        for name,operation in operations:
            start=time.perf_counter();result=operation();seconds=time.perf_counter()-start
            pixels=np.array(result)
            np.testing.assert_array_equal(pixels[~mask],truth[~mask])
            delta=pixels[mask].astype(np.float64)-truth[mask]
            mse=float(np.mean(delta**2));mae=float(np.abs(delta).mean())
            records.append({'region':region,'block_pixels':block,'method':name,'mae':mae,
                            'psnr':float(10*np.log10(255**2/max(mse,1e-12))),'seconds':seconds})
            result.save(out/f'{region}_block{block}_{name}.png');results.append(result)
        # Native 256px crops retain the original pixel scale and show context.
        for col,result in enumerate(results):panel.paste(result.crop((128,128,384,384)),(col*256,30+row*282))
        draw.text((5,30+row*282+258),f'Block {block} px / affected area 128 x 128',fill='black')
        print(region,block,[(r['method'],round(r['psnr'],2)) for r in records[-5:]],flush=True)
    panel.save(out/f'{region}_comparison.png')
overview.thumbnail((1920,1080));overview.save(out/'test_regions.png')
assert hashlib.sha256(source.read_bytes()).hexdigest()==checksum
(out/'results.json').write_text(json.dumps({'source':str(source),'source_sha256':checksum,
    'size':original.size,'region_centers':regions,'mask':'128x128 centered in a 512x512 crop',
    'method':'BOX downsample then nearest upsample; known masks; no detection or sharpening; metrics only inside mask; first calls include loading',
    'runtime':diagnostics(),'results':records},ensure_ascii=False,indent=2),encoding='utf-8')
print('Original unchanged; all outputs preserve pixels outside the mask.',flush=True)
