"""Real-model small-target regression and matched CPU/GPU enhancement benchmark."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import time
import numpy as np
from PIL import Image
import onnxruntime as ort
import config
from restore_engine import RestorationEngine,RestoreSettings
from restore_detection import detect_regions
from restore_runtime import diagnostics
from detector import detect_image

out=Path('.verification/small-target');out.mkdir(parents=True,exist_ok=True)
record={}
for kind in ('bar','mosaic'):
    pixels=np.full((2048,1536,3),235,np.uint8)
    target=np.zeros((2048,1536),bool)
    if kind=='bar':
        target[990:1002,720:816]=True;pixels[target]=0
    else:
        pattern=(np.indices((8,8)).sum(0)%2*128).astype(np.uint8)
        pixels[968:1032,736:800]=np.repeat(np.repeat(pattern,8,0),8,1)[:,:,None]
        target[968:1032,736:800]=True
    image=Image.fromarray(pixels);image.save(out/(kind+'.png'))
    fast=detect_regions(image,RestoreSettings(mode=kind,detail=False),detect_image)
    start=time.perf_counter()
    detail=detect_regions(image,RestoreSettings(mode=kind),detect_image)
    elapsed=time.perf_counter()-start
    coverage=float((detail.mask & target).sum()/target.sum())
    record[kind]={'fast_coverage':float((fast.mask & target).sum()/target.sum()),
                  'detail_coverage':coverage,'seconds':elapsed,'local_passes':detail.local_passes,'rules':detail.rule_count}
    assert coverage>.9, record[kind]
    overlay=pixels.copy();overlay[detail.mask]=(overlay[detail.mask]*.4+np.array([150,90,220])*.6).astype(np.uint8)
    Image.fromarray(overlay).save(out/(kind+'_detection.png'))
    print(kind,record[kind],flush=True)
engine=RestorationEngine()
axis=np.arange(256,dtype=np.uint8);x,y=np.meshgrid(axis,axis)
sample=Image.fromarray(np.stack([x,y,np.full_like(x,128)],axis=2))
# Initialize/warm the GPU before timing, then use exactly the same function on CPU.
engine.enhance(sample,scale=1)
start=time.perf_counter();gpu=engine.enhance(sample,scale=1);gpu_time=time.perf_counter()-start
record['runtime']=diagnostics()
assert record['runtime']['devices'].get('weights.onnx')=='GPU',record['runtime']
assert record['runtime']['devices'].get('4x-Fatal-Pixels.onnx')=='GPU',record['runtime']
options=ort.SessionOptions();options.intra_op_num_threads=4;options.log_severity_level=3
engine.sessions[config.esrgan_model]=ort.InferenceSession(config.esrgan_model,sess_options=options,providers=['CPUExecutionProvider'])
start=time.perf_counter();cpu=engine.enhance(sample,scale=1);cpu_time=time.perf_counter()-start
record['enhance_256']={'gpu_seconds':gpu_time,'cpu_seconds':cpu_time,'speedup':cpu_time/gpu_time,
                       'mean_absolute_difference':float(np.abs(np.asarray(cpu).astype(float)-np.asarray(gpu)).mean())}
print(record['enhance_256'],flush=True)
# Legacy inpainting must remain a real CPU session, and complete with finite pixels.
mask=np.zeros((256,256),bool);mask[100:112,80:176]=True
result=engine.neural_fill(sample,mask)
assert np.isfinite(np.asarray(result)).all()
assert engine.sessions[config.deepcreampy_bar_model].get_providers()==['CPUExecutionProvider']
record['runtime']=diagnostics()
(out/'verified_results.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('GPU activation, small targets, CPU legacy fill and matched benchmark passed',flush=True)
