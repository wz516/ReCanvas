"""GPU trial for controlled 256px crops with a central 128px hole."""
from pathlib import Path
import json, time, sys, os
import numpy as np, cv2
from PIL import Image, ImageFont, ImageDraw
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
assets=root/'.verification/diffusion'
low=os.environ.get('LENS_LOW')=='1'
out=root/('低强度扩散对比' if low else '扩散模型对比')
out.mkdir(exist_ok=True)
roi=np.s_[64:192,64:192]
mask=np.zeros((256,256),bool)
mask[roi]=1
names={'face':'面部','fabric':'衣服','background':'背景'}
def read(p):
    return np.array(Image.open(p).convert('RGB'))

def inputs():
    # Only consume damaged crops and earlier blind reconstructions.
    for region in names:
        for b in (16,32):
            key=f'{region}_{b}'
            with np.load(root/'忠实线条实验'/f'{key}.npz') as z:
                damaged=z['damaged']
            init=read(root/'忠实线条实验'/f'{key}.png')
            assert (init[~mask]==damaged[~mask]).all()
            yield key,damaged,init

def guide(init):
    gray=cv2.cvtColor(init,cv2.COLOR_RGB2GRAY).astype('f')
    # Bright strokes on dark background. No annotation or target edges.
    stroke=np.maximum(0,cv2.GaussianBlur(gray,(0,0),2.4)-gray)
    return Image.fromarray(np.clip(stroke*5,0,255).astype('uint8')).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)

def compose(im,init,damaged):
    from restore_mosaic import lattice
    b,x,y=lattice(damaged[roi],mask[roi])
    assert x==y==0 and 128%b==0
    n=128//b
    dist=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)[roi]
    alpha=np.clip((dist-1)/7,0,1)[:,:,None]
    raw=np.asarray(im.resize((256,256),Image.Resampling.LANCZOS))
    f=init[roi].astype('f')
    f+=(raw[roi]-f)*alpha
    for _ in range(10):
        diff=cv2.resize(damaged[roi].astype('f')-f,(n,n),interpolation=cv2.INTER_AREA)
        f=np.clip(f+alpha*.9*cv2.resize(diff,(128,128),interpolation=cv2.INTER_CUBIC),0,255)
    result=damaged.copy()
    result[roi]=f.round()
    return result

def run():
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from diffusers import (StableDiffusionPipeline,StableDiffusionInpaintPipeline,
        StableDiffusionControlNetInpaintPipeline,ControlNetModel,DDIMScheduler)
    assert torch.cuda.is_available()
    dt=torch.float16
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    base=StableDiffusionPipeline.from_single_file(str(assets/'anime.safetensors'),
        config=str(assets/'config'),torch_dtype=dt,local_files_only=True,
        safety_checker=None,feature_extractor=None,requires_safety_checker=False)
    net=ControlNetModel.from_pretrained(str(assets/'control'),torch_dtype=dt,local_files_only=True)
    comp=dict(vae=base.vae,text_encoder=base.text_encoder,tokenizer=base.tokenizer,unet=base.unet,
              safety_checker=None,feature_extractor=None,requires_safety_checker=False)
    pipes=[StableDiffusionInpaintPipeline(**comp,scheduler=DDIMScheduler.from_config(base.scheduler.config)),
           StableDiffusionControlNetInpaintPipeline(**comp,controlnet=net,scheduler=DDIMScheduler.from_config(base.scheduler.config))]
    for p in pipes:
        p.to('cuda')
        p.set_progress_bar_config(disable=True)
    prompts={'face':'anime illustration, close up portrait, brown bangs, soft expression, delicate facial features, fine eyelashes, subtle shading',
             'fabric':'anime illustration, folded dark purple cloth, fine seams, flowing fabric',
             'background':'anime illustration, sparkling purple water, reflected light, painterly texture'}
    settings=dict(strength=.28 if low else .55,num_inference_steps=32,guidance_scale=5.0,height=512,width=512)
    metrics=[]
    for key,damaged,init in inputs():
        control=guide(init)
        control.save(out/f'{key}_guide.png')
        for i,pipe in enumerate(pipes):
            tick=time.perf_counter()
            kwargs=dict(control_image=control,controlnet_conditioning_scale=.85) if i else {}
            img=pipe(prompt=prompts[key.split('_')[0]],negative_prompt='text, watermark, low quality, deformed, blurry',
                image=Image.fromarray(init).resize((512,512),Image.Resampling.LANCZOS),
                mask_image=Image.fromarray(mask.astype('uint8')*255).resize((512,512),Image.Resampling.NEAREST),
                generator=torch.Generator('cuda').manual_seed(173),**kwargs,**settings).images[0]
            result=compose(img,init,damaged)
            assert np.array_equal(result[~mask],damaged[~mask])
            Image.fromarray(result).save(out/f'{key}_{i}.png')
            metrics.append([key,i,round(time.perf_counter()-tick,2)])
            print(metrics[-1],flush=True)
    (out/'runtime.json').write_text(json.dumps(dict(times=metrics,peak_MB=torch.cuda.max_memory_allocated()//2**20,
         device=torch.cuda.get_device_name(),settings=settings,seed=173,prompts=prompts),indent=2))


def report():
    from heavy_lines import line_score,metric
    rows=[]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    for region,name in names.items():
        ref=read(root/'.verification/user-mosaic-20261028'/(region+'_reference.png'))[128:384,128:384]
        panel=Image.new('RGB',(1560,735),'#111827')
        draw=ImageDraw.Draw(panel)
        for i,title in enumerate(('原图','重度打码','上次自动重建','动漫扩散','动漫扩散 + ControlNet')):
            draw.text((10+i*312,12),title,font=font,fill='white')
        for j,b in enumerate((16,32)):
            key=f'{region}_{b}'
            damaged,init=next((d,a) for k,d,a in inputs() if k==key)
            for i,a in enumerate([ref,damaged,init,read(out/f'{key}_0.png'),read(out/f'{key}_1.png')]):
                panel.paste(Image.fromarray(a[35:221,35:221]).resize((304,304),Image.Resampling.LANCZOS),(4+i*312,48+j*342))
                if i<2:continue
                assert np.array_equal(a[~mask],damaged[~mask])
                delta=np.abs(a.astype('f')-ref)
                detail={}
                if region=='face':
                    for feature,area in [('nose',np.s_[154:162,87:95]),('mouth',np.s_[173:192,88:132]),('eye',np.s_[100:126,132:185])]:
                        detail[feature]=round(float(delta[area].mean()),2)
                row=dict(sample=key,method=['prior','diffusion','control'][i-2],F1=line_score(a,ref,mask)[2],
                         MAE=round(float(delta[mask].mean()),2),seam=metric(a,ref,mask)[0],**detail)
                rows.append(row)
                print(row)
            draw.text((8,353+j*342),f'{b} px',font=font,fill='#95ddff')
        panel.save(out/(name+'.png'))
    (out/'results.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    if sys.argv[1:] == ['report']:report()
    else:run()
