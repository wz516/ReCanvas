"""Blind reconstruction on existing 16 px benchmark damage and baseline PNGs."""
from diffusion_compare import root,assets,read,compose,mask,roi,os,np,cv2,Image,json,time
src=root/'跨图纹理实验'
out=root/'结构引导重建'
out.mkdir(exist_ok=True)
crop=np.s_[64:320,64:320]
trials=[(173,.36),(317,.46),(591,.52)]

def inputs(i):
    damaged=read(src/f'{i}_16_input.png')
    base=read(src/f'{i}_16_final.png')
    assert np.array_equal(base[crop][~mask],damaged[crop][~mask])
    return damaged,base

def structure(z):
    g=cv2.cvtColor(z,cv2.COLOR_RGB2GRAY).astype('f')
    soft=cv2.GaussianBlur(g,(0,0),1.15)
    edges=cv2.Canny(soft.astype('uint8'),24,62,L2gradient=True)
    stroke=np.maximum(0,cv2.GaussianBlur(g,(0,0),2.8)-g)
    guide=np.maximum(edges*.85,np.clip(stroke*6,0,255))
    return Image.fromarray(guide.astype('uint8')).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)

def run():
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from diffusers import StableDiffusionPipeline,StableDiffusionControlNetInpaintPipeline,ControlNetModel,DDIMScheduler
    dt=torch.float16
    print(torch.cuda.get_device_name())
    base=StableDiffusionPipeline.from_single_file(str(assets/'anime.safetensors'),
        config=str(assets/'config'),torch_dtype=dt,local_files_only=True,
        safety_checker=None,feature_extractor=None,requires_safety_checker=False)
    net=ControlNetModel.from_pretrained(str(assets/'control'),torch_dtype=dt,local_files_only=True)
    p=StableDiffusionControlNetInpaintPipeline(vae=base.vae,text_encoder=base.text_encoder,tokenizer=base.tokenizer,unet=base.unet,
        safety_checker=None,feature_extractor=None,requires_safety_checker=False,controlnet=net,
        scheduler=DDIMScheduler.from_config(base.scheduler.config)).to('cuda')
    p.set_progress_bar_config(disable=True)
    hole=Image.fromarray(mask.astype('uint8')*255).resize((512,512),Image.Resampling.NEAREST)
    times=[]
    for i in range(13):
        d,b=inputs(i)
        guide=structure(b[crop])
        guide.save(out/f'{i}_control.png')
        for j,(seed,strength) in enumerate(trials):
            start=time.perf_counter()
            im=p(prompt='consistent fine texture, clean continuous contours, natural detail, matching surroundings',
                negative_prompt='new objects, text, watermark, artifacts, blur, distorted shapes',
                control_image=guide,controlnet_conditioning_scale=.85,
                image=Image.fromarray(b[crop]).resize((512,512),Image.Resampling.LANCZOS),mask_image=hole,
                generator=torch.Generator('cuda').manual_seed(seed),strength=strength,num_inference_steps=28,
                guidance_scale=4.,height=512,width=512).images[0]
            result=d.copy()
            result[crop]=compose(im,b[crop],d[crop])
            Image.fromarray(result).save(out/f'{i}_{j}.png')
            times.append(round(time.perf_counter()-start,2))
        print(i,times[-3:])
    (out/'runtime.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),seconds=times,trials=trials,peakMB=torch.cuda.max_memory_allocated()//2**20)))
if __name__=='__main__':run()
