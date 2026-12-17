"""Aligned illustration benchmark. No clean target is read by the sampler or selector."""
from diffusion_compare import *
out=root/'几何约束实验'
out.mkdir(exist_ok=True)
def geometry(init):
    # Assumes a near frontal, centred anime portrait with the left eyelid partly visible.
    a=cv2.cvtColor(init,cv2.COLOR_RGB2GRAY).astype('f')
    ink=(cv2.GaussianBlur(a,(0,0),3)-a).clip(0)
    left=mask.shape[0]//4-10
    y=92+np.argmax(ink[92:131,left-14:left+10].mean(1))
    y=int(y)
    band=ink[y-3:y+14,136:182]
    v=int(y-3+np.argmax(band.mean(1)))
    if band.mean(1).max()<4:raise ValueError('no second eye anchor')
    right=int(136+np.average(np.arange(46),weights=band.sum(0)+.1))
    span=right-left
    mid=(left+right)//2
    ey=(y+v)//2
    mouth=(mid+round(.04*span),ey+round(.72*span))
    nose=(mid-round(.11*span),ey+round(.46*span))
    return [(left,y),(right,v),nose,mouth]

def guided(init):
    left,right,nose,mouth=geometry(init)
    a=np.array(guide(init).convert('L'))
    # Geometric hints approximate closed eyelids and a small closed mouth.
    for (x,y),w,depth,power in [(left,19,3,236),(right,22,3,236),(mouth,14,3,165)]:
        y+=3 if (x,y)!=mouth else 0
        cv2.ellipse(a,(x*2,y*2),(2*w+6,16),0,0,360,0,-1)
        u=np.arange(-w*2,w*2+1)
        pts=np.stack([x*2+u,2*y+2*depth*(1-(u/(2*w))**2)],1).round().astype('int32')
        cv2.polylines(a,[pts],False,power,3 if power>200 else 1,cv2.LINE_AA)
    x,y=nose
    cv2.line(a,(2*x-3,2*y-5),(2*x+3,2*y+6),150,2,cv2.LINE_AA)
    return Image.fromarray(a).convert('RGB')

def run_trial():
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from diffusers import StableDiffusionPipeline,StableDiffusionControlNetInpaintPipeline,ControlNetModel,DDIMScheduler
    assert torch.cuda.is_available()
    base=StableDiffusionPipeline.from_single_file(str(assets/'anime.safetensors'),config=str(assets/'config'),
          torch_dtype=torch.float16,local_files_only=True,safety_checker=None,feature_extractor=None,requires_safety_checker=False)
    net=ControlNetModel.from_pretrained(str(assets/'control'),torch_dtype=torch.float16,local_files_only=True)
    p=StableDiffusionControlNetInpaintPipeline(vae=base.vae,text_encoder=base.text_encoder,tokenizer=base.tokenizer,
        unet=base.unet,safety_checker=None,feature_extractor=None,requires_safety_checker=False,controlnet=net,
        scheduler=DDIMScheduler.from_config(base.scheduler.config)).to('cuda')
    p.set_progress_bar_config(disable=True)
    prompts={'face':'anime illustration, brown bangs, closed eyes, both eyes shut, thin closed eyelids, small nose, subtle closed mouth smile, fine lineart, soft colors',
      'fabric':'anime illustration, folded dark purple cloth, fine seams, flowing fabric',
      'background':'anime illustration, sparkling purple water, reflected light, painterly texture'}
    for key,damaged,init in inputs():
        face=key.startswith('face')
        line=guided(init) if face else guide(init)
        line.save(out/f'{key}_guide.png')
        for i,seed in enumerate([173,421,856,1097,2429,6001] if face else [173,421,856]):
            path=out/f'{key}_raw{i}.png'
            if path.exists():continue
            strength=[.36,.42,.48,.36,.42,.48][i] if face else .27
            im=p(prompt=prompts[key.split('_')[0]],negative_prompt='text, watermark, low quality, blurry, '+('open eyes, pupils, iris, open mouth, teeth, lipstick, realistic nose' if face else 'face, person'),
              image=Image.fromarray(init).resize((512,512),Image.Resampling.LANCZOS),control_image=line,
              controlnet_conditioning_scale=1.12 if face else .85,
              mask_image=Image.fromarray(mask.astype('uint8')*255).resize((512,512),Image.Resampling.NEAREST),
              generator=torch.Generator('cuda').manual_seed(seed),strength=strength,num_inference_steps=30,guidance_scale=5.5,height=512,width=512).images[0]
            im.save(path)
            print(key,i,flush=True)
    print(torch.cuda.get_device_name(),torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':run_trial()
