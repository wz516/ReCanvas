"""Same noise seed, mask and strength for all branches. No references loaded."""
from observed_lines import dest,inputs,crop,roi,mask,guide_for,anime_ids,Image,np,structure
from structure_generate import assets,compose,os,time,json,read,out
import sys,hashlib
os.environ['HF_HUB_OFFLINE']='1'
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline,StableDiffusionControlNetInpaintPipeline,ControlNetModel,DDIMScheduler
from safetensors.torch import load_file

class MeasuredDDIM(DDIMScheduler):
    # Inject a projected clean-latent correction into the DDIM update.
    # The estimated noise is held fixed. Encode differences cancel VAE drift.
    def bind(self,vae,damaged):
        self.vae_ref=vae
        self.trace=[]
        self.target=F.avg_pool2d(torch.tensor(damaged[roi],device='cuda').permute(2,0,1)[None].float()/127.5-1,16)
        r=torch.arange(32,device='cuda')
        w=torch.minimum(r,31-r).clamp(max=2)/2
        self.fade=(w[:,None]*w[None,:])[None,None]
    def step(self,model_output,timestep,sample,eta=0.,generator=None,return_dict=True,**kw):
        result=super().step(model_output,timestep,sample,eta=eta,generator=generator,return_dict=True,**kw)
        scale=self.vae_ref.config.scaling_factor
        # 40 x 40 latent window includes a 32 px context border.
        center=np.s_[:,:,12:52,12:52]
        inner=np.s_[:,:,32:288,32:288]
        vae=self.vae_ref
        clean=vae.decode(result.pred_original_sample[center]/scale,return_dict=False)[0].float().clamp(-1,1)
        err=self.target-F.avg_pool2d(clean[inner],32)
        corrected=clean.clone()
        corrected[inner]=(clean[inner]+F.interpolate(err,size=(256,256),mode='bicubic',align_corners=False)*.84).clamp(-1,1)
        before=err.abs().mean()*127.5
        after=(self.target-F.avg_pool2d(corrected[inner],32)).abs().mean()*127.5
        encoded=vae.encode(torch.cat((clean,corrected)).half()).latent_dist.mode()*scale
        delta=(encoded[1:2]-encoded[:1])[:,:,4:36,4:36].float().clamp(-.55,.55)
        prev=int(timestep)-self.config.num_train_timesteps//self.num_inference_steps
        alpha=self.alphas_cumprod[prev] if prev>=0 else self.final_alpha_cumprod
        result.prev_sample[:,:,16:48,16:48]+=delta*self.fade*float(alpha)**.5*.68
        self.trace.append([int(timestep),float(before),float(after),float(delta.abs().mean())])
        return result if return_dict else (result.prev_sample,)

def pipeline(photo):
    dt=torch.float16
    if photo:
        weights=assets/'photo_unet.safetensors'
        with weights.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()=='c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21'
    base=StableDiffusionPipeline.from_single_file(str(assets/'anime.safetensors'),
        config=str(assets/'config'),torch_dtype=dt,local_files_only=True,
        safety_checker=None,feature_extractor=None,requires_safety_checker=False)
    if photo:base.unet.load_state_dict(load_file(str(weights)),strict=True)
    net=ControlNetModel.from_pretrained(str(assets/'control'),torch_dtype=dt,local_files_only=True)
    p=StableDiffusionControlNetInpaintPipeline(vae=base.vae,text_encoder=base.text_encoder,tokenizer=base.tokenizer,unet=base.unet,
        safety_checker=None,feature_extractor=None,requires_safety_checker=False,controlnet=net,
        scheduler=DDIMScheduler.from_config(base.scheduler.config)).to('cuda')
    p.set_progress_bar_config(disable=True)
    return p

def run(photo):
    print(torch.cuda.get_device_name(),photo)
    p=pipeline(photo)
    hole=Image.fromarray(mask.astype('uint8')*255).resize((512,512),Image.Resampling.NEAREST)
    for i in range(13):
        if (i in anime_ids)==photo:continue
        d,b=inputs(i)
        guides=[structure(b[crop]),guide_for(d,b,i)]
        for mode in ('plain','observed','both'):
            name=dest/f'{i}_{mode}'
            if name.with_suffix('.json').exists():
                saved=json.loads(name.with_suffix('.json').read_text())
                if mode!='both' or saved.get('line_version')==2:continue
            start=time.perf_counter()
            p.scheduler=(DDIMScheduler if mode=='plain' else MeasuredDDIM).from_config(p.scheduler.config)
            if mode!='plain':p.scheduler.bind(p.vae,d[crop])
            im=p(prompt='consistent fine texture, clean continuous contours, natural detail, matching surroundings',
                negative_prompt='new objects, text, watermark, artifacts, blur, distorted shapes',
                control_image=guides[int(mode=='both')],controlnet_conditioning_scale=.85,
                image=Image.fromarray(b[crop]).resize((512,512),Image.Resampling.LANCZOS),mask_image=hole,
                generator=torch.Generator('cuda').manual_seed(173),strength=.36,num_inference_steps=28,
                guidance_scale=4.,height=512,width=512).images[0]
            result=d.copy()
            result[crop]=compose(im,b[crop],d[crop])
            Image.fromarray(result).save(name.with_suffix('.png'))
            elapsed=round(time.perf_counter()-start,2)
            record=dict(line_version=2,seconds=elapsed,device=torch.cuda.get_device_name(),peakMB=torch.cuda.max_memory_allocated()//2**20,
                        photo=photo,trace=getattr(p.scheduler,'trace',[]))
            name.with_suffix('.json').write_text(json.dumps(record))
            print(i,mode,elapsed,record['peakMB'])
if __name__=='__main__':run('--photo' in sys.argv)
