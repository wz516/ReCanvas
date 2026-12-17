"""Independent image tests of DeepMosaics ResNet, BVDNet and Lada single-frame BasicVSR++."""
from pathlib import Path
import time, hashlib, json, torch, cv2
import torch.nn.functional as F
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parents[1]
dest=root/'专用去码对比'
dest.mkdir(exist_ok=True)
hashes={'dm9':'159395ef633d868660490127ed91d12c1f3547735ed2763a1dd1197158ee0edb',
        'dmvideo':'5643ca297c13920b8ffd39a0d85296e494683a69e5e8204d662653d24c582766',
        'lada12':'d404152576ce64fb5b2f315c03062709dac4f5f8548934866cd01c823c8104ee'}
def weights(k):
    p=root/'.verification'/(k+'.pth')
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==hashes[k]
    w=torch.load(p,map_location='cpu',weights_only=True)
    return {n:t.cuda() for n,t in w.items()}

def dm9(w,x):
    def layer(y,name,bn,stride=1,up=False):
        k='model.'+name
        n='model.'+bn
        if up:y=F.conv_transpose2d(y,w[k+'.weight'],stride=2,padding=1,output_padding=1)
        else:
            r=w[k+'.weight'].shape[-1]//2
            if stride==1:y=F.pad(y,[r]*4,'reflect')
            y=F.conv2d(y,w[k+'.weight'],stride=stride,padding=0 if stride==1 else 1)
        return F.batch_norm(y,w[n+'.running_mean'],w[n+'.running_var'],w[n+'.weight'],w[n+'.bias'])
    y=F.relu(layer(x*2-1,'1','2'))
    for j in [4,7]:y=F.relu(layer(y,str(j),str(j+1),2))
    for j in range(10,19):
        k=f'{j}.conv_block.'
        y=y+layer(F.relu(layer(y,k+'1',k+'2')),k+'6',k+'7')
    for j in [19,22]:y=F.relu(layer(y,str(j),str(j+1),up=True))
    return (F.conv2d(F.pad(y,[3]*4,'reflect'),w['model.26.weight'],w['model.26.bias']).tanh()+1)/2

def video(w,x):
    def conv(y,k,stride=1,act=True):
        c=w[k+'.weight_orig']
        scale=w[k+'.weight_u'] @ (c.flatten(1) @ w[k+'.weight_v'])
        if c.ndim==5:y=F.conv3d(y,c/scale,w[k+'.bias'],stride,1)
        else:y=F.conv2d(F.pad(y,[c.shape[-1]//2]*4,'reflect'),c/scale,w[k+'.bias'],stride)
        return F.leaky_relu(y,.2) if act else y
    # Static test: all five stream entries and the recurrent input are the same damaged crop.
    a=x*2-1
    b=a.unsqueeze(2).repeat(1,1,5,1,1)
    y=a
    for j in range(4):
        b=conv(b,f'encoder3d.model.{2*j}',1 if j==0 else 2)
        y=conv(y,f'encoder2d.model.{1+3*j}',1 if j==0 else 2)
    y=y+b.squeeze(2)
    for j in range(4):
        k=f'blocks.{j}.conv_block.'
        y=y+conv(conv(y,k+'1'),k+'4',act=False)
    for j in range(3):
        y=conv(F.interpolate(y,scale_factor=2,mode='bilinear',align_corners=False),f'decoder.{j}.convup.2')
    return ((F.conv2d(F.pad(y,[3]*4,'reflect'),w['decoder.4.weight'],w['decoder.4.bias'])+a).tanh()+1)/2

def lada(w,x):
    # T=1: no flow or deformation is applied at the first index of each propagation branch.
    def conv(y,k,s=1):
        k='generator_ema.'+k
        return F.conv2d(y,w[k+'.weight'],w[k+'.bias'],s,1)
    def act(y):return F.leaky_relu(y,.1)
    def blocks(y,k):
        y=act(conv(y,k+'.main.0'))
        j=0
        while 'generator_ema.'+k+f'.main.2.{j}.conv1.weight' in w:
            p=k+f'.main.2.{j}.conv'
            y=y+conv(F.relu(conv(y,p+'1')),p+'2')
            j+=1
        assert j>0
        return y
    x=x.flip(1)
    z=blocks(act(conv(act(conv(x,'feat_extract.0',2)),'feat_extract.2',2)),'feat_extract.4')
    states=[z]
    for k in ['backward_1','forward_1','backward_2','forward_2']:
        states.append(blocks(torch.cat(states+[torch.zeros_like(z)],1),'backbone.'+k))
    y=blocks(torch.cat(states,1),'reconstruction')
    for j in [1,2]:y=act(F.pixel_shuffle(conv(y,f'upsample{j}.upsample_conv'),2))
    return (x+conv(act(conv(y,'conv_hr')),'conv_last')).flip(1)

@torch.inference_mode()
def run():
    records={}
    for name,fn,sz in [('dm9',dm9,128),('dmvideo',video,256),('lada12',lada,256)]:
        w=weights(name)
        times=[]
        for side in (192,256,320,384):
          pad=(384-side)//2
          for i in range(13):
            d=np.array(Image.open(root/'跨图纹理实验'/f'{i}_16_input.png').convert('RGB'))
            crop=cv2.resize(d[pad:384-pad,pad:384-pad],(sz,sz),interpolation=cv2.INTER_CUBIC if side<sz else cv2.INTER_AREA)
            x=torch.tensor(crop,device='cuda').permute(2,0,1)[None].float()/255
            torch.cuda.synchronize()
            tick=time.perf_counter()
            z=fn(w,x)
            assert torch.isfinite(z).all() and x.shape==z.shape
            y=z[0].permute(1,2,0).clamp(0,1).mul(255).round().byte().cpu().numpy()
            times.append(round(time.perf_counter()-tick,4))
            area=cv2.resize(y,(side,side),interpolation=cv2.INTER_CUBIC)[128-pad:256-pad,128-pad:256-pad]
            r=d.copy()
            r[128:256,128:256]=area
            Image.fromarray(r).save(dest/f'{i}_{name}_{side}.png')
        print(name,torch.cuda.get_device_name(),np.median(times))
        records[name]=times
    (dest/'runtime.json').write_text(json.dumps(dict(times=records,device=torch.cuda.get_device_name(),weights=hashes)))
if __name__=='__main__':run()
