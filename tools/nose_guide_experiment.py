"""Isolated short-stroke ablation and explicitly guided preview. No model changes."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import json
root=Path(__file__).resolve().parents[1]
out=root/'重码短线实验'
out.mkdir(exist_ok=True)
def guide(image,start,end,mask):
    # A tapered pen with an ink tone sampled from nearby dark drawing strokes.
    a=np.array(image.convert('RGB'))
    y,x=np.indices(mask.shape)
    u,v=start
    dx,dy=np.subtract(end,start)
    t=np.clip(((x-u)*dx+(y-v)*dy)/max(dx*dx+dy*dy,1),0,1)
    d2=(x-u-t*dx)**2+(y-v-t*dy)**2
    width=.52+.12*np.sin(np.pi*t)
    alpha=np.exp(-d2/(2*width**2))*(.81-.31*t)*mask*(d2<4)
    ink=np.percentile(a[~mask],8,axis=0)
    return Image.fromarray(np.round(a+(ink-a)*alpha[:,:,None]).astype('uint8'))
def block(a,b):
    return np.array(Image.fromarray(a[64:192,64:192]).resize((128//b,)*2,Image.Resampling.BOX),float)
ref=Image.open(root/'.verification/user-mosaic-20261028/face_reference.png').convert('RGB').crop((128,128,384,384))
mask=np.zeros((256,256),bool)
mask[64:192,64:192]=1
a=np.array(ref)
no_line=a.copy()
# Approximate the local paper tone by interpolating adjacent pixels on each row.
for y in range(154,162):
    x=round(88.5+.58*(y-154))
    for i in range(-1,2):
        no_line[y,x+i]=np.rint((a[y,x-2].astype(float)*(2-i)+a[y,x+2].astype(float)*(2+i))/4)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
panel=Image.new('RGB',(1160,844),'#141b29')
draw=ImageDraw.Draw(panel)
for i,name in enumerate(('原图','打码','上次自动重建','两点引导示例')):
    draw.text((12+288*i,9),name,fill='white',font=font)
rows=[]
for j,b in enumerate((16,32)):
    old=Image.open(root/f'重码线条实验三/face_{b}.png').convert('RGB')
    # Endpoints annotated manually using the reference, never inferred.
    new=guide(old,(89,155),(92,161),mask)
    new.save(out/f'guided_{b}.png')
    old_a=np.array(old)
    new_a=np.array(new)
    changed=np.any(old_a!=new_a,axis=2)
    assert not changed[~mask].any()
    damaged=ref.copy()
    damaged.paste(Image.fromarray(block(a,b).astype('uint8')).resize((128,128),Image.Resampling.NEAREST),(64,64))
    for i,im in enumerate((ref,damaged,old,new)):
        panel.paste(im.crop((60,104,154,198)).resize((282,282),Image.Resampling.LANCZOS),(8+288*i,45+j*400))
        panel.paste(im.crop((76,151,108,161)).resize((282,88),Image.Resampling.NEAREST),(8+288*i,330+j*400))
    def mae(arr):
        return float(np.abs(arr[154:162,87:95].astype(float)-a[154:162,87:95]).mean())
    rows.append(dict(block=b,changed=int(changed.sum()),max_block_channel_delta=float(abs(block(a,b)-block(no_line,b)).max()),auto_mae=mae(old_a),guided_mae=mae(new_a)))
    draw.rectangle((8,45+j*400,78,75+j*400),fill='#141b29')
    draw.text((12,46+j*400),f'{b} px',fill='#96deff',font=font)
panel.save(out/'鼻子短线.png')
(out/'metrics.json').write_text(json.dumps(rows,indent=2))
print(rows)
