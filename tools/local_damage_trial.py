"""Experimental isolated-region tests. No production or package changes."""
from pathlib import Path
import sys,json,cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from restore_engine import RestorationEngine,RestoreSettings
from restore_mosaic import lattice,exact_grids
from restore_runtime import diagnostics
from seam_experiment import continue_edges
out=root/'细条与泛白实验'
out.mkdir(exist_ok=True)
raw=root/'.verification/user-mosaic-20261028'

def strips(a):
    dark=cv2.inRange(a,(0,0,0),(10,10,10))
    # Use directional openings so narrow diagonals survive.
    core=np.zeros_like(dark)
    for angle in np.arange(0,180,5):
        v=np.rint(6*np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])).astype(int)
        k=np.zeros((13,13),np.uint8)
        cv2.line(k,tuple(6-v),tuple(6+v),1)
        core|=cv2.morphologyEx(dark,cv2.MORPH_OPEN,k)
    result=np.zeros_like(core)
    for contour in cv2.findContours(core,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        rect=cv2.minAreaRect(contour)
        w,h=sorted(rect[1])
        if not (.8<=w<=13 and h>=36 and h>=6*w):continue
        if cv2.contourArea(contour)<.58*w*h:continue
        if np.min(cv2.boxPoints(rect))<3:continue
        region=cv2.drawContours(np.zeros_like(core),[contour],-1,1,-1)
        m=(cv2.dilate(region,np.ones((5,5),np.uint8))>0)&(dark>0)
        ring=(cv2.dilate(m.astype('uint8'),np.ones((7,7),np.uint8))>0)&~m
        if ring.any() and a[ring].mean()>38 and a[m].std()<4:
            result[m]=1
    # Pure black bars may intersect near-black eyelashes and clothing.
    pure=cv2.inRange(a,(0,0,0),(0,0,0))
    for contour in cv2.findContours(pure,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        rect=cv2.minAreaRect(contour)
        w,h=sorted(rect[1])
        if .8<=w<=13 and h>=max(36,6*w) and cv2.contourArea(contour)>.57*w*h:
            hull=cv2.drawContours(np.zeros_like(pure),[contour],-1,1,-1)
            on=(hull>0)&(pure>0)
            ring=(cv2.dilate(hull,np.ones((7,7),np.uint8))>0)&~on
            if ring.any() and np.mean(a[ring])>38:
                result[on]=1
                result[(cv2.dilate(hull,np.ones((3,3),np.uint8))>0)&(pure==0)]=0
    return result>0

def grids(a):
    result=np.zeros(a.shape[:2],bool)
    for x,y,r,b in exact_grids(a):result[y:b,x:r]=1
    # Also test sparse grids with only four cells per axis.
    flat=np.ones((a.shape[0]-1,a.shape[1]-1),bool)
    for c in range(3):
        g=a[:,:,c]
        v=g[:-1]==g[1:]
        flat &= v[:,:-1]&v[:,1:]&(g[:-1,1:]==g[:-1,:-1])
    _,_,stats,_=cv2.connectedComponentsWithStats(flat.astype('uint8'),8)
    pool={}
    for x,y,w,h,s in stats[1:]:
        if w==h and 9<=w<=63 and s==w*h:
            n=int(w+1)
            pool.setdefault((n,x%n,y%n),set()).add((int(x),int(y)))
    for (n,_,_),cells in pool.items():
        for x,y in cells:
            if (x-n,y) in cells or (x,y-n) in cells:continue
            patch=a[y:y+4*n,x:x+4*n]
            if patch.shape[:2]!=(4*n,4*n):continue
            blocks=patch.reshape(4,n,4,n,3)
            if not np.all(blocks==blocks[:,:1,:,:1]):continue
            if len(np.unique(patch[::n,::n].reshape(-1,3),axis=0))>=12:
                result[y:y+4*n,x:x+4*n]=1
    return result

def glare(a,centre,radii):
    # A coarse ellipse is supplied by the operator. Estimate white veil from local contrast.
    y,x=np.indices(a.shape[:2])
    r=np.hypot((x-centre[0])/radii[0],(y-centre[1])/radii[1])
    f=a.astype('f')
    # Compare darker quantiles across nearby angular sectors, robust to bright details.
    angle=np.arctan2((y-centre[1])/radii[1],(x-centre[0])/radii[0])
    samples=[]
    for i in range(12):
        sector=(np.abs(np.angle(np.exp(1j*(angle-i*np.pi/6))))<.32)
        near=f[sector&(r<.66)].min(1)
        far=f[sector&(r>1.04)&(r<1.32)].min(1)
        if min(len(near),len(far))<20:continue
        samples.append(1-(255-np.percentile(near,20))/max(20,255-np.percentile(far,20)))
    opacity=float(np.clip(np.median(samples) if samples else 0,0,.8))
    alpha=(np.clip((1.04-r)/.39,0,1)*opacity)[:,:,None].astype('f')
    base=np.clip((f-255*alpha)/(1-alpha),0,255)
    # Damped deconvolution on unclipped pixels.
    restored=base.copy()
    for _ in range(5):
        err=base-cv2.GaussianBlur(restored,(0,0),1.65)
        restored=np.clip(restored+.65*cv2.GaussianBlur(err,(0,0),.95),0,255)
    blend=np.minimum(1,alpha*2)
    return np.clip(base+blend*(restored-base),0,255).round().astype('uint8'),opacity


def main():
    engine=RestorationEngine()
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    records=[]
    refs=[np.array(Image.open(raw/(k+'_reference.png')).convert('RGB')) for k in ('face','fabric','background')]
    refs.append(np.array(Image.open(root/'.verification/diffusion/astronaut.png').convert('RGB')))
    original=Image.open(json.loads((raw/'results.json').read_text(encoding='utf8'))['source']).convert('RGB')
    refs.append(np.array(original.crop((2990,155,3502,667))))
    clean=[(int(strips(im).sum()),int(grids(im).sum())) for im in refs]
    print('clean',clean,flush=True)
    for kind,title in enumerate(('细黑条','马赛克','高亮模糊')):
        panel=Image.new('RGB',(1120,1550),'#121924')
        draw=ImageDraw.Draw(panel)
        for i,t in enumerate(['原图','模拟损坏',['邻域填充','双三次插值','未处理'][kind],'实验结果']):
            draw.text((10+i*280,7),t,font=font,fill='white')
        for j,ref in enumerate(refs):
            x,y=[(249,239),(256,256),(256,256),(222,105),(256,256)][j]
            damaged=ref.copy()
            info={}
            if kind==0:
                angle=[0,26,90,-14,43][j]
                w=[2,4,6,3,8][j]
                shape=np.zeros(ref.shape[:2],np.uint8)
                cv2.fillConvexPoly(shape,np.rint(cv2.boxPoints(((x+.5,y+.5),(143,w-1),angle))).astype('int32'),1)
                truth=shape>0
                damaged[truth]=0
                m=strips(damaged)
                baseline=cv2.inpaint(damaged,m.astype('uint8'),3,cv2.INPAINT_TELEA)
                pred=np.asarray(engine.automatic(Image.fromarray(damaged),RestoreSettings(mode='bar',inpaint_model='lama'),override_mask=m).image)
                new=continue_edges(pred,m,7)
                label=f'{w} px / {angle}°'
            elif kind==1:
                b=[16,8,32,16,32][j]
                roi=np.s_[y-64:y+64,x-64:x+64]
                truth=np.zeros(ref.shape[:2],bool)
                truth[roi]=1
                small=Image.fromarray(ref[roi]).resize((128//b,)*2,Image.Resampling.BOX)
                damaged[roi]=np.asarray(small.resize((128,128),Image.Resampling.NEAREST))
                m=grids(damaged)
                baseline=damaged.copy()
                baseline[roi]=np.asarray(small.resize((128,128),Image.Resampling.BICUBIC))
                pred=np.asarray(engine.automatic(Image.fromarray(damaged),RestoreSettings(mode='mosaic',quality='hd'),override_mask=m).image)
                new=continue_edges(pred,m,min(20,b+7))
                label=f'{b} px'
            else:
                yy,xx=np.indices(ref.shape[:2])
                r=np.hypot((xx-x)/83,(yy-y)/53)
                w=np.clip((1-r)/.32,0,1)[:,:,None]
                strength=[.48,.68,.56,.46,.58][j]
                haze=cv2.GaussianBlur(ref.astype('f'),(0,0),2.3)*(1-strength)+255*strength
                damaged=np.rint(ref*(1-w)+haze*w).astype('uint8')
                truth=r<1
                baseline=damaged.copy()
                new,alpha=glare(damaged,(x+2,y-3),(86,55))
                info['estimated']=round(alpha,3)
                m=np.hypot((xx-x-2)/86,(yy-y+3)/55)<1.04
                label=f'泛白 {strength:.0%} / 估计 {alpha:.0%}'
            assert np.array_equal(new[~m],damaged[~m])
            def err(a):return round(float(np.abs(a[truth].astype('f')-ref[truth]).mean()),2)
            row=dict(kind=kind,image=j,label=label,coverage=round(float(m[truth].mean()),4),extra=int((m&~truth).sum()),mae=[err(a) for a in [damaged,baseline,new]],**info)
            print(row,flush=True)
            records.append(row)
            top=36+j*302
            draw.text((8,top),label,font=font,fill='#9dd5fa')
            for i,a in enumerate((ref,damaged,baseline,new)):
                u=max(0,y-108)
                patch=Image.fromarray(a[u:u+216,x-108:x+108]).resize((273,273),Image.Resampling.LANCZOS)
                panel.paste(patch,(4+i*280,top+24))
            Image.fromarray(new).save(out/f'{title}_{j}.png')
        panel.save(out/(title+'.png'))
    (out/'results.json').write_text(json.dumps(dict(clean=clean,rows=records,runtime=diagnostics()),ensure_ascii=False,indent=2),encoding='utf8')
    print(diagnostics())
if __name__=='__main__':main()
