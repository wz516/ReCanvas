"""Independent texture and lighting tests. Model input never includes a clean target."""
from adaptive_trial import veil,root,Image,ImageDraw,ImageFont,cv2,np,json,RestorationEngine,RestoreSettings,continue_edges,diagnostics,lattice
from heavy_lines import line_score
from PIL import ImageOps
import sys
source=root/'.verification/detail-set'
out=root/'跨图纹理实验'
out.mkdir(exist_ok=True)
files=['0014.jpg','0030.jpg','brick.png','chelsea.png','coffee.png','motorcycle_left.png','OST_009.png','anime.png','rocket.jpg','grass.png','moon.png','hubble_deep_field.jpg','00003.png']
def load(name):
    im=Image.open(source/name).convert('RGB')
    return np.array(ImageOps.fit(im,(384,384),method=Image.Resampling.LANCZOS))

def relight(a):
    m,recovered,note=veil(a)
    if not m.any():return m,recovered,'none'
    score,x,y,w,h,angle,radius,opacity=note
    # Test the transition in several directions. Hard silhouettes and specular
    # edges should not be treated as an optical veil.
    t=np.arange(40)*2*np.pi/40
    u,v=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    dx=(w*u*np.cos(t)-h*v*np.sin(t))*.5*radius
    dy=(w*v*np.cos(t)+h*u*np.sin(t))*.5*radius
    r=np.linspace(.46,1.42,48)[:,None]
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')
    profile=cv2.remap(g,(x+r*dx).astype('f'),(y+r*dy).astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    drop=profile[:9].mean(0)-profile[32:40].mean(0)
    steps=-np.diff(profile,axis=0)[6:32]
    broad=(drop>14)&(steps.max(0)<.62*drop)&((steps>1).sum(0)>=4)
    core=profile[:8]
    depth=cv2.distanceTransform(m.astype('uint8'),2,5)
    inner=depth>.53*depth.max()
    flat=not inner.any() or np.ptp(np.percentile(g[inner],[5,95]))<4
    hard_edge=np.mean(abs(g-cv2.GaussianBlur(g,(0,0),1))[inner])>.5 if inner.any() else True
    if (flat and hard_edge) or broad.mean()<.38 or (core>243).mean()>.25 or np.median(drop)<18:
        return np.zeros_like(m),a.copy(),'review'
    # Limit contrast recovery near the boundary.
    f=recovered.astype('f')
    if broad.sum()>=15:
        # Estimate attenuation from the observed rays, allowing a displaced
        # and asymmetric soft boundary. Clamp to avoid dark halos.
        outside=np.median(profile[34:44],axis=0)
        amp=np.clip((np.median(profile[:9],axis=0)-outside)/np.maximum(20,255-outside),0,.75)
        opacity=np.clip(np.median(amp),.18,.72)
        normalized=(profile-outside)/np.maximum(14,np.median(profile[:9],axis=0)-outside)
        curve=np.clip(np.median(normalized[:,broad],axis=1),0,1)
        curve=np.maximum.accumulate(curve[::-1])[::-1]
        rays=np.where(broad[None,:],np.clip(normalized,0,1)*.55+curve[:,None]*.45,curve[:,None])
        rays[:7]=1
        rays[34:]=0
        rays=(np.roll(rays,1,1)+2*rays+np.roll(rays,-1,1))/4
        yy,xx=np.indices(g.shape,dtype='f')
        p=((xx-x)*u+(yy-y)*v)*2/(w*radius)
        q=((yy-y)*u-(xx-x)*v)*2/(h*radius)
        radial=np.hypot(p,q)
        field=cv2.remap(np.vstack([np.ones((1,40)),rays]).astype('f'),
            ((np.arctan2(q,p)*20/np.pi)%40).astype('f'),np.maximum(0,1+(radial-.46)*47/.96).astype('f').clip(0,48),
            cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        alpha=np.minimum(field*opacity,cv2.GaussianBlur(a.min(2).astype('f'),(0,0),1.4)/255)
        alpha*=np.clip(depth/4,0,1)
        alpha=alpha[:,:,None]
        f=np.clip((a.astype('f')-255*alpha)/(1-alpha),0,255)
    detail=f-cv2.GaussianBlur(f,(0,0),1.6)
    weight=depth
    value=f+np.clip(detail,-11,11)*np.minimum(1,weight/15)[:,:,None]*.24
    return m,np.clip(value,0,255).round().astype('uint8'),'accepted'

def recover(a,base,m):
    x,y,w,h=cv2.boundingRect(m.astype('uint8'))
    roi=np.s_[y:y+h,x:x+w]
    grid=lattice(a[roi],m[roi])
    if not grid:return base.copy(),0
    b,ox,oy=grid
    if ox or oy or w%b or h%b or not m[roi].all():return base.copy(),0
    # Compare the observed block averages with patches outside the damage.
    # Search at native and reduced scales; reject nonmatching texture.
    f=a.astype('f')
    target=cv2.resize(f[roi],(w//b,h//b),interpolation=cv2.INTER_AREA)
    pred=base[roi].astype('f')
    def resize(a):return cv2.resize(a,(w,h),interpolation=cv2.INTER_CUBIC)
    pred=pred*.86+resize(target)*.14
    def project(p):
        for _ in range(5):
            p=np.clip(p+.85*resize(target-cv2.resize(p,(w//b,h//b),interpolation=cv2.INTER_AREA)),0,255)
        return p
    pred=project(pred)
    n=3 if b>=12 else 4
    side=n*b
    stride=max(1,n//2)
    weight=np.outer(np.hanning(side+2)[1:-1],np.hanning(side+2)[1:-1])[:,:,None].astype('f')
    acc=np.zeros_like(pred);mass=np.zeros_like(pred[:,:,:1])
    # Dense box averages evaluated at every possible patch origin.
    samples=cv2.boxFilter(f,-1,(b,b),anchor=(0,0))
    valid=cv2.boxFilter(m.astype('f'),-1,(side,side),anchor=(0,0),normalize=False)<.5
    valid=valid[:len(a)-side+1,:a.shape[1]-side+1]
    found=0
    ys,xs=np.where(valid)
    if not len(xs):return base.copy(),0
    # Use sparse proposals and refine the best texture location.
    ys,xs=ys[::3],xs[::3]
    stack=np.stack([samples[ys+i*b,xs+j*b] for i in range(n) for j in range(n)],axis=1)
    gray=stack.mean(2)
    centered=gray-gray.mean(1,keepdims=True)
    norm=np.linalg.norm(centered,axis=1)
    for i in range(0,h//b-n+1,stride):
        for j in range(0,w//b-n+1,stride):
            key=target[i:i+n,j:j+n].reshape(-1,3)
            lum=key.mean(1)
            if lum.std()<4:continue
            corr=(centered@(lum-lum.mean()))/(norm*np.linalg.norm(lum-lum.mean())+.001)
            shortlist=np.argpartition(-corr,min(len(corr)-1,50))[:50]
            mismatch=np.abs(stack[shortlist]-key).mean((1,2))
            quality=corr[shortlist]-.003*mismatch
            k=shortlist[quality.argmax()]
            if corr[k]<.86 or quality.max()<.69:continue
            found+=1
            # Only transfer detail shared by several spatially distinct matches.
            votes=[]
            locations=[]
            for idx in np.argsort(-quality):
                if quality[idx]<quality.max()-.085:break
                k=shortlist[idx]
                if any(abs(xs[k]-px)+abs(ys[k]-py)<b for px,py in locations):continue
                locations.append((xs[k],ys[k]))
                patch=f[ys[k]:ys[k]+side,xs[k]:xs[k]+side]
                smooth=cv2.resize(stack[k].reshape(n,n,3),(side,side),interpolation=cv2.INTER_CUBIC)
                votes.append(np.clip(patch-smooth,-45,45))
                if len(votes)==5:break
            if len(votes)<2:
                found-=1
                continue
            strength=np.clip((quality.max()-.69)*3,0,.8)
            delta=np.mean(votes,axis=0)*strength
            if b>=12:
                delta*=.72
            region=np.s_[i*b:i*b+side,j*b:j*b+side]
            acc[region]+=delta*weight
            mass[region]+=weight
    if b>=12:
        # Keep line gradients in the model estimate while enforcing block colors.
        pred+=.23*np.clip(pred-cv2.GaussianBlur(pred,(0,0),2.1),-14,14)
    pred=project(pred+acc/(mass+.18))
    # Keep the previous solution at the outer boundary.
    fade=np.minimum(cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)[roi]/b,1)[:,:,None]
    result=base.copy()
    result[roi]=np.rint(base[roi]*(1-fade)+pred*fade)
    return result,found


def metrics(a,ref,m):
    core=cv2.erode(m.astype('uint8'),np.ones((17,17),np.uint8))>0
    if not core.any():core=m
    def band(x):
        g=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('f')
        return (g-cv2.GaussianBlur(g,(0,0),1.8))[core]
    high,truth=band(a),band(ref)
    return [round(float(np.abs(a[core].astype('f')-ref[core]).mean()),3),line_score(a,ref,core)[2],
            round(float(np.mean(abs(high-truth))),3),round(float(high.std()/max(.01,truth.std())),3)]

def haze(a,i):
    y,x=np.indices(a.shape[:2])
    dx=x-(175+(i*31)%53);dy=y-(161+(i*41)%84)
    c,s=np.cos(i*.63),np.sin(i*.63)
    r=np.hypot((dx*c+dy*s)/(64+i%4*7),(dy*c-dx*s)/(37+i%5*4))
    alpha=np.clip((1-r)/.32,0,1)[:,:,None]
    opacity=.45+.06*(i%5)
    hazy=cv2.GaussianBlur(a.astype('f'),(0,0),2.4)*(1-opacity)+255*opacity
    return np.rint(a*(1-alpha)+hazy*alpha).astype('uint8'),r<1

def main(render):
    engine=RestorationEngine()
    logs=[]
    for i,name in enumerate(files):
        ref=load(name)
        a,t=haze(ref,i)
        old=veil(ref)[0]
        new=relight(ref)[0]
        oldm,oldv,_=veil(a)
        newm,newv,state=relight(a)
        log=dict(name=name,clean=[int(old.sum()),int(new.sum())],coverage=[round(float(p[t].mean()),3) for p in (oldm,newm)],state=state,
                 errors=[round(float(abs(z[t].astype('f')-ref[t]).mean()),2) for z in (a,oldv,newv)])
        print(name,log['clean'],log['coverage'],log['errors'],flush=True)
        assert np.array_equal(newv[~newm],a[~newm])
        if render:
            for suffix,z in [('hazy',a),('before',oldv),('after',newv)]:Image.fromarray(z).save(out/f'{i}_{suffix}.png')
            for b in (8,16):
                roi=np.s_[128:256,128:256]
                m=np.zeros(ref.shape[:2],bool);m[roi]=1
                damaged=ref.copy()
                small=Image.fromarray(ref[roi]).resize((128//b,)*2,Image.Resampling.BOX)
                damaged[roi]=np.array(small.resize((128,128),Image.Resampling.NEAREST))
                cache=out/f'{i}_{b}_base.png'
                if not cache.exists():
                    p=engine.automatic(Image.fromarray(damaged),RestoreSettings(mode='mosaic'),override_mask=m)
                    base=continue_edges(np.array(p.image),m,16)
                    Image.fromarray(base).save(cache)
                else:base=np.array(Image.open(cache))
                final,count=recover(damaged,base,m)
                assert np.array_equal(final[~m],damaged[~m])
                log[str(b)]=[metrics(z,ref,m) for z in (base,final)]+[count]
                Image.fromarray(final).save(out/f'{i}_{b}_final.png')
                Image.fromarray(damaged).save(out/f'{i}_{b}_input.png')
        logs.append(log)
    if render:
        (out/'scores.json').write_text(json.dumps(logs,indent=2))
        print(diagnostics())
if __name__=='__main__':main('--render' in sys.argv)
