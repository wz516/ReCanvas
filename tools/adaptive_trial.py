"""Bench only. Detection receives the degraded RGB array, never a mask."""
from local_damage_trial import *
out=root/'自动定位实验'
out.mkdir(exist_ok=True)

def veil(a):
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')
    high=cv2.blur(abs(g-cv2.GaussianBlur(g,(0,0),1.1)),(7,7))
    candidates=[]
    for threshold in (.29,.34,.46,.58,.85,1.3):
        smooth=((high<threshold)&(g>95)).astype('uint8')
        smooth=cv2.morphologyEx(smooth,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
        for contour in cv2.findContours(smooth,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area=cv2.contourArea(contour)
            if not 1400<area<.23*g.size or len(contour)<6:continue
            (x,y),(w,h),angle=cv2.fitEllipse(contour)
            if min(w,h)<38 or max(w,h)>3*min(w,h) or area/(w*h*.785)<.73:continue
            if min(x,y,g.shape[1]-x,g.shape[0]-y)<max(w,h)*.65:continue
            points=contour[:,0].astype('f')-[x,y]
            theta=np.deg2rad(angle)
            u,v=np.cos(theta),np.sin(theta)
            rr=np.hypot((points[:,0]*u+points[:,1]*v)*2/w,(points[:,1]*u-points[:,0]*v)*2/h)
            if np.mean(abs(rr-1))>.13:continue
            ry,rx=np.indices(g.shape,dtype='f')
            rx-=x;ry-=y
            r=np.hypot((rx*u+ry*v)*2/w,(ry*u-rx*v)*2/h)
            core=r<.85
            ring=(r>1.45)&(r<1.85)
            if ring.sum()<300:continue
            contrast=g[core].mean()-g[ring].mean()
            ratio=high[ring].mean()/(high[core].mean()+.1)
            score=contrast*min(ratio,10)*(1-4*np.mean(abs(rr-1)))
            if contrast>20 and ratio>2 and score>210 and g[core].mean()<227 and max(w,h)<.4*min(g.shape):
                candidates.append((score,x,y,w,h,angle))
    if not candidates:return np.zeros_like(g,bool),a.copy(),None
    score,x,y,w,h,angle=max(candidates)
    theta=np.deg2rad(angle)
    u,v=np.cos(theta),np.sin(theta)
    ry,rx=np.indices(g.shape,dtype='f')
    rx-=x;ry-=y
    dx=(rx*u+ry*v)*2/w
    dy=(ry*u-rx*v)*2/h
    r=np.hypot(dx,dy)
    # Estimate the extent from the transition in local brightness.
    profile=np.array([g[(r>=t)&(r<t+.08)].mean() for t in np.arange(.5,1.91,.08)])
    radius=float(np.clip(.5+.08*np.argmax(profile[:-2]-profile[2:])+.26,1.26,1.52))
    r/=radius
    vals=[]
    for t in np.linspace(-np.pi,np.pi,16,endpoint=False):
        section=(dx*np.cos(t)+dy*np.sin(t))>.92*r*radius
        inside=a[section&(r<.63)]
        outside=a[section&(r>1.03)&(r<1.38)]
        if min(len(inside),len(outside))>25:
            vals.append(1-(255-np.percentile(inside,15))/max(15,255-np.percentile(outside,15)))
    if not vals:return np.zeros_like(g,bool),a.copy(),None
    opacity=np.clip(np.median(vals),0,.64 if np.median(vals)<.73 else .40)
    alpha=np.clip((1-r)/.36,0,1)[:,:,None]*opacity
    base=np.clip((a.astype('f')-255*alpha)/(1-alpha),0,255).astype('f')
    est=base.copy()
    for _ in range(4):
        res=base-cv2.GaussianBlur(est,(0,0),1.7)
        est=np.clip(est+.65*cv2.GaussianBlur(res,(0,0),.95),0,255)
    result=base+(est-base)*np.minimum(1,alpha*2)
    return alpha[:,:,0]>0,result.round().astype('uint8'),[round(float(i),2) for i in (score,x,y,w,h,angle,radius,opacity)]

def paired_lines(a):
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    found=np.zeros_like(g)
    seg=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD,.9).detect(g)[0]
    if seg is None:return found>0
    seg=seg.reshape(-1,4)
    seg=seg[np.linalg.norm(seg[:,:2]-seg[:,2:],axis=1)>34]
    for i,line in enumerate(seg):
        p,q=line[:2],line[2:]
        d=q-p
        length=np.linalg.norm(d)
        d=d/length
        normal=np.array([-d[1],d[0]])
        for other in seg[i+1:]:
            c,e=other[:2],other[2:]
            if abs((e-c)@normal)>1.8 or (e-c)@d>0:continue
            gap=((c+e)*.5-p)@normal
            if not 1.6<abs(gap)<13:continue
            l=max(0,(e-p)@d)
            h=min(length,(c-p)@d)
            if h-l<max(34,5*abs(gap)) or h-l<.63*max(length,np.linalg.norm(e-c)):continue
            pt=p+np.arange(l,h)[:,None]*d
            def samples(t):
                loc=np.rint(pt+t*normal).astype(int)
                return g[loc[:,1].clip(0,len(g)-1),loc[:,0].clip(0,g.shape[1]-1)].astype('f')
            m=samples(gap/2)
            outside=np.minimum(samples(-np.sign(gap)*3),samples(gap+np.sign(gap)*3))
            if np.median(m)>80 or np.mean(m<outside*.62)<.76 or np.median(outside-m)<29:continue
            l=min(0,(e-p)@d)-1
            h=max(length,(c-p)@d)+1
            poly=np.array([p+l*d,p+h*d,p+h*d+normal*gap,p+l*d+normal*gap])
            cv2.fillConvexPoly(found,np.rint(poly).astype('int32'),1)
    return found>0


def lines(a):
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')
    closed=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
    dark=(g<85)&(g<closed*.52)&(closed-g>29)
    lines=cv2.HoughLinesP(dark.astype('uint8'),1,np.pi/360,54,minLineLength=72,maxLineGap=6)
    result=np.zeros_like(dark)
    if lines is None:return result
    for x,y,u,v in lines.reshape(-1,4)[:90]:
        d=np.array([u-x,v-y],float)
        length=np.linalg.norm(d)
        d/=length
        normal=np.array([-d[1],d[0]])
        loc=np.rint(np.array([x,y])+d*np.arange(-20,int(length)+21)[:,None,None]+normal*np.arange(-14,15)[:,None]).astype(int)
        xx,yy=loc[:,:,0].clip(0,g.shape[1]-1),loc[:,:,1].clip(0,g.shape[0]-1)
        valid=dark[yy,xx]
        mid=valid[20:-20]
        if mid[:,14].mean()<.82 or np.median(g[yy[20:-20,14],xx[20:-20,14]])>64:continue
        ids=np.where(mid.mean(0)>.54)[0]
        if not len(ids) or ids[-1]-ids[0]>11:continue
        l,r=max(0,ids[0]-1),min(28,ids[-1]+1)
        band=valid[:,l:r+1]
        side=g[yy,xx]
        bright=np.minimum(side[:,max(0,l-2)],side[:,min(28,r+2)])
        if np.mean(bright[20:-20]-side[20:-20,14]>22)<.68:continue
        ratio=side[20:-20,14]/(bright[20:-20]+1)
        if length<105 or np.median(abs(ratio-np.median(ratio)))>.06:continue
        t,z=np.where(band)
        result[yy[t,z+l],xx[t,z+l]]=True
    result=cv2.morphologyEx(result.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    return cv2.dilate(result,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))>0

def jpeg_grid(a):
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')
    # Long, aligned cell borders. Score perpendicular transitions in candidate lattices.
    dx=np.abs(np.diff(g,axis=1,prepend=g[:,:1]))
    dy=np.abs(np.diff(g,axis=0,prepend=g[:1]))
    def linescores(dx):
        return cv2.blur((dx>7).astype('f'),(1,19))
    sx,sy=linescores(dx),linescores(dy.T).T
    result=np.zeros_like(g,bool)
    for b in (6,8,10,12,16,20,24,32):
        # Gather enough complete cells to reject compression grid alone.
        n=4 if b>=16 else 6
        size=b*n
        edge=cv2.boxFilter(sx,-1,(1,size),anchor=(0,0),borderType=cv2.BORDER_CONSTANT)
        horiz=cv2.boxFilter(sy,-1,(size,1),anchor=(0,0),borderType=cv2.BORDER_CONSTANT)
        xs=sum(np.roll(edge,-i*b,axis=1) for i in range(n+1))/(n+1)
        ys=sum(np.roll(horiz,-i*b,axis=0) for i in range(n+1))/(n+1)
        score=np.minimum(xs,ys)
        score[-size:]=0;score[:,-size:]=0
        peaks=np.argwhere((score>.23)&(score==cv2.dilate(score,np.ones((5,5),np.uint8))))
        for y,x in sorted(peaks,key=lambda p:-score[tuple(p)])[:80]:
            tile=g[y:y+size,x:x+size].reshape(n,b,n,b)
            inner=tile[:,1:-1,:,1:-1]
            if np.median(inner.std((1,3)))>2.4 or inner.mean((1,3)).std()<4:continue
            if np.mean(inner.std((1,3))<4)<.8:continue
            result[y:y+size,x:x+size]=1
    refined=np.zeros_like(result)
    _,labs,stats,_=cv2.connectedComponentsWithStats(result.astype('uint8'),8)
    for idx,(x,y,w,h,area) in enumerate(stats[1:],1):
        grid=lattice(a,labs==idx)
        if not grid:continue
        step,ox,oy=grid
        def bounds(grad,offset,start,end,cross1,cross2):
            opts=[]
            for pos in range(offset,grad.shape[1],step):
                if pos<2 or pos>=grad.shape[1]-2:continue
                edge=grad[cross1:cross2,pos]
                score=np.minimum(edge,20).mean()+7*(edge>4).mean()
                opts.append((pos,score))
            sides=[]
            for anchor in (start,end):
                local=[(s-.025*abs(p-anchor),p) for p,s in opts if abs(p-anchor)<=max(4*step,64)]
                sides.append(max(local)[1] if local else anchor)
            return sides
        if step<=12:
            nr,nc=(np.array(g.shape)-[oy,ox])//step
            blocks=g[oy:oy+nr*step,ox:ox+nc*step].reshape(nr,step,nc,step)
            flat=(blocks.std((1,3))<.3).astype('uint8')
            _,groups,rects,_=cv2.connectedComponentsWithStats(flat,4)
            for i,(cx,cy,cw,ch,count) in enumerate(rects[1:],1):
                if min(cw,ch)<5 or count<.88*cw*ch:continue
                l,t=ox+cx*step,oy+cy*step
                patch=refined[t:t+ch*step,l:l+cw*step]
                if (labs[t:t+ch*step,l:l+cw*step]==idx).mean()>.08:
                    patch[:]=True
            continue
        # Prefer an abrupt change from flat cells to normal texture at each border.
        def scan(img,grad,phase,start,end,c1,c2):
            scores=[[],[]]
            for p in range(phase,img.shape[1],step):
                if p<step or p>img.shape[1]-step:continue
                if min(abs(p-start),abs(p-end))>max(64,step*3):continue
                edge=grad[c1:c2,p]
                texture=[]
                for q in (p-step,p):
                    patch=img[c1:c2,q+1:q+step-1]
                    texture.append(np.mean(np.minimum(patch.std(1),10)))
                for i,anchor in enumerate([start,end]):
                    if abs(p-anchor)>max(64,step*3):continue
                    if (p-(start+end)/2)*(2*i-1)<step:continue
                    value=texture[i]-texture[1-i]+.2*np.minimum(edge,24).mean()-.025*abs(p-anchor)
                    scores[i].append((value,p))
            return [max(v)[1] if v else z for v,z in zip(scores,[start,end])]
        l,r=scan(g,dx,ox,x,x+w,y,y+h)
        t,b=scan(g.T,dy.T,oy,y,y+h,l,r)
        l,r=scan(g,dx,ox,x,x+w,t,b)
        if min(r-l,b-t)<4*step or max(r-l,b-t)>2*min(r-l,b-t):continue
        refined[t:b,l:r]=1
    return refined

def source_images():
    refs=[np.array(Image.open(raw/(k+'_reference.png')).convert('RGB')) for k in ('face','fabric','background')]
    refs.append(np.array(Image.open(root/'.verification/diffusion/astronaut.png').convert('RGB')))
    original=Image.open(json.loads((raw/'results.json').read_text(encoding='utf8'))['source']).convert('RGB')
    refs.append(np.array(original.crop((2990,155,3502,667))))
    return refs

def jpeg(a):
    return cv2.imdecode(cv2.imencode('.jpg',a[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,88])[1],1)[:,:,::-1].copy()

def degrade(ref,j,k):
    x,y=[(249,239),(256,256),(256,256),(222,105),(256,256)][j]
    a=ref.copy()
    if k==0:
        angle=[0,26,90,-14,43][j]
        w=[2,4,6,3,8][j]
        m=np.zeros(ref.shape[:2],np.uint8)
        cv2.fillConvexPoly(m,np.rint(cv2.boxPoints(((x+.5,y+.5),(143,w-1),angle))).astype('int32'),1)
        truth=m>0
        a[truth]=np.rint(a[truth]*(.31 if j%2 else 0))
        return jpeg(a),truth,(x,y)
    if k==1:
        b=[16,8,32,16,32][j]
        roi=np.s_[y-64:y+64,x-64:x+64]
        truth=np.zeros(ref.shape[:2],bool)
        truth[roi]=1
        a[roi]=np.asarray(Image.fromarray(ref[roi]).resize((128//b,)*2,Image.Resampling.BOX).resize((128,128),Image.Resampling.NEAREST))
        return jpeg(a),truth,(x,y)
    yy,xx=np.indices(ref.shape[:2])
    dx,dy=xx-x,yy-y
    t=[0,.38,-.53,.12,.62][j]
    u,v=np.cos(t),np.sin(t)
    r=np.hypot((dx*u+dy*v)/[83,91,78,68,75][j],(dy*u-dx*v)/[53,45,58,48,52][j])
    w=np.clip((1-r)/.32,0,1)[:,:,None]
    strength=[.48,.68,.56,.46,.58][j]
    haze=cv2.GaussianBlur(ref.astype('f'),(0,0),2.3)*(1-strength)+255*strength
    return np.rint(ref*(1-w)+haze*w).astype('uint8'),r<1,(x,y)

def bench(render):
    engine=RestorationEngine()
    refs=source_images()
    records=[]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    for k,title in enumerate(('压缩细条','压缩马赛克','自动泛白')):
        panel=Image.new('RGB',(1120,1550),'#141c29')
        draw=ImageDraw.Draw(panel)
        for i,t in enumerate(['原图','受损输入','自动选区','试修结果']):
            draw.text((10+i*280,7),t,font=font,fill='white')
        for j,ref in enumerate(refs):
            damaged,truth,(x,y)=degrade(ref,j,k)
            if k<2:
                fn=(lines,jpeg_grid)[k]
                clean=fn(jpeg(ref))
                m=fn(damaged)
                new=damaged.copy()
                if render and m.any():
                    settings=RestoreSettings(mode='bar' if k==0 else 'mosaic',inpaint_model='lama')
                    pred=np.asarray(engine.automatic(Image.fromarray(damaged),settings,override_mask=m).image)
                    new=continue_edges(pred,m,7 if not k else 16)
                note=None
            else:
                clean=veil(ref)[0]
                m,new,note=veil(damaged)
            assert np.array_equal(new[~m],damaged[~m])
            def err(a):return round(float(np.abs(a[truth].astype('f')-ref[truth]).mean()),2)
            row=[k,j,int(clean.sum()),round(float(m[truth].mean()),3),int((m&~truth).sum()),err(damaged),err(new),note]
            print(row,flush=True)
            records.append(row)
            overlay=damaged.copy()
            overlay[m]=.5*overlay[m]+np.array([0,108,95])
            top=36+j*302
            draw.text((8,top),f'覆盖 {row[3]:.1%}    选区外多选 {row[4]} px',font=font,fill='#9dd5fa')
            for i,a in enumerate((ref,damaged,overlay,new)):
                u=max(0,y-108)
                patch=Image.fromarray(a[u:u+216,x-108:x+108]).resize((273,273),Image.Resampling.LANCZOS)
                panel.paste(patch,(4+i*280,top+24))
        if render:panel.save(out/(title+'.png'))
    if render:(out/'results.json').write_text(json.dumps(dict(columns=['kind','source','clean_selected','coverage','extra','input_mae','output_mae','veil_fit'],rows=records,runtime=diagnostics()),indent=2))
if __name__=='__main__':bench('--render' in sys.argv)
