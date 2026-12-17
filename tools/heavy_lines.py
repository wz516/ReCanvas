"""Offline comparison on controlled damage, no clean target in reconstruction."""
from seam_experiment import continue_edges,metric
from quality_experiment import root, np, cv2, Image, ImageDraw, ImageFont, diagnostics, RestorationEngine, candidate, lattice, json
from restore_engine import RestoreSettings
from restore_lama import fill

def rebuild(engine, damaged, seed, mask):
    b,_,_=lattice(damaged,mask)
    dist=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    out=seed.copy()
    # Hold centre as an anchor, and inpaint across the break at original resolution.
    for width in (100,39,16):
        ring=mask & (dist<=width)
        if width==100:
            enlarged=Image.fromarray(out).resize((384,384),Image.Resampling.LANCZOS)
            high=cv2.resize(ring.astype('uint8'),(384,384),interpolation=cv2.INTER_NEAREST)>0
            inferred=np.asarray(fill(engine,enlarged,high).resize((256,256),Image.Resampling.LANCZOS))
        else:
            inferred=np.asarray(fill(engine,Image.fromarray(out),ring))
        weight=np.clip((width-dist)/(width*.45),0,1)[:,:,None]
        w=.92 if width==100 else .76
        value=out.astype('f')+(inferred.astype('f')-out)*weight*w
        box=np.s_[64:192,64:192]
        for _ in range(3):
            error=cv2.resize(damaged[box].astype('f')-value[box],(128//b,)*2,interpolation=cv2.INTER_AREA)
            value[box]+=cv2.resize(error,(128,128),interpolation=cv2.INTER_CUBIC)*np.clip(dist[box]/(b*.55),0,1)[:,:,None]*.68
        out[mask]=np.clip(value[mask],0,255).round()
    # Restore observed block means with a smooth, boundary-tapered projection.
    rim=np.clip((dist-1)/6,0,1)[:,:,None]
    f=seed.astype('f')+(out.astype('f')-seed)*rim
    for _ in range(7):
        err=cv2.resize(damaged[box].astype('f')-f[box],(128//b,)*2,interpolation=cv2.INTER_AREA)
        f[box]+=cv2.resize(err,(128,128),interpolation=cv2.INTER_CUBIC)*rim[box]*.9
        np.clip(f,0,255,out=f)
    return f.round().astype('uint8')

def line_score(im,ref,region):
    def edges(a):
        return (cv2.Canny(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),45,95,L2gradient=True)>0)&region
    pred,true=edges(im),edges(ref)
    def near(a,b):
        return float((a & (cv2.distanceTransform((~b).astype('uint8'),cv2.DIST_L2,5)<=2)).sum()/max(1,a.sum()))
    p,r=near(pred,true),near(true,pred)
    return [round(n,4) for n in (p,r,2*p*r/max(1e-8,p+r))]

def main():
    raw=root/'.verification/user-mosaic-20261028'
    out=root/'重码线条实验三'
    out.mkdir(exist_ok=True)
    engine=RestorationEngine()
    mask=np.zeros((256,256),bool)
    mask[64:192,64:192]=1
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    rows=[]
    for region,name in zip(('face','fabric','background'),('面部','衣服','背景')):
        ref=np.array(Image.open(raw/(region+'_reference.png')).convert('RGB'))[128:384,128:384]
        panel=Image.new('RGB',(1420,780),'#121a28')
        draw=ImageDraw.Draw(panel)
        for i,title in enumerate(('原图','打码','上一版边缘延续','新方案 · 线条重建')):
            draw.text((12+354*i,9),title,font=font,fill='white')
        for j,b in enumerate((16,32)):
            damaged=ref.copy()
            patch=Image.fromarray(ref[mask].reshape(128,128,3)).resize((128//b,)*2,Image.Resampling.BOX)
            damaged[mask]=np.asarray(patch.resize((128,128),Image.Resampling.NEAREST)).reshape(-1,3)
            current=np.asarray(engine.automatic(Image.fromarray(damaged),RestoreSettings(mode='mosaic'),override_mask=mask).image)
            prev=continue_edges(candidate(engine,damaged,current[64:192,64:192],'line'),mask,min(20,b+7))
            new=rebuild(engine,damaged,prev,mask)
            assert np.array_equal(new[~mask],damaged[~mask])
            row=[region,b]
            for i,a in enumerate((ref,damaged,prev,new)):
                panel.paste(Image.fromarray(a[32:224,32:224]).resize((346,346),Image.Resampling.LANCZOS),(6+i*354,43+365*j))
                if i>=2:
                    row.append([line_score(a,ref,mask),metric(a,ref,mask)])
            draw.text((8,387+365*j),f'{b} px',font=font,fill='#90d7ff')
            rows.append(row)
            print(row,flush=True)
            Image.fromarray(new).save(out/f'{region}_{b}.png')
        panel.save(out/(name+'.png'))
    (out/'results.json').write_text(json.dumps(dict(rows=rows,runtime=diagnostics()),indent=2))
    print(diagnostics())
if __name__=='__main__':
    main()
