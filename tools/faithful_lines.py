"""Controlled reconstruction on a 128px square. Reference is confined to evaluation."""
from heavy_lines import (np,cv2,Image,ImageDraw,ImageFont,root,json,fill,RestorationEngine,
                         lattice,diagnostics,line_score,metric,RestoreSettings,continue_edges,candidate)
box=np.s_[64:192,64:192]

def propose(engine,damaged,mask):
    guesses=[]
    for size in (256,320,384,448,512):
        for flip in (False,True):
            im=damaged[:,::-1] if flip else damaged
            inp=Image.fromarray(im).resize((size,size),Image.Resampling.LANCZOS)
            hole=cv2.resize(mask.astype('uint8'),(size,size),interpolation=cv2.INTER_NEAREST)>0
            pred=np.array(fill(engine,inp,hole).resize((256,256),Image.Resampling.LANCZOS))
            guesses.append((pred[:,::-1] if flip else pred)[box])
    return np.array(guesses,dtype='f')

def fuse(damaged,mask,base,guesses):
    b,_,_=lattice(damaged[box],mask[box])
    n=128//b
    target=damaged[box].astype('f')
    def reduce(a):
        return cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA)
    def expand(a):
        return cv2.resize(a,(128,128),interpolation=cv2.INTER_CUBIC)
    obs=reduce(target)
    coarse=np.stack([reduce(g) for g in guesses])
    err=np.mean(abs(coarse-obs),axis=3)
    # Rank hypotheses against the uncorrected observations, before enforcing consistency.
    cost=np.stack([expand(.53*e+.47*cv2.GaussianBlur(e,(3,3),.8)) for e in err])
    weights=np.exp(-(cost-cost.min(0))/(3.0+.09*cost.min(0)))
    weights/=weights.sum(0)
    pred=(guesses*weights[:,:,:,None]).sum(0)
    spread=np.sqrt((((guesses-pred)**2)*weights[:,:,:,None]).sum(0).mean(2))
    # Unsupported marks fade toward the estimate that retained the mosaic.
    uncertainty=cv2.GaussianBlur(spread,(0,0),2)
    trust=np.clip(1.04-uncertainty/85-cost.min(0)/85,.22,.91)
    dist=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)[box]
    rim=np.clip((dist-1)/5,0,1)[:,:,None]
    f=base[box].astype('f')
    f+=(pred-f)*trust[:,:,None]*rim
    # Carry fine strokes from one coherent proposal, avoiding averaged double contours.
    def blur(a):
        return cv2.GaussianBlur(a,(0,0),1.65)
    best=guesses[np.argmin(err.mean((1,2)))]
    delta=blur(best)-blur(f)
    reliability=np.exp(-np.mean(abs(delta),axis=2)/42)[:,:,None]
    f+=.65*rim*reliability*(best-blur(best)-(f-blur(f)))
    for _ in range(12):
        f=np.clip(f+.92*expand(obs-reduce(f))*rim,0,255)
    out=damaged.copy()
    out[box]=f.round()
    return out

def main():
    raw=root/'.verification/user-mosaic-20261028'
    out=root/'忠实线条实验'
    out.mkdir(exist_ok=True)
    engine=RestorationEngine()
    mask=np.zeros((256,256),bool)
    mask[box]=True
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    rows=[]
    for region,name in zip(('face','fabric','background'),('面部','衣服','背景')):
        ref=np.array(Image.open(raw/(region+'_reference.png')).convert('RGB'))[128:384,128:384]
        panel=Image.new('RGB',(1420,780),'#121a28')
        draw=ImageDraw.Draw(panel)
        for i,title in enumerate(('原图','打码','上次线条重建','本次自动重建')):
            draw.text((12+354*i,9),title,font=font,fill='white')
        for j,b in enumerate((16,32)):
            damaged=ref.copy()
            patch=Image.fromarray(ref[box]).resize((128//b,)*2,Image.Resampling.BOX)
            damaged[box]=np.asarray(patch.resize((128,128),Image.Resampling.NEAREST))
            cache=out/f'{region}_{b}.npz'
            if not cache.exists():
                current=np.asarray(engine.automatic(Image.fromarray(damaged),RestoreSettings(mode='mosaic'),override_mask=mask).image)
                base=continue_edges(candidate(engine,damaged,current[box],'line'),mask,20)
                guesses=propose(engine,damaged,mask)
                np.savez(cache,base=base,guesses=guesses,damaged=damaged)
            with np.load(cache) as data:
                assert np.array_equal(data['damaged'],damaged)
                new=fuse(damaged,mask,data['base'],data['guesses'])
            assert np.array_equal(new[~mask],damaged[~mask])
            old=np.array(Image.open(root/'重码线条实验三'/f'{region}_{b}.png'))
            row=[region,b]
            for i,a in enumerate((ref,damaged,old,new)):
                panel.paste(Image.fromarray(a[32:224,32:224]).resize((346,346),Image.Resampling.LANCZOS),(6+i*354,43+365*j))
                if i>=2:
                    delta=np.abs(a.astype('f')-ref)
                    parts=[float(delta[roi].mean()) for roi in (np.s_[154:162,87:95],np.s_[173:192,88:132],np.s_[100:126,132:185])] if region=='face' else []
                    row.append([line_score(a,ref,mask)[2],float(delta[mask].mean()),*parts])
            draw.text((8,387+365*j),f'{b} px',font=font,fill='#90d7ff')
            rows.append(row)
            print(row,flush=True)
            Image.fromarray(new).save(out/f'{region}_{b}.png')
        panel.save(out/(name+'.png'))
    (out/'results.json').write_text(json.dumps(dict(columns=['edge_f1','MAE','nose_MAE','mouth_MAE','eye_MAE'],rows=rows),indent=2))
    print(diagnostics())
if __name__=='__main__':
    main()
