"""Select before scoring. Geometry is specific to these aligned anime crops."""
from geometry_trial import *
from heavy_lines import line_score
def select(key,damaged,init):
    raw=np.array([read(p) for p in sorted(out.glob(key+'_raw*.png'))])
    assert len(raw)==(6 if key.startswith('face') else 3)
    versions=np.array([cv2.resize(a,(256,256),interpolation=cv2.INTER_AREA) for a in raw]).astype('f')
    b=int(key.split('_')[1])
    def coarse(x):return cv2.resize(x[roi],(128//b,)*2,interpolation=cv2.INTER_AREA)
    errors=np.array([np.abs(coarse(v)-coarse(damaged.astype('f'))).mean() for v in versions])
    if not key.startswith('face'):
        idx=int(errors.argmin())
        candidate=compose(Image.fromarray(raw[idx]),init,damaged)
        return cv2.addWeighted(candidate,.45,init,.55,0),[idx]
    eye1,eye2,nose,mouth=geometry(init)
    yy,xx=np.indices(mask.shape)
    gray=np.array([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in versions])
    ink=np.array([cv2.GaussianBlur(v,(0,0),2.4)-v for v in gray]).clip(0)
    f=init.astype('f')
    picks=[]
    for kind,(x,y),w in [('eye',eye1,19),('eye',eye2,22),('nose',nose,3),('mouth',mouth,14)]:
        dx=xx-x
        if kind=='nose':
            distance=np.abs(dx-(yy-y)*.52)
            along=np.abs(yy-y)<=4
            thickness=1.45
        else:
            distance=np.abs(yy-y-(3 if kind=='eye' else 0)-3*(1-(dx/w)**2))
            along=np.abs(dx)<=w
            thickness=2.25 if kind=='eye' else 1.5
        zone=along & (distance<1.6*thickness) & mask
        extra=along & (distance>=1.6*thickness)&(distance<11)&mask
        confidence=ink[:,zone].mean(1)-1.5*ink[:,extra].mean(1)-errors*.2
        idx=int(confidence.argmax())
        picks.append(idx)
        # Reject unsupported strokes. Only dark line detail enters, no iris or skin repaint.
        consensus=(ink[:,zone].max(1)>10).sum()
        if consensus<3:continue
        envelope=np.exp(-.5*(distance/thickness)**2)*along*mask
        detail=.68*ink[idx]+.32*np.median(ink,axis=0)
        if kind=='mouth':
            # Keep only a single supported ridge along the closed-mouth curve.
            profile=np.max(detail*(distance<3),axis=0)
            profile=cv2.GaussianBlur(profile[None,:],(9,1),1.4)[0]
            detail=profile[None,:]*np.exp(-.5*(distance/.72)**2)
            detail*=np.clip((w-np.abs(dx))/3,0,1)
        if kind=='nose':
            detail*=.8 if key.endswith('_16') else .46
        existing=cv2.cvtColor(init,cv2.COLOR_RGB2GRAY).astype('f')
        dark=np.maximum(0,cv2.GaussianBlur(existing,(0,0),2.4)-existing)
        amount=np.clip(detail*1.65-dark,0,105)*envelope
        f-=amount[:,:,None]
    result=compose(Image.fromarray(np.clip(f,0,255).round().astype('uint8')),init,damaged)
    return result,picks

def main():
    rows=[]
    for key,damaged,init in inputs():
        new,picks=select(key,damaged,init)
        assert np.array_equal(new[~mask],damaged[~mask])
        Image.fromarray(new).save(out/(key+'_result.png'))
        region,b=key.split('_')
        ref=read(root/'.verification/user-mosaic-20261028'/(region+'_reference.png'))[128:384,128:384]
        prev=read(root/'低强度扩散对比'/(key+'_1.png'))
        if b=='16':
            panel=Image.new('RGB',(1520,706),'#111725')
            draw=ImageDraw.Draw(panel)
            font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
            for i,t in enumerate(['原图','重码','上次忠实重建','原 ControlNet','本次候选筛选']):
                draw.text((10+i*304,10),t,font=font,fill='white')
        row=[key,picks]
        y=42 if b=='16' else 373
        for i,a in enumerate((ref,damaged,init,prev,new)):
            panel.paste(Image.fromarray(a[35:221,35:221]).resize((296,296),Image.Resampling.LANCZOS),(4+i*304,y))
            if i>1:
                diff=abs(a.astype('f')-ref)
                parts=[round(float(diff[s].mean()),2) for s in (np.s_[154:162,87:95],np.s_[173:192,88:132],np.s_[100:126,132:185])] if region=='face' else []
                row.append([line_score(a,ref,mask)[2],round(float(diff[mask].mean()),2),*parts])
        draw.text((8,y+297),b+' px',font=font,fill='#91ddee')
        if b=='32':panel.save(out/(names[region]+'.png'))
        print(row)
        rows.append(row)
    (out/'results.json').write_text(json.dumps(dict(metrics=['F1','MAE','nose','mouth','eye'],rows=rows),indent=2))
if __name__=='__main__':main()
