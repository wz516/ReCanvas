"""Predict a sparse line map from the damaged image alone (no diffusion output)."""
from structure_generate import root,inputs,mask,roi,crop,Image,cv2,np,structure
dest=root/'观测约束实验'
dest.mkdir(exist_ok=True)
anime_ids=(0,1)

def predict(z):
    # Fit a continuous luminance field to the measured 8x8 grid, then sharpen
    # only coherent gradients. The exterior pixels remain fixed.
    gray=cv2.cvtColor(z,cv2.COLOR_RGB2GRAY).astype('f')
    area=cv2.INTER_AREA
    target=cv2.resize(gray[roi],(8,8),interpolation=area)
    field=gray.copy()
    def up(t):return cv2.resize(t,(128,128),interpolation=cv2.INTER_CUBIC)
    field[roi]=up(target)
    for _ in range(7):
        smooth=cv2.GaussianBlur(field,(0,0),2)
        dy,dx=np.gradient(smooth)
        hess=dx*dx*np.gradient(dx,axis=1)+dy*dy*np.gradient(dy,axis=0)+2*dx*dy*np.gradient(dx,axis=0)
        field[roi]-=(.36*np.tanh(hess/9)*np.minimum(10,np.hypot(dx,dy)))[roi]
        field[roi]+=.85*up(target-cv2.resize(field[roi],(8,8),interpolation=area))
        np.clip(field,0,255,out=field)
    ridge=cv2.Canny(cv2.GaussianBlur(field,(0,0),1.45).astype('uint8'),19,44,L2gradient=True)
    # Pair boundary segments by tangent continuity and verify against the field.
    lines=cv2.createLineSegmentDetector().detect(gray.astype('uint8'))[0]
    ends=[]
    for row in ([] if lines is None else lines):
        a,b=row.reshape(2,2)
        if np.linalg.norm(b-a)<11:continue
        def dist(p):return np.max(abs(p-127.5))-64
        if dist(a)<dist(b):a,b=b,a
        if dist(a)<9 or not -2<=dist(b)<=9:continue
        tangent=(b-a)/np.linalg.norm(b-a)
        if dist(b+12*tangent)>=dist(b)-4:continue
        ends.append((b,tangent))
    paired=np.zeros_like(gray)
    for j,(a,u) in enumerate(ends):
        for b,v in ends[j+1:]:
            length=np.linalg.norm(b-a)
            if length<40:continue
            direction=(b-a)/length
            if min(direction@u,-direction@v)<.987:continue
            normal=np.array([-direction[1],direction[0]],dtype='f')
            points=np.linspace(a,b,64,dtype='f')[7:-7]
            def along(s):
                p=points+s*normal
                return cv2.remap(field,p[:,0].copy(),p[:,1].copy(),cv2.INTER_LINEAR).ravel()
            if np.max(abs((a+b)*.5-127.5))>53:continue
            contrast=along(6)-along(-6)
            if max(np.mean(contrast>6),np.mean(contrast< -6))<.65:continue
            # Verify edge polarity in both intact neighborhoods; a tangential
            # segment or the mosaic border must not become a new contour.
            def sample(p):
                return cv2.getRectSubPix(gray,(3,3),tuple(p)).mean()
            def polarity(p):
                return sample(p+3*normal)-sample(p-3*normal)
            if polarity(a-6*u)*polarity(b-6*v)<60:continue
            cv2.line(paired,tuple(a.round().astype(int)),tuple(b.round().astype(int)),255,2)
    guide=np.maximum(ridge*.72,paired)
    guide[~mask]=0
    return guide.astype('uint8')

def guide_for(d,b,i):
    raw=predict(d[crop])
    independent=Image.fromarray(raw).resize((512,512),Image.Resampling.BICUBIC)
    independent.save(dest/f'{i}_line.png')
    orig=np.array(structure(b[crop]).convert('L'))
    prob=np.array(independent)
    # Uncertain extrapolations have less weight on photographs.
    factor=.78 if i in anime_ids else .53
    guide=np.maximum(orig,prob*factor)
    return Image.fromarray(guide.astype('uint8')).convert('RGB')
