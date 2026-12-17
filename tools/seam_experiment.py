"""Boundary experiment. Reference images used only for evaluation."""
from quality_experiment import *
from restore_engine import RestoreSettings

def continue_edges(seed, mask, width):
    # Trace a local tangent in intact artwork, sampling only the known side.
    h,w=mask.shape
    f=seed.astype(np.float32)
    accum=np.zeros_like(f)
    weights=np.zeros((h,w,1),np.float32)
    for turn in range(4):
        rgb,m,total,mass=[np.rot90(a,turn) for a in (f,mask,accum,weights)]
        yy,xx=np.where(m[1:] & ~m[:-1])
        if not len(xx):continue
        ok=(yy>=6)&(yy+width<len(m))
        yy,xx=yy[ok],xx[ok]
        if not len(xx):continue
        def sample(img,x,y):
            return cv2.remap(img,x.astype('f')[None],y.astype('f')[None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)[0]
        best=np.full(len(xx),np.inf)
        slope=np.zeros(len(xx),np.float32)
        for s in np.arange(-2,2.01,.125):
            cost=np.full(len(xx),s*s*5)
            for d in (1,2,4,6):
                for shift in (-1,0,1):
                    a=np.clip(xx+shift,0,len(m[0])-1)
                    cost+=np.abs(rgb[yy,a]-sample(rgb,a-s*d,yy-d)).mean(1)
                    cost+=m[yy-d,np.clip(np.rint(a-s*d).astype(int),0,len(m[0])-1)]*1000
            slope[cost<best]=s
            best=np.minimum(cost,best)
        for d in range(1,width+1):
            x=xx-slope*d
            k=np.clip(np.rint(x).astype(int),0,len(m[0])-1)
            safe=(~m[yy,k]) & m[yy+d,xx]
            color=sample(rgb,x,yy)
            weight=(1-(d-1)/width)**2/(1+best/350)*safe
            total[yy+d,xx]+=color*weight[:,None]
            mass[yy+d,xx]+=weight[:,None]
    target=accum/np.maximum(weights,1e-5)
    alpha=np.minimum(weights*1.08,.96)
    alpha*=mask[:,:,None]
    edge=(target-f)*alpha
    # Propagate the residual colour across the inner rim, retaining interior detail.
    dist=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    fixed=(dist==1)&(weights[:,:,0]>0)
    residual=edge.copy()
    for _ in range(80):
        residual=.994*cv2.blur(residual,(3,3))+.006*edge
        residual[fixed]=edge[fixed]
        residual[~mask]=0
    out=f+residual*.55+edge*.45
    return np.clip(out,0,255).round().astype('uint8')

def metric(a,ref,mask):
    diff=a.astype('f')-ref.astype('f')
    band=mask & (cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)<=8)
    cross=np.concatenate([np.diff(diff,axis=i)[np.diff(mask,axis=i)] for i in (0,1)])
    return np.round([np.abs(cross).mean(), np.abs(diff[band]).mean(),np.abs(diff[mask]).mean()],3).tolist()


def main():
    raw=root/'.verification/user-mosaic-20261028'
    out=root/'接缝实验'
    out.mkdir(exist_ok=True)
    engine=RestorationEngine()
    def read(path):
        return np.array(Image.open(path).convert('RGB'))[128:384,128:384]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    mask=np.zeros((256,256),bool)
    mask[64:192,64:192]=1
    large=cv2.dilate(mask.astype('uint8'),np.ones((9,9),np.uint8)).astype(bool)
    scores=[]
    for region,name in zip(('face','fabric','background'),('面部','衣服','背景')):
        panel=Image.new('RGB',(1500,1000),'#131925')
        draw=ImageDraw.Draw(panel)
        for i,title in enumerate(('原图','现版 · 精确选区','现版 · 外扩 4 px','方案 B · 精确选区','方案 B + 边缘延续')):
            draw.text((10+i*300,12),title,font=font,fill='white')
        for j,b in enumerate((4,8,16)):
            prefix=f'{region}_block{b}_'
            damaged=read(raw/(prefix+'input.png'))
            current=read(root/'质量对比'/(prefix+'hd.png'))
            wide=np.asarray(engine.automatic(Image.fromarray(damaged),RestoreSettings(mode='mosaic'),override_mask=large).image)
            prev=candidate(engine,damaged,current[64:192,64:192],'line')
            new=continue_edges(prev,mask,min(20,b+7))
            assert np.array_equal(new[~mask],damaged[~mask])
            ref=read(raw/(region+'_reference.png'))
            scores.append([metric(a,ref,mask) for a in (current,wide,prev,new)])
            for i,a in enumerate((ref,current,wide,prev,new)):
                panel.paste(Image.fromarray(a[32:224,32:224]).resize((292,292),Image.Resampling.LANCZOS),(4+i*300,48+318*j))
            draw.text((6,338+j*318),f'{b} px',font=font,fill='#9dccfa')
            Image.fromarray(new).save(out/(prefix+'edge.png'))
        panel.save(out/(name+'.png'))
    print(np.mean(scores,axis=0),diagnostics())
    print(np.round(np.array(scores)[:,:,0],2))
    (out/'metrics.json').write_text(json.dumps(dict(methods=['exact','padded','B','B+edge'],metrics=['cross_boundary_gradient_MAE','inner_8px_MAE','area_MAE'],rows=scores),indent=2))
if __name__=='__main__':
    main()
