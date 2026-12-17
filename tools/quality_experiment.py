import sys, json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import numpy as np, cv2, config
from PIL import Image,ImageDraw,ImageFont
from restore_engine import RestorationEngine
from restore_runtime import diagnostics
from restore_mosaic import lattice

def upscale4(engine, low):
    session = engine.session(config.resource_path("models/anime/animevideov3.onnx"))
    lh,lw = low.shape[:2]
    result = np.empty((lh*4,lw*4,3), np.uint8)
    # 20 pixels of context exceed the convolution radius on each tile.
    for y in range(0,lh,216):
        for x in range(0,lw,216):
            a,b = max(0,y-20),max(0,x-20)
            tile = low[a:y+236,b:x+236]
            t,l = 20-y+a,20-x+b
            tile = cv2.copyMakeBorder(tile,t,256-t-len(tile),l,256-l-tile.shape[1],cv2.BORDER_REFLECT)
            tensor = tile.transpose(2,0,1)[None].astype(np.float32)/255
            pred = session.run(None,{session.get_inputs()[0].name:tensor})[0]
            if pred.shape != (1,3,1024,1024) or not np.isfinite(pred).all():
                raise ValueError("动漫超分模型返回异常")
            area = result[y*4:y*4+864,x*4:x*4+864]
            dh,dw = area.shape[:2]
            core = pred[0,:,80:80+dh,80:80+dw].transpose(1,2,0)
            area[:] = np.clip(core*255,0,255).round()
    return result


def candidate(engine, damaged, previous, method):
    # Fixed benchmark geometry only. Neither reference nor block size is supplied.
    inside=np.s_[64:192,64:192]
    cells=damaged[inside]
    b,x,y=lattice(cells,np.ones(cells.shape[:2],bool))
    assert x==y==0 and 128%b==0
    seed=damaged.copy()
    seed[inside]=previous
    for factor in ([3] if method=="texture" else [4,2]):
        low=cv2.resize(seed,(256//factor,)*2,interpolation=cv2.INTER_AREA)
        sr=(np.asarray(engine.enhance(Image.fromarray(low),4,1)) if method=="texture" else upscale4(engine,low))
        seed[inside]=cv2.resize(sr,(256,256),interpolation=cv2.INTER_AREA)[inside]
    weight=.82 if method=="texture" else .74
    value=seed[inside].astype("f")*weight+previous*(1-weight)
    for _ in range(3):
        diff=cv2.resize(cells.astype("f")-value,(128//b,)*2,interpolation=cv2.INTER_AREA)
        value=np.clip(value+cv2.resize(diff,(128,128),interpolation=cv2.INTER_CUBIC),0,255)
    seed[inside]=value.round()
    return seed


if __name__=="__main__":
    old=root/"质量对比"
    raw=root/".verification/user-mosaic-20261028"
    out=root/"重建实验"
    out.mkdir(exist_ok=True)
    engine=RestorationEngine()
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",20)
    scores=[]
    def read(path):
        return np.array(Image.open(path).convert("RGB"))[128:384,128:384]
    for region,name in zip(("face","fabric","background"),("面部","衣服","背景")):
        panel=Image.new("RGB",(1320,1050),"#111827")
        draw=ImageDraw.Draw(panel)
        for i,title in enumerate(("原图","现版高清","A   纹理重建","B   线条重建")):
            draw.text((15+328*i,10),title,font=font,fill="white")
        for j,b in enumerate((4,8,16)):
            prefix=f"{region}_block{b}_"
            damaged=read(raw/(prefix+"input.png"))
            current=read(old/(prefix+"hd.png"))
            versions=[candidate(engine,damaged,current[64:192,64:192],m) for m in ("texture","line")]
            ref=read(raw/(region+"_reference.png"))
            row=[]
            for i,a in enumerate([ref,current]+versions):
                tile=Image.fromarray(a[46:210,46:210]).resize((320,320),Image.Resampling.LANCZOS)
                panel.paste(tile,(8+i*328,46+j*334))
                if i>0:
                    delta=(a.astype(float)-ref)[64:192,64:192]
                    row.append(round(float(10*np.log10(255**2/np.mean(delta**2))),3))
                if i>1:
                    mask=np.ones((256,256),bool)
                    mask[64:192,64:192]=False
                    assert np.array_equal(a[mask],damaged[mask])
            scores.append(row)
            draw.rectangle((8,46+j*334,75,75+j*334),fill="#111827")
            draw.text((12,47+j*334),f"{b} px",font=font,fill="#a3daff")
        panel.save(out/(name+".png"))
    print(scores,np.mean(scores,axis=0),diagnostics())
    (out/"scores.json").write_text(json.dumps(dict(psnr=scores,runtime=diagnostics()),indent=2),encoding="utf8")
