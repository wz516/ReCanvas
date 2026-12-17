"""Public astronaut sample, no portrait prior. Compare bicubic with contextual SR."""
from diffusion_compare import *
from restore_engine import RestorationEngine
from restore_runtime import diagnostics
from heavy_lines import line_score
engine=RestorationEngine()
out=root/'几何约束实验'
src=read(assets/'astronaut.png')
panel=Image.new('RGB',(1200,1280),'#111827')
draw=ImageDraw.Draw(panel)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
for i,t in enumerate(['原图','打码','双三次插值','通用超分 + 颜色约束']):
    draw.text((10+i*300,6),t,font=font,fill='white')
rows=[]
for j,(name,cx,cy,b) in enumerate([('face',224,120,16),('face',224,120,32),('suit',164,380,16),('suit',164,380,32)]):
    padded=cv2.copyMakeBorder(src,128,128,128,128,cv2.BORDER_REFLECT)
    ref=padded[cy:cy+256,cx:cx+256].copy()
    damaged=ref.copy()
    small=Image.fromarray(ref[roi]).resize((128//b,)*2,Image.Resampling.BOX)
    damaged[roi]=np.array(small.resize((128,128),Image.Resampling.NEAREST))
    coarse=cv2.resize(damaged,(256//b,)*2,interpolation=cv2.INTER_AREA)
    base=damaged.copy()
    base[roi]=cv2.resize(coarse,(256,256),interpolation=cv2.INTER_CUBIC)[roi]
    sr=engine.enhance(Image.fromarray(coarse),4,1)
    sr=engine.enhance(sr,4,1)
    new=compose(sr,base,damaged)
    assert np.array_equal(new[~mask],ref[~mask])
    row=[name,b]
    for i,a in enumerate([ref,damaged,base,new]):
        panel.paste(Image.fromarray(a[39:217,39:217]).resize((290,290),Image.Resampling.LANCZOS),(5+i*300,35+310*j))
        if i>=2:row.append([round(float(abs(a[mask].astype('f')-ref[mask]).mean()),2),line_score(a,ref,mask)[2]])
    draw.text((10,325+310*j),str(b)+' px',font=font,fill='#91deff')
    rows.append(row)
print(rows,diagnostics())
panel.save(out/'照片.png')
(out/'photo.json').write_text(json.dumps(rows))
