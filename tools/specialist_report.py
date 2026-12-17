from observed_report import *
base=dest
dest=dest.parent/'\u4e13\u7528\u53bb\u7801\u5bf9\u6bd4'
names=['dm9','dmvideo','lada12']
def items(i):
 d,_=inputs(i)
 return [load(files[i]),d,read(base/f'{i}_faithful.png')]+[read(dest/f'{i}_{k}_256.png') for k in names]
scales=(192,256,320,384)
def project(y,d):
    x=y[R].astype('f')
    target=measure(d)
    for _ in range(9):
        e=target-cv2.resize(x,(8,8),interpolation=cv2.INTER_AREA)
        x=np.clip(x+cv2.resize(e,(128,128),interpolation=cv2.INTER_CUBIC),0,255)
    a=d.copy()
    a[R]=x.round()
    return a
def versions(i,d,name):
    a=[read(dest/f'{i}_{name}_{s}.png') for s in scales]
    return a+[project(t,d) for t in a]+[project(np.mean(a,axis=0),d)]
def hybrid(i,d,boost=1):
    def get(name,s):return read(dest/f'{i}_{name}_{s}.png').astype('f')
    l=np.mean([get('lada12',s) for s in scales],0)
    b=get('dmvideo',256)
    # Preserve Lada's broad shading. Add luminance bands from BVDNet
    # most strongly at edges supported by multiple views.
    def blur(g,s):return cv2.GaussianBlur(g,(0,0),s)
    g=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)
    t=cv2.cvtColor(l,cv2.COLOR_RGB2GRAY)
    band=blur(g,1.1)-blur(g,4)
    anchor=t-blur(t,4)
    dot=blur(band*anchor,3)/np.sqrt((blur(band**2,3)+1)*(blur(anchor**2,3)+1))
    gain=np.clip(.52+.65*dot,0,1.1)
    y=.77*l+.23*b
    enhance=gain*(.68*band+.37*(g-blur(g,1.1)))+.44*anchor
    y+=boost*enhance[:,:,None]
    return project(y,d)

labels=['原图','16px 重码','上轮融合','ResNet-9','BVDNet','Lada','双模型融合','校正 ResNet','校正 BVDNet','校正 Lada','多尺度 Lada']
def main():
    m=np.zeros((384,384),bool);m[R]=1
    rows=[]; tests=[]
    for i in range(13):
        ref,d,prev,*direct=items(i)
        assert np.array_equal(d[R],Image.fromarray(ref[R]).resize((8,8),Image.Resampling.BOX).resize((128,128),Image.Resampling.NEAREST))
        candidates=[versions(i,d,name) for name in names]
        group=[ref,d,prev]+direct+[hybrid(i,d)]+[v[5] for v in candidates]+[candidates[-1][-1]]
        assert all(np.array_equal(img[~m],ref[~m]) for img in group)
        for j,img in enumerate(group):
            Image.fromarray(img[108:276,108:276]).save(dest/f'crop{i}_{j}.png')
        Image.fromarray(group[6]).save(dest/f'{i}_hybrid.png')
        rows.append([evaluate(img,ref,m) for img in group])
        tests.append([[evaluate(z,ref,m) for z in v] for v in candidates])
    z=np.array(rows)
    print(z.mean(0).round(4))
    print('delta',np.round(z[:,6,:2]-z[:,2,:2],3))
    (dest/'scores.json').write_text(json.dumps(dict(images=files,columns=labels,metrics=['MAE','F1','textureMAE','textureStdRatio','textureCorr','precision','recall'],values=rows,means=z.mean(0).tolist(),scaleTest=dict(models=names,order=['raw192','raw256','raw320','raw384','project192','project256','project320','project384','projectMean'],scores=tests)),indent=2,ensure_ascii=False),encoding='utf8')
    for k,ids in enumerate([(0,1,2,3),(4,5,6,7),(8,9,10,11,12)]):
        panel=Image.new('RGB',(7*204,48+len(ids)*204),'#101821')
        draw=ImageDraw.Draw(panel)
        for col,name in enumerate(labels[:7]):
            draw.text((102+204*col,23),name,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18),anchor='mm')
            for row,i in enumerate(ids):
                panel.paste(Image.open(dest/f'crop{i}_{col}.png').resize((200,200)),(2+204*col,48+204*row))
        panel.save(dest/f'panel{k}.png')
        panel.thumbnail((880,720))
        panel.save(dest/f'small{k}.png')
    html="""<!doctype html><html lang="zh"><meta charset=utf-8><meta name="viewport" content="width=device-width, initial-scale=1"><title>重码 · 专用模型实测</title>
<style>body{margin:auto;padding:22px;max-width:1350px;font:16px/1.6 system-ui;background:#101821;color:#e4ebf0}h1{font-size:26px}header{background:#101821f9;position:sticky;top:0;padding:10px 0}select,button{background:#26394b;color:white;border:1px solid #507089;padding:9px 12px;border-radius:8px;margin:3px;cursor:pointer}button:active{background:#007967}section{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}img{display:block;width:100%;margin:6px 0}figure{margin:0;text-align:center}small,p{color:#b2c8d8}b{color:#72e2c5}table{width:100%;text-align:right;font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}td{border-top:1px solid #26394b}a{color:#72e2c5}nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}nav button{padding:4px}nav button.current{border-color:#72e2c5}</style>
<h1>重马赛克　/　专用模型实测</h1>
<header><button onclick="step(-1)">← 上一张</button><select id="imageSel" onchange="render()"></select><button onclick="step(1)">下一张 →</button>
右侧模型<select id="method" onchange="render()"></select><button id="hold">按住看原图</button></header>
<section><figure>原图<img id="ref"></figure><figure>上一轮融合<img id="old"></figure><figure><b id="label"></b><img id="new"></figure></section>
<p id="score"></p><nav></nav>
<p>点击任一缩略图切换右侧。左右方向键切换样本，按住空格将右图切换至原图。中央 128 × 128 像素为处理范围，周边 20 像素留作参照。</p>
<h2>13 张图的平均值</h2>
<table><tr><th>方法</th><th>像素误差 ↓</th><th>线条 F1 ↑</th><th>纹理误差 ↓</th><th>纹理相关 ↑</th></tr>"""
    for j in range(2,len(labels)):
        html+='<tr><td>'+labels[j]+'</td>'+''.join(f'<td>{z[:,j,k].mean():.4f}</td>' for k in [0,1,2,4])+'</tr>'
    html+='''</table><p>对照使用相同的 16 像素色块和已知选区，评分排除最外 8 像素。ResNet 输入缩至 128，BVDNet 重复同一帧，Lada 采用单帧传播。三者直出均裁取 256 像素上下文。校正版再约束色块均值，多尺度 Lada 平均四种裁剪的输出。双模型融合使用四种尺度的 Lada 和 256 裁剪的 BVDNet，并按局部一致性叠加细节，再校正色块均值。算法参数在本组比较过，结果不代表其他图片。</p>
<a href="scores.json">逐图数据与四种裁剪尺寸</a>
<script>const [images,names,values]='''+json.dumps([files,labels,rows],ensure_ascii=False)+''';
const el=id=>document.getElementById(id),sel=el('imageSel'),meth=el('method');
images.forEach((x,i)=>sel.add(new Option((i+1)+' / 13  '+x,i)));
names.forEach((x,j)=>meth.add(new Option(x,j)));meth.value=6;
const file=j=>'crop'+sel.value+'_'+j+'.png';
function render(){let i=+sel.value,j=+meth.value;el('ref').src=file(0);el('old').src=file(2);el('new').src=file(j);el('label').textContent=names[j];
el('score').textContent=['像素误差 ↓','线条 F1 ↑','纹理误差 ↓','','纹理相关 ↑'].map((x,k)=>x?x+'　'+values[i][2][k].toFixed(3)+' → '+values[i][j][k].toFixed(3):'').join('　');
let nav=document.querySelector('nav');nav.replaceChildren();names.forEach((name,k)=>{if(!k)return;let b=document.createElement('button');b.innerHTML=name+'<img src="'+file(k)+'">';if(k===j)b.className='current';b.onclick=()=>{meth.value=k;render()};nav.append(b)})}
function step(n){sel.value=(+sel.value+n+13)%13;render()}
function toggle(on){let j=on?0:+meth.value;el('new').src=file(j);el('label').textContent=names[j]}
el('hold').onpointerdown=()=>toggle(true);window.onpointerup=window.onpointercancel=window.onblur=()=>toggle(false);
window.onkeydown=e=>{if(e.target.tagName==='SELECT')return;if(e.code==='Space'){e.preventDefault();toggle(true)}if(e.key==='ArrowLeft')step(-1);if(e.key==='ArrowRight')step(1)};
window.onkeyup=e=>{if(e.code==='Space')toggle(false)};render()</script></html>'''
    (dest/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':main()
