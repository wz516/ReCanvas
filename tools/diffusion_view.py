"""Create a standalone local reader for the completed experiment."""
from diffusion_compare import *
import base64, io
images={}
for key,damaged,previous in inputs():
    ref=read(root/'.verification/user-mosaic-20261028'/(key.split('_')[0]+'_reference.png'))[128:384,128:384]
    images[key]=[]
    for a in (ref,damaged,previous,read(out/f'{key}_0.png'),read(out/f'{key}_1.png')):
        f=io.BytesIO()
        Image.fromarray(a).save(f,format='PNG')
        images[key].append('data:image/png;base64,'+base64.b64encode(f.getvalue()).decode())
html="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>重码修复对照</title><style>
body{color:#e8e8f2;background:#10131b;font:15px system-ui;max-width:740px;margin:auto;padding:20px}
h1{font-size:24px}p{color:#adb5c5}select,button{padding:9px 12px;background:#252c39;color:white;border-radius:8px;border:1px solid #454e61;font:inherit}
section{display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap;margin:14px 0}
main{position:relative;aspect-ratio:1;overflow:hidden;touch-action:none;cursor:ew-resize}
img{position:absolute;width:100%;user-select:none;pointer-events:none}i{position:absolute;width:2px;background:white;height:100%;box-shadow:0 0 4px #000}
input{width:100%;accent-color:#a2c5ff}button{cursor:pointer}
</style><h1>重度马赛克 · 局部还原对照</h1><p>拖动图片或滑块查看同一位置。左、右画面可分别切换。</p>
<section><select id=sample></select><button id=zoom>放大选区</button></section>
<section><select id=left></select><select id=right></select></section>
<main><img id=after><img id=before><i></i></main><input aria-label=对比位置 type=range value=50>
<p>每个选区为 128 × 128 像素。16 px 仅余 8 × 8 个平均色块，32 px 仅余 4 × 4 个。生成的线条不一定符合原图。</p>
<script>
const data=DATA, q=s=>document.querySelector(s), frame=q('main'), bar=q('input')
for(const key in data){let [part,b]=key.split('_');q('#sample').add(new Option(({face:'面部',fabric:'衣服',background:'背景'})[part]+' · '+b+' px',key))}
for(const id of ['#left','#right'])['原图','打码','上次自动修复','动漫扩散','扩散 + ControlNet'].forEach((v,i)=>q(id).add(new Option(v,i)))
q('#right').value=4
function update(){
 const list=data[q('#sample').value]
 q('#before').src=list[q('#left').value]
 q('#after').src=list[q('#right').value]
 split()
}
function split(){q('#before').style.clipPath='inset(0 '+(100-bar.value)+'% 0 0)';q('i').style.left=bar.value+'%'}
for(const s of document.querySelectorAll('select'))s.onchange=update
bar.oninput=split
function move(e){bar.value=100*(e.clientX-frame.getBoundingClientRect().left)/frame.clientWidth;split()}
frame.onpointerdown=e=>{frame.setPointerCapture(e.pointerId);move(e)}
frame.onpointermove=e=>{if(frame.hasPointerCapture(e.pointerId))move(e)}
let zoomed=false
q('#zoom').onclick=()=>{zoomed=!zoomed;for(const im of document.images){im.style.width=zoomed?'200%':'100%';im.style.left=im.style.top=zoomed?'-50%':'0'}q('#zoom').textContent=zoomed?'完整画面':'放大选区';q('#before').style.clipPath='';split()}
update()
</script></html>"""
html=html.replace("(100-bar.value)","(zoomed?75-bar.value/2:100-bar.value)")
(out/'滑动对比.html').write_text(html.replace('DATA',json.dumps(images)),encoding='utf8')
