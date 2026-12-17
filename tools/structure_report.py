from structure_fuse import *
from detail_bench import files,load,metrics,line_score
from PIL import ImageDraw,ImageFont
def evaluate(z,ref,m):
    core=cv2.erode(m.astype('uint8'),np.ones((17,17),np.uint8))>0
    def band(g):
        v=gray(g)
        return (v-blur(v,1.8))[core]
    corr=np.corrcoef(band(z),band(ref))[0,1]
    return metrics(z,ref,m)+[round(float(corr),5)]+line_score(z,ref,core)[:2]
def report():
    m=np.zeros((384,384),bool)
    m[R]=1
    scores=[]
    for i,name in enumerate(files):
        d,b=inputs(i)
        ref=load(name)
        sample=Image.fromarray(ref[R]).resize((8,8),Image.Resampling.BOX).resize((128,128),Image.Resampling.NEAREST)
        assert np.array_equal(sample,d[R]) and np.array_equal(d[~m],ref[~m])
        results=[b]+[read(out/f'{i}_{j}.png') for j in [0,1,2,'fused']]
        assert all(np.array_equal(z[~m],d[~m]) for z in results)
        scores.append([evaluate(z,ref,m) for z in results])
        for j,z in enumerate([ref,d]+results):
            Image.fromarray(z[108:276,108:276]).save(out/f'tile{i}_{j}.png')
    scores=np.array(scores)
    print(np.round(scores.mean(0),5))
    print(np.round(scores[:,-1,:5]-scores[:,0,:5],4))
    (out/'scores.json').write_text(json.dumps(dict(files=files,columns=['MAE','edgeF1','HF_MAE','HF_std_ratio','HF_corr','precision','recall'],methods=['last','36','46','52','fused'],values=scores.tolist(),means=scores.mean(0).tolist()),indent=2))
    gallery(scores)
def gallery(scores):
    labels=['原图','16 px 重码','上轮','生成 36%','生成 46%','生成 52%','本轮融合']
    html="""<!doctype html><html lang="zh"><meta charset=utf-8><title>结构引导 · 对照实验</title>
<style>body{background:#111820;color:#ddd;font:16px/1.6 system-ui;margin:3vw}header{position:sticky;top:0;background:#111820;padding:12px 0}nav,section{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;text-align:center}img{width:100%;display:block}small{color:#9ddfd4}button{padding:8px 14px;cursor:pointer;background:#254254;color:white;border:0;border-radius:6px}button.active{background:#098574}</style>
<h1>结构引导重建　·　13 张图</h1>只给模型看损伤图和上轮结果。中间 128 × 128 像素为重码，评分排除边界 8 像素。点击切换第四列生成强度。<header>
<button onclick="pick(3)">36%</button> <button onclick="pick(4)">46%</button> <button onclick="pick(5)">52%</button>
<nav><span>原图</span><span>16 px 重码</span><span>上轮</span><span id=choice>生成 46%</span><span>本轮融合</span></nav></header>"""
    for i,name in enumerate(files):
        v,w=scores[i,0],scores[i,-1]
        html+=f'<h3>{name}　<small>上轮 → 融合　线条 F1 ↑ {v[1]:.4f} → {w[1]:.4f}　高频相关 ↑ {v[4]:.4f} → {w[4]:.4f}　像素误差 ↓ {v[0]:.2f} → {w[0]:.2f}</small></h3><section>'
        for j in [0,1,2,4,6]:
            html+=f'<img data-col="{j}" data-id="{i}" src="tile{i}_{j}.png">'
        html+='</section>'
    html+='<script>function pick(j){document.querySelectorAll("section img:nth-child(4)").forEach(e=>e.src="tile"+e.dataset.id+"_"+j+".png");document.getElementById("choice").textContent="生成 "+[36,46,52][j-3]+"%";document.querySelectorAll("button").forEach((e,i)=>e.classList.toggle("active",i==j-3))}pick(4)</script></html>'
    (out/'index.html').write_text(html,encoding='utf8')
    for k,rows in enumerate([[0,1,2,3],[4,5,6,7],[8,9,10,11,12]]):
        panel=Image.new('RGB',(1200,44+240*len(rows)),'#111820')
        draw=ImageDraw.Draw(panel)
        for col,j in enumerate([0,1,2,4,6]):
            draw.text((120+col*240,22),labels[j],font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18),anchor='mm')
            for row,i in enumerate(rows):
                panel.paste(Image.open(out/f'tile{i}_{j}.png').resize((236,236)),(col*240+2,row*240+44))
        panel.save(out/f'panel{k}.png')
        panel.thumbnail((800,900))
        panel.save(out/f'small{k}.png')
if __name__=='__main__':report()
