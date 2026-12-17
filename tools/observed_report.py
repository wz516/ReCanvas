"""Evaluate only after blind inference, with original references isolated here."""
from observed_fuse import dest,out,R,inputs,read,measure,combine,anime_ids,np,cv2,Image,json
from structure_report import evaluate,files,load,ImageDraw,ImageFont
methods=['last','old_direct','plain','observed','both','faithful','projection']
fields=['MAE','F1','texture_error','HF_strength','texture_corr','precision','recall','block_error']
def score(n=13):
    m=np.zeros((384,384),bool)
    m[R]=True
    rows=[]
    elapsed=[]
    traces=[]
    for i in range(n):
        d,_=inputs(i)
        ref=load(files[i])
        expected=Image.fromarray(ref[R]).resize((8,8),Image.Resampling.BOX).resize((128,128),Image.Resampling.NEAREST)
        assert np.array_equal(d[R],expected) and np.array_equal(d[~m],ref[~m])
        last=read(out/f'{i}_fused.png')
        old_direct=read(out/f'{i}_0.png')
        cases=[last,old_direct]+[read(dest/f'{i}_{k}.png') for k in methods[2:6]]
        cases.append(combine(d,last,last,last,i in anime_ids))
        assert all(np.array_equal(c[~m],d[~m]) for c in cases)
        scores=[evaluate(c,ref,m)+[round(float(abs(measure(c)-measure(d)).mean()),5)] for c in cases]
        rows.append(scores)
        for j,z in enumerate([ref,d]+cases):
            Image.fromarray(z[108:276,108:276]).save(dest/f'tile{i}_{j}.png')
        times=[]
        for k in methods[2:5]:
            rec=json.loads((dest/f'{i}_{k}.json').read_text())
            times.append(rec['seconds'])
            if k!='plain':
                t=np.array(rec['trace'])
                assert t.shape==(10,4) and (t[:,3]>0).all() and np.isfinite(t).all()
                traces.append(t)
        elapsed.append(times)
    z=np.array(rows)
    for tag,a in [('all',z),('anime',z[:2]),('photo',z[2:])]:
        if not len(a):continue
        print(tag,np.round(a.mean(0)[:,[0,1,2,4,7]],5))
    print('times',np.mean(elapsed,0),'step',np.mean(traces,0)[[0,-1],1])
    print('improved',((z[:,5]-z[:,0])*np.array([-1,1,-1,1,1,1,1,-1])>0).sum(0))
    if n==13:
        (dest/'scores.json').write_text(json.dumps(dict(files=files,methods=methods,columns=fields,values=rows,means=z.mean(0).tolist(),times=elapsed),indent=2))
        gallery(z)
def gallery(z):
    labels=['原图','16 px 重码','上轮融合','旧模型直出','分流直出','逐步约束','约束＋线稿','本轮融合','仅校正均值']
    html="""<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1">
<title>重码重建实验 · 逐步观测约束</title>
<style>body{background:#10161d;color:#e4ebf3;margin:3%;font:16px/1.6 system-ui}p,small{color:#aab9c9}header{background:#10161df5;padding:12px 0;position:sticky;top:0}nav,section{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));text-align:center;gap:6px}img{width:100%;display:block}button,select{margin:4px 5px;padding:8px;background:#243542;color:#e4ebf3;border:1px solid #45606e;border-radius:6px}h3{margin-bottom:6px}b{color:#74dfce}.scroll{overflow-x:auto}article{min-width:680px}</style>
<h1>16 px 重码 · 逐步观测约束</h1><p>固定 128 × 128 选区，向内缩 8 像素评分。所有直出版本都含最终色块校正。动漫保留原去噪模型，照片切换至通用 SD 1.5。独立线稿只使用受损输入。点击缩略图单独查看局部。</p>
<div class=scroll><article><header>第四列<select id=sel onchange="changeCol(this.value)">"""
    for k in [6,5,4,3,8,9]:
        html+=f'<option value="{k}">{(labels+["独立线稿"])[k]}</option>'
    html+='<nav><span>原图</span><span>重码</span><span>上轮融合</span><b id=caption>约束＋线稿</b><span>本轮融合</span></nav></header>'
    for i,name in enumerate(files):
        prev,new=z[i,0],z[i,5]
        label='动漫' if i in anime_ids else '照片'
        html+=f'<h3>{i+1:02}　{label} · {name}</h3><small>上轮 → 本轮　线条 F1 ↑ {prev[1]:.4f} → {new[1]:.4f}　纹理相关 ↑ {prev[4]:.4f} → {new[4]:.4f}　像素误差 ↓ {prev[0]:.2f} → {new[0]:.2f}</small><section>'
        Image.open(dest/f'{i}_line.png').crop((88,88,424,424)).resize((168,168)).save(dest/f'tile{i}_9.png')
        for j in [0,1,2,6,7]:
            html+=f'<a href="tile{i}_{j}.png" data-id="{i}"><img src="tile{i}_{j}.png"></a>'
        html+='</section>'
    html+='''</article></div><script>function changeCol(k){let s=document.getElementById("sel");document.getElementById("caption").textContent=s.selectedOptions[0].text;
document.querySelectorAll("section a:nth-child(4)").forEach(a=>{a.href="tile"+a.dataset.id+"_"+k+".png";a.firstChild.src=a.href})}</script></html>'''
    summary='<details><summary>查看三组均值、方法和指标</summary><p>原图只在最后评分时读取。线条 F1 使用 2 像素容差。纹理相关衡量高频明暗起伏的位置是否一致。每块均值误差衡量输出与打码输入的一致程度，不代表细节准确。旧模型直出与分流直出使用相同生成强度和种子。仅校正均值从上轮融合出发，不引入本轮扩散内容。</p>'
    for title,group in [('全部 13 张',z),('动漫 2 张',z[:2]),('照片 11 张',z[2:])]:
        summary+=f'<h3>{title}</h3><table style="width:100%;text-align:right"><tr><th>方法</th><th>像素误差 ↓</th><th>线条 F1 ↑</th><th>纹理误差 ↓</th><th>纹理相关 ↑</th><th>每块均值误差 ↓</th></tr>'
        for label,values in zip(labels[2:],group.mean(0)):
            summary+='<tr><td>'+label+'</td>'+''.join(f'<td>{values[j]:.4f}</td>' for j in (0,1,2,4,7))+'</tr>'
        summary+='</table>'
    html=html.replace('<div class=scroll>',summary+'</details><div class=scroll>')
    (dest/'index.html').write_text(html,encoding='utf8')
    for k,rows in enumerate([[0,1,2,3],[4,5,6,7],[8,9,10,11,12]]):
        canvas=Image.new('RGB',(1200,48+240*len(rows)),'#10161d')
        draw=ImageDraw.Draw(canvas)
        for col,j in enumerate([0,1,2,6,7]):
            draw.text((120+240*col,24),labels[j],font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18),anchor='mm')
            for row,i in enumerate(rows):
                canvas.paste(Image.open(dest/f'tile{i}_{j}.png').resize((236,236)),(240*col+2,48+240*row))
        canvas.save(dest/f'panel{k}.png')
        canvas.thumbnail((700,780))
        canvas.save(dest/f'small{k}.png')
if __name__=='__main__':score()
