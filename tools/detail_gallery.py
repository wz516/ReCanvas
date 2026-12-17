from detail_bench import files,load,Image,out,json,ImageDraw,ImageFont
records=json.loads((out/'scores.json').read_text())
html="""<!doctype html><html lang="zh"><meta charset=utf-8><title>跨图修复对比</title>
<style>body{font:16px/1.65 system-ui;background:#121820;color:#dee6ef;margin:3%}header{position:sticky;top:0;background:#121820;z-index:2;padding:12px 0}button{padding:9px 16px;background:#26354a;color:white;border:0;cursor:pointer;border-radius:6px;margin-right:8px}button.active{background:#13746a}section,nav{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;text-align:center}img{width:100%}small{color:#90e2d3}h3{margin-bottom:6px}article{margin-bottom:32px}</style>
<h1>跨图修复对比</h1>13 张图 · 马赛克使用已知选区，内缩 8 像素评分 · 高亮自动定位 · 点击图片看完整裁剪
<header><button onclick="pick(0)">8 px 马赛克</button><button onclick="pick(1)">16 px 马赛克</button><button onclick="pick(2)">高亮模糊</button>
<nav><span>原图</span><span>模拟损伤</span><span>上轮方案</span><span>本轮方案</span></nav></header>"""
for b in ['8','16','light']:
    html+='<main>'
    panel=Image.new('RGB',(992,44+248*4),'#121820')
    draw=ImageDraw.Draw(panel)
    for j,title in enumerate(['原图','模拟损伤','上轮方案','本轮方案']):
        draw.text((124+j*248,21),title,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19),anchor='mm')
    for i,name in enumerate(files):
        rec=records[i]
        keys=['hazy','before','after'] if b=='light' else [b+'_'+key for key in ('input','base','final')]
        im=Image.fromarray(load(name))
        im.save(out/f'{i}_ref.png')
        if b=='light':
            label='检出覆盖率 '+str(rec['coverage'][1])+' · 区域平均绝对误差 '+str(rec['errors'][1])+' → '+str(rec['errors'][2])
        else:
            old,new,_=rec[b]
            label=f'线条 F1 ↑ {old[1]} → {new[1]}　高频误差 ↓ {old[2]} → {new[2]}　像素误差 ↓ {old[0]} → {new[0]}'
        html+=f'<article><h3>{name}　<small>{label}</small></h3><section>'
        rows=[1,2,3,5] if b!='light' else [0,3,4,8]
        for j,key in enumerate(['ref']+keys):
            path=f'{i}_{key}.png'
            cut=62 if b=='light' else 104
            tile=Image.open(out/path).crop((cut,cut,384-cut,384-cut))
            tile.save(out/('crop_'+path))
            html+=f'<a href="{path}"><img loading=lazy src="crop_{path}"></a>'
            if i in rows:panel.paste(tile.resize((244,244)),(2+248*j,44+248*rows.index(i)))
        html+='</section></article>'
    panel.save(out/f'panel_{b}.png')
    panel.thumbnail((560,600))
    panel.save(out/f'small_{b}.png')
    html+='</main>'
html+='<h3>上次插画中的正常亮面 · 原图 / 上轮 / 本轮</h3><img style="max-width:900px" src="highlight.png"><script>function pick(n){document.querySelectorAll("main").forEach((e,i)=>e.hidden=i!==n);document.querySelectorAll("button").forEach((e,i)=>e.classList.toggle("active",i===n));scrollTo(0,0)}pick(0)</script></html>'
(out/'index.html').write_text(html,encoding='utf8')
