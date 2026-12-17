from adaptive_trial import *
src=Image.open(json.loads((raw/'results.json').read_text(encoding='utf8'))['source']).convert('RGB')
records=[]
for j,(cx,cy) in enumerate([(1170,1540),(550,1120),(2650,1470),(3400,655),(1890,445)]):
    ref=np.array(src.crop((cx-256,cy-256,cx+256,cy+256)))
    for k,fn in enumerate([lines,jpeg_grid,lambda a:veil(a)[0]]):
        clean=fn(jpeg(ref) if k<2 else ref)
        a,t,_=degrade(ref,j,k)
        m=fn(a)
        records.append([j,k,int(clean.sum()),round(float(m[t].mean()),3),int((m&~t).sum())])
print(records)
(out/'holdout.json').write_text(json.dumps(records))
