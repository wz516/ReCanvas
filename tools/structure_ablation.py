from structure_report import *
m=np.zeros((384,384),bool)
m[R]=1
rows=[]
for i,name in enumerate(files):
    d,b=inputs(i)
    z=fuse(d,b,[b,b,b])
    rows.append(evaluate(z,load(name),m))
print('Projection only',np.mean(rows,0))
(out/'ablation.json').write_text(json.dumps(rows))
