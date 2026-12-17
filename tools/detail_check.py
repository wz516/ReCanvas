from detail_bench import files,source,Image,ImageOps,np,veil,relight,out,json,haze
from adaptive_trial import raw

def check():
    original=Image.open(json.loads((raw/'results.json').read_text(encoding='utf8'))['source']).convert('RGB')
    records=[]
    for i,name in enumerate(files+['previous']):
        im=original if name=='previous' else Image.open(source/name).convert('RGB')
        for j,(x,y) in enumerate([(0,0),(1,0),(.5,.5),(0,1),(1,1)]):
            sz=min(im.size)*.63
            px,py=(im.width-sz)*x,(im.height-sz)*y
            clean=np.array(im.crop((px,py,px+sz,py+sz)).resize((384,384),Image.Resampling.LANCZOS))
            damaged,t=haze(clean,13+5*i+j)
            rec=[name,j]
            for v in [clean,damaged]:
                old=veil(v)[0]
                new,result,status=relight(v)
                assert np.array_equal(v[~new],result[~new])
                rec.append([[int(m.sum()),round(float(m[t].mean()),3),int((m&~t).sum())] for m in [old,new]])
            records.append(rec)
    (out/'checks.json').write_text(json.dumps(records,indent=1))
    for k in (2,3):
        a=np.array([r[k] for r in records])
        print((a[:,:,0]>0).sum(0),(a[:,:,1]>.5).sum(0),a[:,:,1].mean(0))
    print([(r[0],r[1]) for r in records if r[2][0][0]])
    test=np.array(original.crop((294,864,806,1376)))
    m,before,_=veil(test)
    n,after,status=relight(test)
    print('previous',m.sum(),n.sum(),status)
    Image.fromarray(np.hstack([v[60:210,30:180] for v in [test,before,after]])).resize((900,300)).save(out/'highlight.png')
if __name__=='__main__':check()
