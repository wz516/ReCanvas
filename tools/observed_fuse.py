"""Blind fusion of the previous pass and two observed diffusion passes."""
from observed_lines import dest,inputs,np,cv2,Image,anime_ids
from structure_generate import out,read
from structure_fuse import R,gray,blur
import json

def measure(a):
    return cv2.resize(a[R].astype('f'),(8,8),interpolation=cv2.INTER_AREA)

def combine(d,last,obs,sketch,illustration):
    # Suppress inconsistent hallucinations, especially where a new line appears
    # only with line guidance. Keep the original chroma.
    y,x=np.indices((128,128))
    fade=np.clip(np.minimum.reduce([x,y,127-x,127-y])/7,0,1).astype('f')
    p=last[R].astype('f')
    anchor=gray(last)
    a,b=gray(obs),gray(sketch)
    field=np.zeros_like(anchor)
    for lo,hi in [(0,1.6),(1.6,4.5),(4.5,10)]:
        def band(g):return (blur(g,lo) if lo else g)-blur(g,hi)
        base,one,two=[band(g) for g in (anchor,a,b)]
        mid=one*.43+two*.57
        agreement=np.exp(-blur(abs(one-two),2)/(3+blur(abs(mid),2)))
        support=blur(mid*base,3)/np.sqrt((1+blur(mid**2,3))*(1+blur(base**2,3)))
        gain=agreement*np.clip(.27+.68*support,0,.92)
        if lo==0:
            gain*=np.where(abs(mid)>abs(base),.4,.75)
        elif lo<4:
            gain*=np.where(abs(mid)>abs(base),1.65,.62)
        if lo>4:
            gain*=.38
        if illustration:
            gain*=.82
        field+=np.clip(mid-base,-18,18)*gain
    p+=field[R][:,:,None]*fade[:,:,None]
    # The same color projection for both domains.
    target=measure(d)
    for _ in range(14):
        err=target-cv2.resize(p,(8,8),interpolation=cv2.INTER_AREA)
        p=np.clip(p+fade[:,:,None]*cv2.resize(err,(128,128),interpolation=cv2.INTER_CUBIC),0,255)
    z=last.copy()
    z[R]=np.rint(p)
    return z

def run():
    for i in range(13):
        d,_=inputs(i)
        last=read(out/f'{i}_fused.png')
        obs,guide=[read(dest/f'{i}_{k}.png') for k in ('observed','both')]
        result=combine(d,last,obs,guide,i in anime_ids)
        Image.fromarray(result).save(dest/f'{i}_faithful.png')
if __name__=='__main__':run()
