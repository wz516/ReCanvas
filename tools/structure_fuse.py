from structure_generate import inputs,read,src,out,np,cv2,Image,json
R=np.s_[128:256,128:256]
def blur(g,s):
    return cv2.GaussianBlur(g,(0,0),s)
def gray(a):
    return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')
def fuse(d,b,candidates):
    # Signed multiscale band consensus. Do not move color boundaries or
    # invent objects on evidence from just one seed.
    init=gray(b)
    stack=np.stack([gray(c) for c in candidates])
    change=np.zeros_like(init)
    for lo,hi in [(0,1.35),(1.35,3.8)]:
        def band(z):
            return (blur(z,lo) if lo else z)-blur(z,hi)
        anchor=band(init)
        bands=np.stack([band(g) for g in stack])
        mid=.5*np.median(bands,axis=0)+.5*bands[0]
        agree=np.clip(1-np.std(bands,axis=0)/(abs(mid)+3),0,1)
        dot=blur(mid*anchor,2.4)
        corr=dot/np.sqrt((blur(mid**2,2.4)+1)*(blur(anchor**2,2.4)+1))
        support=np.clip(.25+.85*corr,0,1)
        gain=(.2+.8*agree)*support
        # If multiple seeds attenuate a weak unsupported contour, allow it
        # to fade. Limit amplification of fine detail without consensus.
        if not lo:
            gain*=np.where(abs(mid)>abs(anchor),.45,1.)
        residual=mid-anchor
        gain*=np.where(residual*anchor<0,.42,1)
        if lo:gain*=1.6
        change+=np.clip(residual,-16,16)*gain
    y,x=np.indices((128,128))
    fade=np.clip(np.minimum.reduce([x,y,127-x,127-y])/9,0,1).astype('f')
    f=b[R].astype('f')
    f+=change[R][:,:,None]*fade[:,:,None]
    target=cv2.resize(d[R].astype('f'),(8,8),interpolation=cv2.INTER_AREA)
    for _ in range(7):
        diff=target-cv2.resize(f,(8,8),interpolation=cv2.INTER_AREA)
        f=np.clip(f+fade[:,:,None]*cv2.resize(diff,(128,128),interpolation=cv2.INTER_CUBIC),0,255)
    res=d.copy()
    res[R]=f.round()
    return res

def run():
    for i in range(13):
        d,b=inputs(i)
        candidates=[read(out/f'{i}_{j}.png') for j in range(3)]
        res=fuse(d,b,candidates)
        Image.fromarray(res).save(out/f'{i}_fused.png')
if __name__=='__main__':run()
