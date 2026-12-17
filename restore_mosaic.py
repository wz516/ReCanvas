"""Estimate the pixelation lattice from selected edges, then conserve block colours."""
from restore_i18n import tr
import cv2
import numpy as np
from PIL import Image
import config


def lattice(rgb, selected):
    def edges(a, m):
        pairs = m[:, 1:] & m[:, :-1]
        diff = cv2.absdiff(a[:, 1:], a[:, :-1]).mean(2)
        return np.r_[0., (np.minimum(diff, 48) * pairs).sum(0)]

    if min(selected.shape) < 12:
        return None
    axes = [edges(rgb, selected), edges(rgb.transpose(1, 0, 2), selected.T)]
    if any(a.sum() < 50 for a in axes):
        return None
    best, grid = .32, None
    for b in range(3, min(64, min(selected.shape)//4)+1):
        phases, scores = [], []
        for a in axes:
            bins = np.bincount(np.arange(len(a)) % b, weights=a)
            offset = int(bins.argmax())
            lines = a[offset::b]
            if np.count_nonzero(lines > .08 * lines.max()) < 3:
                break
            phases.append(offset)
            scores.append((bins[offset]/a.sum()-1/b)/(1-1/b))
        # Prefer the fundamental grid over its smaller divisors.
        if len(scores)==2 and min(scores)>.22:
            score = np.mean(scores) + .015*np.log2(b)
            if score > best:
                best, grid = score, (b, *phases)
    return grid


def anime(engine, rgb):
    session = engine.session(config.resource_path("models/anime/animevideov3.onnx"))
    h,w = rgb.shape[:2]
    low = cv2.resize(rgb, ((w+1)//2,(h+1)//2), interpolation=cv2.INTER_AREA)
    lh,lw = low.shape[:2]
    result = np.empty((lh*2,lw*2,3), np.uint8)
    # 20 pixels of context exceed the convolution radius on each tile.
    for y in range(0,lh,216):
        for x in range(0,lw,216):
            a,b = max(0,y-20),max(0,x-20)
            tile = low[a:y+236,b:x+236]
            t,l = 20-y+a,20-x+b
            tile = cv2.copyMakeBorder(tile,t,256-t-len(tile),l,256-l-tile.shape[1],cv2.BORDER_REFLECT)
            tensor = tile.transpose(2,0,1)[None].astype(np.float32)/255
            pred = session.run(None,{session.get_inputs()[0].name:tensor})[0]
            if pred.shape != (1,3,1024,1024) or not np.isfinite(pred).all():
                raise ValueError(tr("动漫超分模型返回异常"))
            area = result[y*2:y*2+432,x*2:x*2+432]
            dh,dw = area.shape[:2]
            core = pred[0,:,80:80+2*dh,80:80+2*dw].transpose(1,2,0)
            area[:] = np.clip(cv2.resize(core,(dw,dh),interpolation=cv2.INTER_AREA)*255,0,255).round()
    return result[:h,:w]


def rebuild(engine, rgb, prediction, selected, hd):
    grid = lattice(rgb, selected)
    base = prediction.copy()
    base[~selected] = rgb[~selected]
    if grid:
        size,x,y = grid
        h,w = selected.shape
        rows,cols = (h-y)//size,(w-x)//size
        region = np.s_[y:y+rows*size,x:x+cols*size]
        def cells(a):
            return a[region].reshape(rows,size,cols,size,-1)
        target = cells(rgb).mean((1,3),dtype=np.float32)
        valid = cells(selected).all((1,3))
        smooth = cv2.resize(target,(cols*size,rows*size),interpolation=cv2.INTER_CUBIC)
        valid_pixels = valid.repeat(size,0).repeat(size,1)
        base[region] = np.where(valid_pixels, .5*base[region]+.5*smooth,base[region]).round()
    def conserve(values):
        patch = values[region].astype(np.float32)
        # Interpolate the correction field to avoid reintroducing square seams.
        for _ in range(4):
            error = (target-patch.reshape(rows,size,cols,size,3).mean((1,3)))*valid
            field = cv2.resize(error,(cols*size,rows*size),interpolation=cv2.INTER_CUBIC)
            patch = np.clip(patch+field*valid_pixels,0,255)
        values[region] = patch.round()
    if grid:
        conserve(base)
    if hd:
        detail = anime(engine,base)
        base = cv2.addWeighted(base,.46,detail,.54,0)
        if grid:
            conserve(base)
    return base, grid


def exact_grids(rgb):
    """Find dense rectangular arrays of identical-colour square cells in lossless artwork."""
    if min(rgb.shape[:2]) < 24:
        return []
    same = np.ones((rgb.shape[0]-1,rgb.shape[1]-1),bool)
    for c in range(3):
        a=rgb[:,:,c]
        pair=a[1:]==a[:-1]
        same &= pair[:,1:] & pair[:,:-1] & (a[:-1,1:]==a[:-1,:-1])
    _,_,stats,_=cv2.connectedComponentsWithStats(same.astype(np.uint8),8)
    x,y,w,h,area=stats[1:].T
    good=(w==h)&(w>=2)&(w<=63)&(area==w*h)
    if good.sum()>150000:
        return []
    groups={}
    for i in np.flatnonzero(good):
        size=int(w[i])+1
        u,v=int(x[i]),int(y[i])
        groups.setdefault((size,u%size,v%size),set()).add((u,v))
    found=[]
    for (size,_,_),points in groups.items():
        while len(points)>=36:
            stack=[points.pop()]
            cells=[]
            while stack:
                u,v=stack.pop()
                cells.append((u,v))
                for p in ((u-size,v),(u+size,v),(u,v-size),(u,v+size)):
                    if p in points:
                        points.remove(p)
                        stack.append(p)
            if len(cells)<36:
                continue
            xs,ys=zip(*cells)
            l,t,r,b=min(xs),min(ys),max(xs)+size,max(ys)+size
            if min(r-l,b-t)<6*size or len(cells)*size**2<.35*(r-l)*(b-t):
                continue
            blocks=rgb[t:b,l:r].reshape((b-t)//size,size,(r-l)//size,size,3)
            if not np.all(blocks==blocks[:,:1,:,:1]):
                continue
            colors=rgb[t:b:size,l:r:size].reshape(-1,3)
            if len(np.unique(colors,axis=0))>=24 and colors.std(0).max()>6:
                found.append((l,t,r,b))
    return found
