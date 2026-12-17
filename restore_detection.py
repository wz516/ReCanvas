"""Bounded small-target detection with native-coordinate mask unions.

Geometry candidates are rules, not calibrated model scores. Strict mode only
flags these for review. Dark artwork is never filled just for being dark.
"""
from restore_i18n import tr
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image


@dataclass
class DetectionResult:
    mask: np.ndarray
    review: np.ndarray
    local_passes: int
    rule_count: int


def bar_candidates(pixels):
    """Isolated, nearly solid thin rectangles; retain only very strong shapes."""
    height, width = pixels.shape[:2]
    dark = (pixels.max(axis=2) <= 40).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    candidates = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        short, long = min(w, h), max(w, h)
        if not (6 <= short <= max(6, min(width,height)*.05) and long >= 40 and 4 <= long/short <= 32):
            continue
        if area/(w*h) < .97 or area > width*height*.03:
            continue
        # Do not extrapolate an object cut off by the original page boundary.
        if x < 3 or y < 3 or x+w > width-3 or y+h > height-3:
            continue
        ring = dark[y-3:y+h+3, x-3:x+w+3].copy()
        ring[3:3+h,3:3+w] = 0
        if ring.sum()/((w+6)*(h+6)-w*h) > .08:
            continue
        patch = pixels[y-3:y+h+3,x-3:x+w+3].max(axis=2)
        ring_values = np.concatenate([patch[:3].ravel(),patch[-3:].ravel(),patch[3:-3,:3].ravel(),patch[3:-3,-3:].ravel()])
        if np.median(ring_values) < 100:
            continue
        candidates.append((x,y,x+w,y+h))
    return candidates


def local_windows(pixels, bars, limit=8):
    height, width = pixels.shape[:2]
    # Nearby dark mosaic cells are grouped into one proposal. Work at original
    # resolution so tiny regions are not erased by another global downsample.
    dark = (pixels.max(axis=2) <= 64).astype(np.uint8)
    joined = cv2.dilate(dark,np.ones((9,9),np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined,8)
    proposals = []
    for i in range(1,count):
        x,y,w,h,area = map(int,stats[i])
        if min(w,h)<10 or max(w,h)<20 or w*h>width*height*.18:
            continue
        proposals.append((x,y,x+w,y+h,area/(w*h)))
    proposals.sort(key=lambda b: (b[4], (b[2]-b[0])*(b[3]-b[1])),reverse=True)
    boxes = list(bars) + [p[:4] for p in proposals]
    windows = []
    for x1,y1,x2,y2 in boxes:
        side = min(768,max(256,4*max(x2-x1,y2-y1)))
        cw,ch=min(side,width),min(side,height)
        if cw==width and ch==height:
            continue
        x=max(0,min((x1+x2-cw)//2,width-cw))
        y=max(0,min((y1+y2-ch)//2,height-ch))
        box=(x,y,x+cw,y+ch)
        redundant=False
        for a,b,c,d in windows:
            intersection=max(0,min(c,box[2])-max(a,x))*max(0,min(d,box[3])-max(b,y))
            if intersection/min(cw*ch,(c-a)*(d-b))>.7:
                redundant=True
                break
        if not redundant:
            windows.append(box)
        if len(windows)>=limit:
            break
    return windows


def detect_regions(image, settings, detect, progress=lambda stage, value: None):
    from restore_engine import detection_masks, expand_mask
    rgba=image.convert("RGBA")
    pixels=np.asarray(Image.alpha_composite(Image.new("RGBA",image.size,"white"),rgba).convert("RGB"))
    progress(tr("整图检测"),0)
    active,review=detection_masks(image,detect(pixels),settings)
    if not settings.detail:
        return DetectionResult(active,review,0,0)
    bars=bar_candidates(pixels) if settings.mode=="bar" else []
    windows=local_windows(pixels,bars)
    for index,(x1,y1,x2,y2) in enumerate(windows):
        progress(tr("小区域复检 {}/{}", index+1, len(windows)),(index+1)/(len(windows)+1))
        detection=detect(pixels[y1:y2,x1:x2])
        # Ignore masks touching artificial crop edges, where context is missing.
        masks=detection["masks"].copy()
        for k in range(masks.shape[-1]):
            mask=masks[:,:,k]
            if ((x1>0 and mask[:,0].any()) or (y1>0 and mask[0].any()) or
                (x2<image.width and mask[:,-1].any()) or (y2<image.height and mask[-1].any())):
                masks[:,:,k]=False
        detection={**detection,"masks":masks}
        selected,pending=detection_masks(image.crop((x1,y1,x2,y2)),detection,settings)
        active[y1:y2,x1:x2] |= selected
        review[y1:y2,x1:x2] |= pending
    geometric=np.zeros_like(active)
    for x1,y1,x2,y2 in bars:
        geometric[y1:y2,x1:x2]=True
    if bars:
        geometric=expand_mask(geometric,2) & (np.asarray(rgba)[:,:,3]>0)
        if settings.confidence>=.95:
            review |= geometric
        else:
            active |= geometric
    if settings.mode=="mosaic":
        from restore_mosaic import exact_grids
        grids=exact_grids(pixels)
        visible=np.asarray(rgba)[:,:,3]>0
        for l,t,r,b in grids:
            region=np.s_[t:b,l:r]
            if settings.confidence>=.95 or review[region].any():
                review[region] |= visible[region]
                continue
            # Snap an overlapping, approximate neural box to exact cell boundaries.
            pad=min(96,min(r-l,b-t)//2)
            outer=np.s_[max(0,t-pad):b+pad,max(0,l-pad):r+pad]
            surrounding=active[outer]
            if active[region].mean()>.7 and not any(edge.any() for edge in
                    (surrounding[0],surrounding[-1],surrounding[:,0],surrounding[:,-1])):
                _, components = cv2.connectedComponents(surrounding.astype(np.uint8))
                overlap=components[t-max(0,t-pad):b-max(0,t-pad),l-max(0,l-pad):r-max(0,l-pad)]
                touching=np.unique(overlap)
                surrounding[np.isin(components,touching[touching>0])]=False
            active[region] |= visible[region]
        return DetectionResult(active,review & ~active,len(windows),len(grids))
    return DetectionResult(active,review & ~active,len(windows),len(bars))
