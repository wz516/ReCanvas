"""512px Anime/Manga LaMa inference with native-coordinate compositing."""
from restore_i18n import tr
import cv2
import numpy as np
from PIL import Image
import config


def fill(engine, image, mask, progress=lambda p: None):
    from restore_engine import validate_mask
    mask = validate_mask(image, mask).copy()
    rgba = np.asarray(image.convert("RGBA"))
    mask &= rgba[:, :, 3] > 0
    if not mask.any():
        return image.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count > 257:
        raise ValueError(tr("选区碎片过多，最多支持256个区域。"))
    session = engine.session(config.resource_path("models/lama/lama-manga.onnx"))
    pixels = np.array(image)
    rgb = Image.alpha_composite(Image.new("RGBA",image.size,"white"),image.convert("RGBA")).convert("RGB")
    for label in range(1, count):
        x,y,w,h,_ = map(int,stats[label])
        side = max(512, int(max(w,h)*1.5))
        cw,ch = min(side,image.width), min(side,image.height)
        left = max(0,min(x+w//2-cw//2,image.width-cw))
        top = max(0,min(y+h//2-ch//2,image.height-ch))
        source = np.asarray(rgb.crop((left,top,left+cw,top+ch)))
        # Keep small regions at native resolution instead of stretching to 512.
        factor = min(1,512/max(cw,ch))
        rw,rh = max(1,round(cw*factor)),max(1,round(ch*factor))
        source = cv2.resize(source,(rw,rh),interpolation=cv2.INTER_AREA) if factor<1 else source
        holes = mask[top:top+ch,left:left+cw]
        holes = cv2.resize(holes.astype(np.float32),(rw,rh),interpolation=cv2.INTER_AREA)>0
        source = cv2.copyMakeBorder(source,0,512-rh,0,512-rw,cv2.BORDER_REFLECT_101)
        holes = np.pad(holes,((0,512-rh),(0,512-rw)))
        feeds = {"image": source.astype(np.float32).transpose(2,0,1)[None]/255,
                 "mask": holes.astype(np.float32)[None,None]}
        output = session.run(None,feeds)[0]
        if output.shape != (1,3,512,512) or not np.isfinite(output).all():
            raise ValueError(tr("LaMa模型返回无效结果；原图未修改。"))
        restored = np.clip(output[0].transpose(1,2,0)[:rh,:rw]*255,0,255).round().astype(np.uint8)
        if (rw,rh)!=(cw,ch):
            restored = cv2.resize(restored,(cw,ch),interpolation=cv2.INTER_CUBIC)
        selected = labels[top:top+ch,left:left+cw]==label
        pixels[top:top+ch,left:left+cw,:3][selected] = restored[selected]
        progress(label/(count-1))
    return Image.fromarray(pixels)
