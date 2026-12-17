"""General illustration restoration; builds on Aletheia-Lens (GPL-3.0).

All masks use original-image coordinates. Unselected pixels and alpha are
preserved during local repair. Neural fills are estimates, not recovered data.
"""
from restore_i18n import tr
from pathlib import Path
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import config

MAX_PIXELS = 16_000_000


@dataclass(frozen=True)
class RestoreSettings:
    mode: str = "bar"
    confidence: float = 0.85
    scale: int = 1
    strength: float = 0.35
    detail: bool = True
    inpaint_model: str = "legacy"

    quality: str = "hd"

    def __post_init__(self):
        if self.quality not in ("faithful", "hd", "legacy"):
            raise ValueError(tr("无效的马赛克质量"))
        if self.inpaint_model not in ("legacy", "lama"):
            raise ValueError(tr("未知补全模型"))
        if self.mode not in ("bar", "mosaic") or self.confidence not in (0.85, 0.95):
            raise ValueError(tr("无效修复模式或检测级别"))
        if self.scale not in (1, 2, 4) or not 0 <= self.strength <= 1:
            raise ValueError(tr("无效倍率或增强强度"))


@dataclass
class RestoreResult:
    image: Image.Image
    mask: np.ndarray
    review_mask: np.ndarray
    summary: str


def detection_masks(image, detection, settings):
    shape = (image.height, image.width)
    active, review = np.zeros(shape, bool), np.zeros(shape, bool)
    visible = np.asarray(image.convert("RGBA"))[:, :, 3] > 0
    kind = 1 if settings.mode == "bar" else 2
    for index, (category, score) in enumerate(zip(detection["class_ids"], detection["scores"])):
        if category != kind:
            continue
        mask = detection["masks"][:, :, index]
        if mask.shape != shape or not np.isfinite(score):
            raise ValueError(tr("检测模型返回无效区域"))
        if score >= settings.confidence:
            active |= expand_mask(mask, 2) & visible
        else:
            review |= mask & visible
    return active, review & ~active


def load_image(path):
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) > 1:
            raise ValueError(tr("请使用静态图片；当前版本不处理动画。"))
        if image.width * image.height > MAX_PIXELS:
            raise ValueError(tr("当前版本支持不超过 1600 万像素的图片，请先缩小。"))
        image = ImageOps.exif_transpose(image)
        mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
        return image.convert(mode)


def validate_mask(image, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (image.height, image.width):
        raise ValueError(tr("选区与图片尺寸不一致。"))
    if mask.all():
        raise ValueError(tr("不能选中整张图片：请保留可供参考的周边区域。"))
    return mask


def dark_candidates(image, threshold=24):
    """Candidates only; darkness cannot determine semantic damage."""
    pixels = np.asarray(image.convert("RGBA"))
    dark = ((pixels[:, :, :3].max(axis=2) <= threshold) & (pixels[:, :, 3] > 0)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    accepted = stats[:, cv2.CC_STAT_AREA] >= 12
    accepted[0] = False
    return accepted[labels]


def expand_mask(mask, radius=2):
    size = radius * 2 + 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)


def local_fill(image, mask):
    mask = validate_mask(image, mask)
    pixels = np.array(image)
    if mask.any():
        repaired = cv2.inpaint(pixels[:, :, :3].copy(), mask.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        pixels[mask, :3] = repaired[mask]
    return Image.fromarray(pixels)


def blend_adjustment(base, adjusted, mask):
    """Keep the unselected base, taper enhancement on the inside of the mask."""
    base = base.resize(adjusted.size, Image.Resampling.LANCZOS)
    selected = np.asarray(Image.fromarray(mask.astype(np.uint8)*255).resize(adjusted.size, Image.Resampling.NEAREST)) > 0
    distance = cv2.distanceTransform(selected.astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.minimum(distance / 4, 1)[:, :, None]
    pixels = np.array(base)
    blended = pixels[:, :, :3] * (1-weight) + np.asarray(adjusted)[:, :, :3] * weight
    pixels[selected, :3] = np.clip(blended[selected], 0, 255).round().astype(np.uint8)
    return Image.fromarray(pixels)


def harmonize_patch(original, predicted, selected, all_holes, visible):
    """Match the boundary while retaining predicted gradients inside the hole.

    Never feather against the original black bar. Poisson cloning uses intact
    surroundings as boundary conditions; only selected output pixels are copied.
    Incomplete/transparent boundaries cannot provide trustworthy color context.
    """
    selected = selected.astype(bool)
    if not selected.any():
        return predicted
    ring = expand_mask(selected, 4) & ~selected
    if (selected[0].any() or selected[-1].any() or selected[:,0].any() or selected[:,-1].any()
            or not ring.any() or (ring & (all_holes | ~visible)).any()):
        return predicted
    # OpenCV erodes its solve mask; four known pixels keep that boundary
    # outside the damaged region rather than anchoring to the black bar.
    solve_mask = expand_mask(selected, 4)
    x, y, w, h = cv2.boundingRect(solve_mask.astype(np.uint8))
    if min(w, h) < 3:
        return predicted
    # Padding keeps OpenCV's solver away from crop borders. Source and target
    # have the same coordinates; NORMAL_CLONE centers the nonzero mask bounds.
    pad = 8
    src = cv2.copyMakeBorder(predicted, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    dst = cv2.copyMakeBorder(original, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    mask = np.pad(solve_mask.astype(np.uint8)*255, pad)
    blended = cv2.seamlessClone(src, dst, mask, (x+pad+w//2, y+pad+h//2), cv2.NORMAL_CLONE)
    return blended[pad:-pad, pad:-pad]


class RestorationEngine:
    def __init__(self):
        self.sessions = {}

    def session(self, model):
        if not Path(model).is_file():
            raise FileNotFoundError(tr("缺少模型文件：{}", model))
        if model not in self.sessions:
            from restore_runtime import create_session
            self.sessions[model] = create_session(model)
        return self.sessions[model]

    def automatic(self, image, settings, progress=lambda stage, value: None, override_mask=None):
        if override_mask is None:
            progress(tr("检测中"), 0)
            from detector import detect_image
            from restore_detection import detect_regions
            detection = detect_regions(image, settings, detect_image,
                                        lambda stage, value: progress(stage, value*.2))
            mask, review = detection.mask, detection.review
            kind = tr("规则黑条") if settings.mode=="bar" else tr("规则网格")
            detection_note = tr("；局部复检 {} 处，{}候选 {} 处", detection.local_passes, kind, detection.rule_count)
        else:
            mask = validate_mask(image, override_mask).copy()
            mask &= np.asarray(image.convert("RGBA"))[:, :, 3] > 0
            review = np.zeros_like(mask)
            detection_note = tr("；使用手动调整选区")
        progress(tr("局部修复中"), 0.2)
        if settings.mode == "bar" and settings.inpaint_model == "lama":
            from restore_lama import fill
            repaired = fill(self, image, mask, lambda p: progress(tr("LaMa 动漫补全"), .2+p*.8))
            detection_note += tr("；Anime/Manga LaMa 512 补全")
        else:
            grids = []
            mosaic = settings.mode == "mosaic"
            title = {"hd":tr("高清重建"),"faithful":tr("忠实还原"),"legacy":tr("原版恢复")}[settings.quality] if mosaic else tr("局部修复")
            repaired = self.neural_fill(image, mask, lambda p: progress(title, .2+p*.8),
                                        mosaic=mosaic, quality=settings.quality, grids=grids)
            if mosaic and mask.any():
                detection_note += tr("；") + title
                if grids:
                    detection_note += tr("；网格匹配 {}/{} 处", sum(bool(g) for g in grids), len(grids))
        summary = tr("已修复 {} 像素；待检查 {} 像素", int(mask.sum()), int(review.sum()))
        if settings.mode == "mosaic":
            if not mask.any():
                summary = tr("未发现马赛克，原图保持不变")
        elif not mask.any():
            summary = tr("未发现高评分色条，原图保持不变")
        progress(tr("完成"), 1)
        return RestoreResult(repaired, mask, review, summary+detection_note)

    def adjust(self, image, scale=1, strength=0, brightness=1, contrast=1, saturation=1, warmth=0, progress=lambda p: None):
        if not all(np.isfinite(v) for v in (brightness, contrast, saturation, warmth)) or not all(0 <= v <= 2 for v in (brightness, contrast, saturation)) or not -1 <= warmth <= 1:
            raise ValueError(tr("颜色参数超出范围"))
        result = self.enhance(image, scale, strength, progress) if strength > 0 or scale != 1 else image.copy()
        alpha = result.getchannel("A") if result.mode == "RGBA" else None
        rgb = result.convert("RGB")
        for enhancer, value in ((ImageEnhance.Brightness, brightness), (ImageEnhance.Contrast, contrast), (ImageEnhance.Color, saturation)):
            if value != 1:
                rgb = enhancer(rgb).enhance(value)
        if warmth:
            pixels = np.array(rgb, dtype=np.float32)
            pixels[:, :, 0] += warmth * 24
            pixels[:, :, 2] -= warmth * 24
            rgb = Image.fromarray(np.clip(pixels, 0, 255).round().astype(np.uint8))
        if alpha is not None:
            rgb.putalpha(alpha)
        progress(1)
        return rgb

    def neural_fill(self, image, mask, progress=lambda value: None, mosaic=False, quality="legacy", grids=None):
        mask = validate_mask(image, mask)
        pixels = np.array(image)
        if not mask.any():
            return image.copy()
        session = self.session(config.deepcreampy_mosaic_model if mosaic else config.deepcreampy_bar_model)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        if count > 257:
            raise ValueError(tr("选区碎片过多，请用画笔选择需要修复的主要区域（最多 256 个）。"))
        for label in range(1, count):
            x, y, width, height, _ = stats[label]
            side = max(256, int(max(width, height) * 1.5))
            cw, ch = min(side, image.width), min(side, image.height)
            left = max(0, min(int(x + width / 2 - cw / 2), image.width - cw))
            top = max(0, min(int(y + height / 2 - ch / 2), image.height - ch))
            box = (left, top, left + cw, top + ch)
            crop = np.asarray(image.convert("RGB").crop(box).resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32) / 255
            hole = mask[top:top+ch, left:left+cw]
            keep = 1 - np.asarray(Image.fromarray(hole.astype(np.uint8)*255).resize((256, 256), Image.Resampling.NEAREST), dtype=np.float32)/255
            keep = np.repeat(keep[:, :, None], 3, axis=2)
            if not mosaic:
                crop[keep == 0] = 0
            feed = (crop * 2 - 1)[None]
            output = session.run(["add:0"], {"Placeholder:0": feed, "Placeholder_1:0": feed, "Placeholder_2:0": keep[None]})[0][0]
            if output.shape != (256, 256, 3) or not np.isfinite(output).all():
                raise ValueError(tr("模型返回无效结果，请改用周边颜色补全。"))
            restored = Image.fromarray(np.clip((output + 1)*127.5, 0, 255).round().astype(np.uint8)).resize((cw, ch), Image.Resampling.BICUBIC)
            selected = labels[top:top+ch, left:left+cw] == label
            original_crop = np.asarray(image.convert("RGB"))[top:top+ch,left:left+cw]
            visible = np.asarray(image.convert("RGBA"))[top:top+ch,left:left+cw,3] > 0
            matched = harmonize_patch(original_crop, np.asarray(restored), selected, hole, visible)
            if mosaic and quality != "legacy":
                from restore_mosaic import rebuild
                roi = np.s_[y-top:y-top+height, x-left:x-left+width]
                matched = matched.copy()
                matched[roi], grid = rebuild(self, original_crop[roi], matched[roi], selected[roi], quality=="hd")
                if grids is not None:
                    grids.append(grid)
            pixels[top:top+ch, left:left+cw, :3][selected] = matched[selected]
            progress(label / (count - 1))
        return Image.fromarray(pixels)

    def enhance(self, image, scale=1, strength=0.6, progress=lambda value: None):
        """Tiled upstream 4x-Fatal-Pixels model; downsample to requested scale."""
        if scale not in (1, 2, 4) or not 0 <= strength <= 1:
            raise ValueError(tr("无效的倍率或增强强度。"))
        if image.width * image.height * scale * scale > MAX_PIXELS:
            raise ValueError(tr("输出超过 1600 万像素，请降低放大倍率。"))
        session = self.session(config.esrgan_model)
        source = np.asarray(image.convert("RGB"))
        result = np.empty((image.height*scale, image.width*scale, 3), dtype=np.uint8)
        tile, border = 128, 24
        total = ((image.height+tile-1)//tile)*((image.width+tile-1)//tile)
        done = 0
        for y in range(0, image.height, tile):
            for x in range(0, image.width, tile):
                right, bottom = min(x+tile, image.width), min(y+tile, image.height)
                left0, top0 = max(0, x-border), max(0, y-border)
                right0, bottom0 = min(image.width, right+border), min(image.height, bottom+border)
                chunk = source[top0:bottom0, left0:right0]
                tensor = chunk.astype(np.float32).transpose(2, 0, 1)[None]/255
                output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
                expected = (1, 3, chunk.shape[0]*4, chunk.shape[1]*4)
                if output.shape != expected or not np.isfinite(output).all():
                    raise ValueError(tr("超分辨率模型返回无效结果。"))
                output = np.clip(output[0].transpose(1, 2, 0)*255, 0, 255).round().astype(np.uint8)
                restored = Image.fromarray(output).resize((chunk.shape[1]*scale, chunk.shape[0]*scale), Image.Resampling.LANCZOS)
                region = np.asarray(restored)[(y-top0)*scale:(bottom-top0)*scale, (x-left0)*scale:(right-left0)*scale]
                result[y*scale:bottom*scale, x*scale:right*scale] = region
                done += 1
                progress(done/total)
        enhanced = Image.fromarray(result)
        base = image.convert("RGB").resize(enhanced.size, Image.Resampling.LANCZOS)
        enhanced = Image.blend(base, enhanced, strength)
        if image.mode == "RGBA":
            alpha = image.getchannel("A")
            enhanced.putalpha(alpha if scale == 1 else alpha.resize(enhanced.size, Image.Resampling.LANCZOS))
        return enhanced


def save_png(image, path, original_path=None):
    target = Path(path)
    if original_path and target.resolve() == Path(original_path).resolve():
        raise ValueError(tr("请另存为新文件，不能覆盖原图。"))
    # Exclusive creation also protects existing outputs without a race window.
    with target.open("xb") as stream:
        image.save(stream, format="PNG")
