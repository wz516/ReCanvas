"""Single-image Mask R-CNN inference adapted from Aletheia-Lens and Matterport."""
from functools import lru_cache

import cv2
import numpy as np

import config
from restore_runtime import create_session

STRIDES = (4, 8, 16, 32, 64)
MEAN = np.array([123.7, 116.8, 103.9])


@lru_cache(maxsize=1)
def _get_session():
    return create_session(config.mrcnn_model)


def _mold(image):
    """Preserve the detector's 800/1024 scaling and square padding."""
    h, w = image.shape[:2]
    scale = max(1, 800 / min(h, w))
    if round(max(h, w) * scale) > 1024:
        scale = 1024 / max(h, w)
    if scale != 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)))
    h, w = image.shape[:2]
    top, left = (1024-h)//2, (1024-w)//2
    padded = np.pad(image, ((top, 1024-h-top), (left, 1024-w-left), (0, 0)))
    return padded.astype(np.float32) - MEAN, (top, left, top+h, left+w), scale


def _compose_image_meta(image_id, original_image_shape, image_shape, window, scale, active_class_ids):
    """组装图像元数据为 1D 数组 (来自 mrcnn.model.compose_image_meta)"""
    meta = np.array(
        [image_id]
        + list(original_image_shape)
        + list(image_shape)
        + list(window)
        + [scale]
        + list(active_class_ids)
    )
    return meta


def _generate_anchors(scales, ratios, shape, feature_stride, anchor_stride):
    """生成 RPN anchors (来自 mrcnn.utils.generate_anchors)"""
    scales, ratios = np.meshgrid(np.array(scales), np.array(ratios))
    scales = scales.flatten()
    ratios = ratios.flatten()
    heights = scales / np.sqrt(ratios)
    widths = scales * np.sqrt(ratios)

    shifts_y = np.arange(0, shape[0], anchor_stride) * feature_stride
    shifts_x = np.arange(0, shape[1], anchor_stride) * feature_stride
    shifts_x, shifts_y = np.meshgrid(shifts_x, shifts_y)

    box_widths, box_centers_x = np.meshgrid(widths, shifts_x)
    box_heights, box_centers_y = np.meshgrid(heights, shifts_y)
    box_centers = np.stack([box_centers_y, box_centers_x], axis=2).reshape([-1, 2])
    box_sizes = np.stack([box_heights, box_widths], axis=2).reshape([-1, 2])

    boxes = np.concatenate(
        [box_centers - 0.5 * box_sizes, box_centers + 0.5 * box_sizes], axis=1
    )
    return boxes


def _generate_pyramid_anchors(scales, ratios, feature_shapes, feature_strides, anchor_stride):
    """在特征金字塔各级生成 anchors (来自 mrcnn.utils.generate_pyramid_anchors)"""
    anchors = []
    for i in range(len(scales)):
        anchors.append(
            _generate_anchors(scales[i], ratios, feature_shapes[i], feature_strides[i], anchor_stride)
        )
    return np.concatenate(anchors, axis=0)


def _norm_boxes(boxes, shape):
    """像素坐标 → 归一化坐标 (来自 mrcnn.utils.norm_boxes)"""
    h, w = shape
    scale = np.array([h - 1, w - 1, h - 1, w - 1])
    shift = np.array([0, 0, 1, 1])
    return np.divide((boxes - shift), scale).astype(np.float32)


def _denorm_boxes(boxes, shape):
    """归一化坐标 → 像素坐标 (来自 mrcnn.utils.denorm_boxes)"""
    h, w = shape
    scale = np.array([h - 1, w - 1, h - 1, w - 1])
    shift = np.array([0, 0, 1, 1])
    return np.around(np.multiply(boxes, scale) + shift).astype(np.int32)


def _unmold_mask(mask, bbox, image_shape):
    """将神经网络生成的 mask 还原为原始图像尺寸的二进制 mask (使用 cv2.resize 替代 skimage)"""
    threshold = 0.5
    y1, x1, y2, x2 = bbox
    h, w = y2 - y1, x2 - x1
    mask = cv2.resize(mask.astype(np.float32), (max(1, w), max(1, h)))
    if mask.ndim == 0:
        mask = np.full((max(1, h), max(1, w)), mask, dtype=np.float32)
    mask = np.where(mask >= threshold, 1, 0).astype(np.bool_)

    full_mask = np.zeros(image_shape[:2], dtype=np.bool_)
    full_mask[y1:y2, x1:x2] = mask
    return full_mask


def _compute_backbone_shapes(image_shape):
    """计算特征金字塔各级形状 (来自 mrcnn.model.compute_backbone_shapes)"""
    return np.array(
        [[int(np.ceil(image_shape[0] / stride)),
          int(np.ceil(image_shape[1] / stride))]
         for stride in STRIDES]
    )


@lru_cache(maxsize=1)
def _get_anchors(image_shape):
    anchors = _generate_pyramid_anchors(
        (32, 64, 128, 256, 512), [0.5, 1, 2],
        _compute_backbone_shapes(image_shape), STRIDES, 1)
    return _norm_boxes(anchors, image_shape[:2])


def _unmold_detections(detections, mrcnn_mask, original_image_shape, image_shape, window):
    """后处理：将 ONNX 模型输出转为像素坐标检测结果"""
    zero_ix = np.where(detections[:, 4] == 0)[0]
    N = zero_ix[0] if zero_ix.shape[0] > 0 else detections.shape[0]

    boxes = detections[:N, :4]
    class_ids = detections[:N, 4].astype(np.int32)
    scores = detections[:N, 5]
    masks = mrcnn_mask[np.arange(N), :, :, class_ids]

    window = _norm_boxes(window, image_shape[:2])
    wy1, wx1, wy2, wx2 = window
    shift = np.array([wy1, wx1, wy1, wx1])
    wh, ww = wy2 - wy1, wx2 - wx1
    scale = np.array([wh, ww, wh, ww])
    boxes = np.divide(boxes - shift, scale)
    boxes = _denorm_boxes(boxes, original_image_shape[:2])

    exclude_ix = np.where((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) <= 0)[0]
    if exclude_ix.shape[0] > 0:
        boxes = np.delete(boxes, exclude_ix, axis=0)
        class_ids = np.delete(class_ids, exclude_ix, axis=0)
        scores = np.delete(scores, exclude_ix, axis=0)
        masks = np.delete(masks, exclude_ix, axis=0)
        N = class_ids.shape[0]

    full_masks = []
    for i in range(N):
        full_masks.append(_unmold_mask(masks[i], boxes[i], original_image_shape))
    full_masks = (
        np.stack(full_masks, axis=-1)
        if full_masks
        else np.empty(original_image_shape[:2] + (0,), dtype=np.bool_)
    )

    return boxes, class_ids, scores, full_masks


def detect_image(image):
    """Return full-resolution boxes and masks for an RGB image."""
    molded, window, scale = _mold(image)
    meta = _compose_image_meta(0, image.shape, molded.shape, window, scale, np.zeros(3, dtype=np.int32))
    inputs = {
        'input_image': molded[None].astype(np.float32),
        'input_image_meta': meta[None].astype(np.float32),
        'input_anchors': _get_anchors(molded.shape)[None].astype(np.float32),
    }
    detections, masks = _get_session().run(['mrcnn_detection', 'mrcnn_mask'], inputs)
    boxes, classes, scores, full_masks = _unmold_detections(
        detections[0], masks[0], image.shape, molded.shape, window)
    return dict(rois=boxes, class_ids=classes, scores=scores, masks=full_masks)
