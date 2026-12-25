# -*- coding: utf-8 -*-
"""YOLOv5 detection postprocessing for DOFBOT garbage sorting.

Input to NMS: decoded YOLOv5 predictions [B, N, 5 + nc + nm]:
(cx, cy, w, h, objectness, class_probabilities..., mask_coefficients...)
Outputs per image: [N, 6 + nm] -> x1,y1,x2,y2,score,class_id,...
Works with NumPy; optionally preserves torch Tensor input/output.
"""
import time
import cv2
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114),
              auto=False, scaleFill=False, scaleup=True, stride=64):
    """Resize with aspect ratio and padding. Returns (image, ratio, (dw,dh))."""
    if img is None or img.ndim < 2 or min(img.shape[:2]) <= 0:
        raise ValueError("Input must be a nonempty image.")
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    h, w = int(new_shape[0]), int(new_shape[1])
    if min(h, w) <= 0:
        raise ValueError("new_shape must be positive")
    r = min(h / shape[0], w / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    ratio = (r, r)
    new_unpad = (round(shape[1] * r), round(shape[0] * r))
    dw, dh = w - new_unpad[0], h - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0, 0
        new_unpad = (w, h)
        ratio = (w / shape[1], h / shape[0])
    dw, dh = dw / 2, dh / 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (dw, dh)


def xyxy2xywh(x):
    """Convert [x1,y1,x2,y2] to [cx,cy,w,h]."""
    y = x.clone() if torch is not None and isinstance(x, torch.Tensor) else np.array(x, copy=True)
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2
    y[..., 2] = x[..., 2] - x[..., 0]
    y[..., 3] = x[..., 3] - x[..., 1]
    return y


def xywh2xyxy(x):
    """Convert [cx,cy,w,h] to [x1,y1,x2,y2]."""
    y = x.clone() if torch is not None and isinstance(x, torch.Tensor) else np.array(x, copy=True)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def _iou_one_to_many(box, boxes):
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:4], boxes[:, 2:4])
    size = np.maximum(rb - lt, 0)
    inter = size[:, 0] * size[:, 1]
    box_size = np.maximum(box[2:4] - box[:2], 0)
    area_a = box_size[0] * box_size[1]
    other_size = np.maximum(boxes[:, 2:4] - boxes[:, :2], 0)
    area_b = other_size[:, 0] * other_size[:, 1]
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def _nms_numpy(boxes, scores, threshold, max_det):
    order = np.argsort(-scores)
    keep = []
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        order = order[1:]
        if order.size:
            order = order[_iou_one_to_many(boxes[i], boxes[order]) <= threshold]
    return np.array(keep, dtype=np.int64)


def non_max_suppression(prediction, conf_thres=0.25, iou_thres=0.45,
                        classes=None, agnostic=False, multi_label=False,
                        labels=(), max_det=300, nm=0):
    """Standard YOLOv5 NMS; returns one array/tensor per batch image."""
    if not (0 <= conf_thres <= 1 and 0 <= iou_thres <= 1):
        raise ValueError("Thresholds must be in [0, 1]")
    if max_det <= 0 or nm < 0:
        raise ValueError("Invalid max_det or nm")

    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]
    tensor_input = torch is not None and isinstance(prediction, torch.Tensor)
    if tensor_input:
        original_device, original_dtype = prediction.device, prediction.dtype
        pred = prediction.detach().float().cpu().numpy()
    else:
        pred = np.asarray(prediction, dtype=np.float32)

    if pred.ndim == 2:
        pred = pred[None]
    if pred.ndim != 3 or pred.shape[-1] < 6 + nm:
        raise ValueError("Expected decoded YOLOv5 tensor [B,N,5+nc+nm]")
    batch, _, width = pred.shape
    nc = width - 5 - nm
    mask_start = 5 + nc
    out = []
    begin = time.monotonic()
    limit_seconds = 10 + batch * 0.5

    for bi in range(batch):
        x = pred[bi]
        x = x[x[:, 4] > conf_thres].copy()
        if labels is not None and bi < len(labels) and len(labels[bi]):
            lb = labels[bi]
            if torch is not None and isinstance(lb, torch.Tensor):
                lb = lb.detach().cpu().numpy()
            lb = np.asarray(lb, np.float32).reshape(-1, 5)
            lb = lb[(lb[:, 0] >= 0) & (lb[:, 0] < nc)]
            v = np.zeros((len(lb), width), np.float32)
            v[:, :4] = lb[:, 1:5]
            v[:, 4] = 1.0
            v[np.arange(len(lb)), lb[:, 0].astype(int) + 5] = 1.0
            x = np.concatenate([x, v], axis=0)

        empty = np.zeros((0, 6 + nm), np.float32)
        if x.size == 0:
            out.append(empty)
            continue
        x[:, 5:mask_start] *= x[:, 4:5]
        boxes = xywh2xyxy(x[:, :4])
        masks = x[:, mask_start:]
        if multi_label and nc > 1:
            row, cls = np.where(x[:, 5:mask_start] > conf_thres)
            detections = np.concatenate(
                (boxes[row], x[row, cls + 5, None],
                 cls[:, None].astype(np.float32), masks[row]), axis=1)
        else:
            cls = np.argmax(x[:, 5:mask_start], axis=1)
            scores = x[np.arange(len(x)), cls + 5]
            detections = np.concatenate(
                (boxes, scores[:, None], cls[:, None].astype(np.float32),
                 masks), axis=1)
            detections = detections[scores > conf_thres]
        if classes is not None and len(detections):
            detections = detections[np.isin(detections[:, 5], np.asarray(classes).reshape(-1))]
        if not len(detections):
            out.append(empty)
            continue

        detections = detections[np.argsort(-detections[:, 4])[:30000]]
        shifted = detections[:, :4].copy()
        if not agnostic:
            # Assign a unique nonoverlapping coordinate range to each class.
            max_coord = float(np.max(shifted))
            min_coord = float(np.min(shifted))
            offset = max_coord - min_coord + 1.0
            shifted += detections[:, 5:6] * offset
        indices = _nms_numpy(shifted, detections[:, 4],
                             iou_thres, max_det)
        out.append(detections[indices].astype(np.float32))
        if time.monotonic() - begin > limit_seconds:
            out.extend([np.zeros((0, 6 + nm), np.float32)
                        for _ in range(batch - bi - 1)])
            break

    if tensor_input:
        return [torch.as_tensor(a, dtype=original_dtype, device=original_device)
                for a in out]
    return out


def nms(box_out, conf_thres=0.4, iou_thres=0.5):
    """Keep original project nms() signature."""
    return non_max_suppression(
        box_out, conf_thres=conf_thres, iou_thres=iou_thres,
        multi_label=True)


def clip_coords(boxes, shape):
    """Clip xyxy boxes to image (height,width); modify in place."""
    h, w = shape[:2]
    if torch is not None and isinstance(boxes, torch.Tensor):
        boxes[..., 0].clamp_(0, w)
        boxes[..., 2].clamp_(0, w)
        boxes[..., 1].clamp_(0, h)
        boxes[..., 3].clamp_(0, h)
    else:
        boxes[..., [0, 2]] = np.clip(boxes[..., [0, 2]], 0, w)
        boxes[..., [1, 3]] = np.clip(boxes[..., [1, 3]], 0, h)
    return boxes


def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    """Map letterboxed xyxy boxes to original image; modify in place."""
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0],
                   img1_shape[1] / img0_shape[1])
        ratio, pad = (gain, gain), (
            (img1_shape[1] - img0_shape[1] * gain) / 2,
            (img1_shape[0] - img0_shape[0] * gain) / 2)
    else:
        ratio, pad = ratio_pad
        if np.isscalar(ratio):
            ratio = (ratio, ratio)
    coords[..., [0, 2]] -= pad[0]
    coords[..., [1, 3]] -= pad[1]
    coords[..., [0, 2]] /= ratio[0]
    coords[..., [1, 3]] /= ratio[1]
    return clip_coords(coords, img0_shape)
