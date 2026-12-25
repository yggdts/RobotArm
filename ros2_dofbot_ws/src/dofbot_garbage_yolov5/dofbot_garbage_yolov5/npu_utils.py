# -*- coding: utf-8 -*-
"""Ascend Atlas YOLOv5 image preprocessing, inference and visualization.

Retains original project API:
    preprocess_image(img_bgr, cfg) -> (CHW float16, ratio, pad)
    draw_bbox(bbox, img0, color, wt, names) -> BGR image
    get_labels_from_txt(path) -> {id: name}
    draw_prediction(pred, img_bgr, labels) -> BGR image
    infer_image(img_bgr, model, class_names, cfg)
        -> (detections Nx6, class_names, annotated BGR image)

Model may implement infer([tensor]) or execute([tensor]).
The Atlas .om output format is not guaranteed; supported formats are
decoded [B,N,5+nc], raw YOLOv5 three detection heads, or explicitly
configured post-NMS [N,6].
"""
import os
import cv2
import numpy as np

try:
    from .det_utils import letterbox, scale_coords, nms
except ImportError:
    from det_utils import letterbox, scale_coords, nms


# Standard YOLOv5s anchors from existing RobotArm/infer_project/edge_infer/
# v5_object_detect.py; override cfg['anchors'] for a different model.
DEFAULT_ANCHORS = (
    ((10, 13), (16, 30), (33, 23)),
    ((30, 61), (62, 45), (59, 119)),
    ((116, 90), (156, 198), (373, 326)),
)
DEFAULT_STRIDES = (8, 16, 32)


def preprocess_image(img_bgr, cfg):
    """BGR -> letterbox -> RGB CHW float16/float32 in [0,1].

    Returns a single CHW tensor by default, matching the original
    edge_infer ACL Model.execute input. For a model requiring NCHW,
    set cfg['add_batch_dim']=True.
    """
    if img_bgr is None or img_bgr.ndim != 3:
        raise ValueError("img_bgr must be a BGR HWC image")
    shape = cfg.get('input_shape', (640, 640))
    img, scale_ratio, pad_size = letterbox(
        img_bgr, new_shape=shape, auto=False)
    img = img[:, :, ::-1].transpose(2, 0, 1)
    dtype = np.float32 if cfg.get('input_dtype') == 'float32' else np.float16
    img = np.ascontiguousarray(img, dtype=dtype) / dtype(255.0)
    if cfg.get('add_batch_dim', False):
        img = img[None]
    return img, scale_ratio, pad_size


def _label_name(names, class_id):
    class_id = int(class_id)
    if isinstance(names, dict):
        return str(names.get(class_id, 'class_{}'.format(class_id)))
    if names is not None and 0 <= class_id < len(names):
        return str(names[class_id])
    return 'class_{}'.format(class_id)


def draw_bbox(bbox, img0, color=(0, 255, 0), wt=2, names=None):
    """Draw boxes [x1,y1,x2,y2,confidence,class_id] on img0."""
    if bbox is None:
        return img0
    bbox = np.asarray(bbox)
    if bbox.size == 0:
        return img0
    if bbox.ndim != 2 or bbox.shape[1] < 6:
        raise ValueError("bbox must have shape [N,6] or wider")
    h, w = img0.shape[:2]
    for idx, detection in enumerate(bbox):
        conf = float(detection[4])
        if conf < 0.05:
            continue
        x1, y1, x2, y2 = np.round(detection[:4]).astype(int)
        x1, x2 = np.clip([x1, x2], 0, w - 1)
        y1, y2 = np.clip([y1, y2], 0, h - 1)
        if x2 < x1 or y2 < y1:
            continue
        cv2.rectangle(img0, (int(x1), int(y1)), (int(x2), int(y2)), color, wt)
        caption = "{} {} {:.3f}".format(idx, _label_name(names, detection[5]), conf)
        cv2.putText(img0, caption, (int(x1), max(15, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    return img0


def get_labels_from_txt(path):
    """Read one class label per line as {0:'Blue',1:'Green',...}."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    labels = {}
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            name = line.strip()
            if name:
                labels[len(labels)] = name
    return labels


def draw_prediction(pred, img_bgr, labels):
    """Draw predictions on a copy of original BGR image."""
    return draw_bbox(pred, img_bgr.copy(), (0, 255, 0), 2, labels)


def _sigmoid(x):
    # Clip to avoid floating-point overflow for raw logits.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def _decode_head(head, stride, anchors, nc):
    """Decode one raw YOLOv5 head into [B, anchors*H*W, 5+nc].

    Accept [B,3,H,W,5+nc] or [B,3*(5+nc),H,W].
    """
    x = np.asarray(head, np.float32)
    attributes = 5 + nc
    if x.ndim == 4:
        b, channels, h, w = x.shape
        if channels != 3 * attributes:
            raise ValueError("Raw head channel count {} != {}".format(
                channels, 3 * attributes))
        x = x.reshape(b, 3, attributes, h, w).transpose(0, 1, 3, 4, 2)
    elif x.ndim == 5:
        if x.shape[1] != 3 or x.shape[-1] != attributes:
            raise ValueError("Raw head must be [B,3,H,W,{}]".format(attributes))
        b, _, h, w, _ = x.shape
    else:
        raise ValueError("Raw head must have 4 or 5 dimensions")

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32), indexing='ij')
    grid = np.stack((xx, yy), axis=-1).reshape(1, 1, h, w, 2)
    anchor = np.asarray(anchors, np.float32).reshape(1, 3, 1, 1, 2)
    y = _sigmoid(x)
    y[..., :2] = (y[..., :2] * 2 - 0.5 + grid) * float(stride)
    y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * anchor
    return y.reshape(b, -1, attributes)


def _normalize_prediction(outputs, cfg, num_classes):
    """Return (decoded_predictions, is_already_nms)."""
    if isinstance(outputs, (list, tuple)):
        tensors = list(outputs)
    else:
        tensors = [outputs]
    if not tensors:
        raise ValueError("Model returned no outputs")
    tensors = [np.asarray(t) for t in tensors]
    print_shapes = [tuple(t.shape) for t in tensors]

    fmt = cfg.get('output_format', 'auto')
    if fmt == 'post_nms':
        if len(tensors) != 1:
            raise ValueError("post_nms expects one [N,6] output")
        det = np.asarray(tensors[0], np.float32)
        if det.ndim == 3 and det.shape[0] == 1:
            det = det[0]
        if det.ndim != 2 or det.shape[1] < 6:
            raise ValueError("post_nms should be [N,6], got {}".format(print_shapes))
        return det, True

    if len(tensors) == 1:
        pred = np.asarray(tensors[0], np.float32)
        if pred.ndim == 2:
            pred = pred[None]
        if pred.ndim == 3 and pred.shape[-1] == num_classes + 5:
            return pred, False
        raise ValueError(
            "Model output shape {} is not decoded YOLOv5 [B,N,{}]. "
            "If output already contains xyxy/conf/class, set cfg['output_format']='post_nms'.".format(
                print_shapes, num_classes + 5))

    if len(tensors) == 3:
        # Match heads by feature map size even if Ascend changes output ordering.
        def area(arr):
            if arr.ndim == 5:
                return arr.shape[2] * arr.shape[3]
            if arr.ndim == 4:
                return arr.shape[2] * arr.shape[3]
            return -1
        heads = sorted(tensors, key=area, reverse=True)
        strides = cfg.get('strides', DEFAULT_STRIDES)
        anchors = cfg.get('anchors', DEFAULT_ANCHORS)
        if len(strides) != 3 or len(anchors) != 3:
            raise ValueError("Three heads require three strides and anchor groups")
        return np.concatenate(
            [_decode_head(heads[i], strides[i], anchors[i], num_classes)
             for i in range(3)], axis=1), False

    raise ValueError("Unsupported model output shapes: {}".format(print_shapes))


def infer_image(img_bgr, model, class_names, cfg):
    """Infer and visualize image, preserving original three return values.

    model: an initialized Ascend model with infer([img]) or execute([img]).
    cfg: dict with input_shape, conf_thres, iou_thres, and optional:
      input_dtype: float16 (default) or float32
      add_batch_dim: False (default)
      output_format: auto (decoded/raw heads) or post_nms
      anchors, strides: override for customized three-head YOLOv5 model
    """
    if img_bgr is None:
        raise ValueError("Input image is empty")
    if class_names is None or len(class_names) == 0:
        raise ValueError("Supply class_names matching the trained model")
    img, ratio, pad = preprocess_image(img_bgr, cfg)

    if hasattr(model, 'infer') and callable(model.infer):
        outputs = model.infer([img])
    elif hasattr(model, 'execute') and callable(model.execute):
        outputs = model.execute([img])
    else:
        raise TypeError("Model must have infer(inputs) or execute(inputs) method")

    det_or_pred, is_final = _normalize_prediction(
        outputs, cfg, len(class_names))
    if is_final:
        pred_all = det_or_pred.copy()
        threshold = cfg.get('conf_thres', 0.25)
        pred_all = pred_all[pred_all[:, 4] >= threshold]
        # In post_nms mode, assume output coordinates are in letterboxed input pixels.
        # If OM already returned original-image coordinates, skip coordinate scaling:
        if cfg.get('post_nms_coords', 'input') == 'original':
            need_scale = False
        else:
            need_scale = True
    else:
        preds = nms(det_or_pred, conf_thres=cfg.get('conf_thres', 0.25),
                    iou_thres=cfg.get('iou_thres', 0.45))
        pred_all = preds[0]
        need_scale = True

    if pred_all.size:
        if need_scale:
            scale_coords(cfg.get('input_shape', (640, 640)),
                         pred_all[:, :4], img_bgr.shape[:2],
                         ratio_pad=(ratio, pad))
        pred_all[:, :4] = np.round(pred_all[:, :4])
    result = draw_prediction(pred_all, img_bgr, class_names)
    return pred_all, class_names, result
