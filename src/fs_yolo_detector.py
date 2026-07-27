"""
FSYolo ONNX Detector for fire/smoke detection
Based on YoloDetector with OpenVINO support
"""

from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np
import cv2
import math

try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False

try:
    import torch
    from torchvision.ops import batched_nms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class YoloDetector(ABC):
    """Base class for YOLO detectors.

    Detection dict format: {
        "box": [x1, y1, x2, y2],
        "score": 0.95,
        "label": "fire"
    }
    """

    @abstractmethod
    def predict(self, image) -> List[dict]:
        """Single image prediction. image: BGR numpy array."""
        pass

    @abstractmethod
    def batch_predict(self, images) -> List[List[dict]]:
        """Batch image prediction. images: List of BGR numpy arrays."""
        pass

    @staticmethod
    def calculate_and_filter_by_box_ratio(detections, img_width, img_height, ratio_threshold=0.1):
        box_ratios = []
        for detection in detections:
            box = detection['box']
            box_area = (box[2] - box[0]) * (box[3] - box[1])
            img_area = img_width * img_height
            box_ratio = box_area / img_area
            box_ratios.append(box_ratio)
        return [det for det, ratio in zip(detections, box_ratios) if ratio >= ratio_threshold]

    @staticmethod
    def order_by_score(detections, reverse=True):
        return sorted(detections, key=lambda x: x['score'], reverse=reverse)

    @staticmethod
    def filter_by_score(detections, score_threshold=0.3945):
        return [det for det in detections if det['score'] >= score_threshold]

    @staticmethod
    def filter_by_label(detections, label_list=["fire", "smoke"]):
        return [det for det in detections if det['label'] in label_list]

    @staticmethod
    def make_rect_input(img, target_long_size=640, stride=32, pad_value=(114, 114, 114)):
        """Resize by aspect ratio and pad to the nearest stride-aligned rectangle."""
        img_h, img_w = img.shape[:2]
        longside = max(img_h, img_w)
        scale_factor = target_long_size / longside
        scale_factor = min(scale_factor, 1.0)

        resized_h = int(round(img_h * scale_factor))
        resized_w = int(round(img_w * scale_factor))
        img = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

        total_padding_h = (math.ceil(resized_h / stride) * stride) - resized_h
        total_padding_w = (math.ceil(resized_w / stride) * stride) - resized_w
        side_padding_h = total_padding_h / 2
        side_padding_w = total_padding_w / 2

        top = int(round(side_padding_h - 0.1))
        bottom = int(round(side_padding_h + 0.1))
        left = int(round(side_padding_w - 0.1))
        right = int(round(side_padding_w + 0.1))

        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)
        return img, scale_factor, (left, top)

    @staticmethod
    def make_square_input(img, target_size=640, pad_value=(114, 114, 114)):
        """Resize by aspect ratio and pad to a square canvas."""
        img_h, img_w = img.shape[:2]
        longside = max(img_h, img_w)
        scale_factor = target_size / longside
        scale_factor = min(scale_factor, 1.0)

        resized_h = int(round(img_h * scale_factor))
        resized_w = int(round(img_w * scale_factor))
        img = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

        pad_h = target_size - resized_h
        pad_w = target_size - resized_w
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=pad_value)
        return img, scale_factor, (0, 0)


DEFAULT_IMAGE_SIZE = 640
DEFAULT_CLASS_LIST = ["smoke", "fire"]
DEFAULT_STRIDES = [8, 16, 32]
DEFAULT_NMS_MIN_CONFIDENCE = 0.2
DEFAULT_NMS_IOU_THRESHOLD = 0.7
DEFAULT_MAX_BOX = 100


class FSYoloONNXDetector(YoloDetector):
    """Detector that loads and runs an ONNX-exported model.

    Supports both export styles:
    1) legacy output: (pred_cls, pred_bbox) -> Python NMS
    2) embedded-NMS output: dets [B, max_det, 6]

    Args:
        model_path: Path to .onnx file
        device: 'cpu', 'cuda', or GPU device index
    """

    def __init__(
        self,
        model_path: str,
        device: int | str = 0
    ):
        self.image_size = DEFAULT_IMAGE_SIZE
        self.class_list = DEFAULT_CLASS_LIST
        self.cls_name = DEFAULT_CLASS_LIST  # For compatibility with existing code
        self.strides = DEFAULT_STRIDES

        if not ONNXRUNTIME_AVAILABLE:
            raise ImportError(
                "onnxruntime is required for ONNX inference. "
                "Install it with: pip install onnxruntime"
            )

        self.nms_min_confidence = DEFAULT_NMS_MIN_CONFIDENCE
        self.nms_min_iou = DEFAULT_NMS_IOU_THRESHOLD
        self.max_bbox = DEFAULT_MAX_BOX

        # Set ONNX Runtime providers with OpenVINO support
        providers = self._get_providers(device)

        # Load ONNX model
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

        print(f"FSYoloONNXDetector loaded: {model_path}")
        print(f"Active providers: {self.session.get_providers()}")

    def _get_providers(self, device) -> List[str]:
        """Get ONNX Runtime providers with OpenVINO and fallback support."""
        providers = []

        # Try OpenVINO first
        available_providers = ort.get_available_providers()

        if 'OpenVINOExecutionProvider' in available_providers:
            providers.append('OpenVINOExecutionProvider')

        # CUDA support
        if isinstance(device, int) or device == "cuda":
            if TORCH_AVAILABLE and torch.cuda.is_available():
                if 'CUDAExecutionProvider' in available_providers:
                    device_id = device if isinstance(device, int) else 0
                    providers.append(("CUDAExecutionProvider", {"device_id": device_id}))

        # CPU fallback
        providers.append('CPUExecutionProvider')

        return providers

    def _apply_nms(self, pred_cls: np.ndarray, pred_bbox: np.ndarray) -> List[np.ndarray]:
        """Apply NMS on raw model outputs."""
        if not TORCH_AVAILABLE:
            raise ImportError("torch and torchvision are required for NMS")

        pred_cls_tensor = torch.from_numpy(pred_cls)
        pred_bbox_tensor = torch.from_numpy(pred_bbox)

        cls_dist = pred_cls_tensor.sigmoid()

        batch_idx, valid_grid, valid_cls = torch.where(cls_dist > self.nms_min_confidence)
        valid_con = cls_dist[batch_idx, valid_grid, valid_cls]
        valid_box = pred_bbox_tensor[batch_idx, valid_grid]

        nms_idx = batched_nms(
            valid_box, valid_con,
            batch_idx + valid_cls * pred_bbox_tensor.size(0),
            self.nms_min_iou,
        )

        predicts_nms = []
        for idx in range(cls_dist.size(0)):
            instance_idx = nms_idx[idx == batch_idx[nms_idx]]
            if len(instance_idx) > 0:
                predict_nms = torch.cat(
                    [valid_cls[instance_idx][:, None].float(),
                     valid_box[instance_idx],
                     valid_con[instance_idx][:, None]],
                    dim=-1,
                )
                predicts_nms.append(predict_nms[: self.max_bbox].numpy())
            else:
                predicts_nms.append(np.empty((0, 6), dtype=np.float32))
        return predicts_nms

    def _make_anchor_grid(self, h: int, w: int, stride: float, dtype: np.dtype):
        shift = stride / 2.0
        ys = np.arange(h, dtype=dtype) * stride + shift
        xs = np.arange(w, dtype=dtype) * stride + shift
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
        anchor_grid = np.stack((grid_x.reshape(-1), grid_y.reshape(-1)), axis=-1)
        scaler = np.full((h * w,), stride, dtype=dtype)
        return anchor_grid, scaler

    def _decode_raw_outputs(self, raw_outputs) -> Tuple[np.ndarray, np.ndarray]:
        if len(raw_outputs) % 3 != 0:
            raise ValueError(f"Unexpected raw output count: {len(raw_outputs)}")

        preds_cls_list = []
        preds_box_list = []
        anchor_grid_list = []
        scaler_list = []

        for layer_idx in range(0, len(raw_outputs), 3):
            cls_out = raw_outputs[layer_idx]
            box_out = raw_outputs[layer_idx + 2]
            preds_cls_list.append(cls_out.reshape(cls_out.shape[0], cls_out.shape[1], -1).transpose(0, 2, 1))
            preds_box_list.append(box_out.reshape(box_out.shape[0], box_out.shape[1], -1).transpose(0, 2, 1))

            h, w = box_out.shape[-2:]
            stride = float(self.strides[layer_idx // 3])
            anchor_grid, scaler = self._make_anchor_grid(h, w, stride, box_out.dtype)
            anchor_grid_list.append(anchor_grid)
            scaler_list.append(scaler)

        pred_cls = np.concatenate(preds_cls_list, axis=1)
        pred_box = np.concatenate(preds_box_list, axis=1)
        anchor_grid = np.concatenate(anchor_grid_list, axis=0)
        scaler = np.concatenate(scaler_list, axis=0)

        pred_ltrb = pred_box * scaler[None, :, None]
        lt, rb = np.split(pred_ltrb, 2, axis=-1)
        pred_bbox = np.concatenate([anchor_grid[None, :, :] - lt, anchor_grid[None, :, :] + rb], axis=-1)
        return pred_cls, pred_bbox

    def _res2ori(self, pred_boxes: np.ndarray, ori_shape: Tuple[int, int],
                 scale_factor: float, offset: Tuple[int, int], conf_threshold: float) -> List[dict]:
        """Convert predictions to original image coordinates.

        Compatible with existing ONNXDetector interface.

        Args:
            pred_boxes: (n, 6) array [x1, y1, x2, y2, conf, cls_id]
            ori_shape: (ori_h, ori_w)
            scale_factor: resize scale factor
            offset: (w_offset, h_offset) padding offset
            conf_threshold: confidence threshold
        """
        ori_h, ori_w = ori_shape
        pred_boxes = pred_boxes[pred_boxes[:, 4] != 0]  # Remove empty results

        detections = []
        if len(pred_boxes) > 0:
            w_offset, h_offset = offset

            pred_boxes[:, 0] = pred_boxes[:, 0] - w_offset
            pred_boxes[:, 1] = pred_boxes[:, 1] - h_offset
            pred_boxes[:, 2] = pred_boxes[:, 2] - w_offset
            pred_boxes[:, 3] = pred_boxes[:, 3] - h_offset

            pred_boxes[:, :4] = pred_boxes[:, :4] / scale_factor
            pred_boxes[:, :4] = np.round(pred_boxes[:, :4])

            pred_boxes[:, 0] = np.clip(pred_boxes[:, 0], 0, ori_w - 1)
            pred_boxes[:, 1] = np.clip(pred_boxes[:, 1], 0, ori_h - 1)
            pred_boxes[:, 2] = np.clip(pred_boxes[:, 2], 0, ori_w - 1)
            pred_boxes[:, 3] = np.clip(pred_boxes[:, 3], 0, ori_h - 1)

            pred_coords = pred_boxes[:, :4].astype(int)
            confs = pred_boxes[:, 4]
            cls_ids = pred_boxes[:, 5].astype(int)

            for coord, conf, cls_id in zip(pred_coords, confs, cls_ids):
                if conf.item() >= conf_threshold:
                    detections.append({
                        "box": coord.tolist(),
                        "score": conf.item(),
                        "label": self.class_list[cls_id]
                    })

        return detections

    def predict(self, image) -> List[dict]:
        """Single image prediction. image: BGR numpy array."""
        results = self.batch_predict([image])
        return results[0] if results else []

    def predict_without_inpt(self, shape: Tuple[int, int], conf_threshold: float,
                              inpt: np.ndarray, scale_factor: float,
                              offset: Tuple[int, int]) -> List[dict]:
        """Run inference with pre-processed input.

        Compatible with existing ONNXDetector.predict_without_inpt interface.

        Args:
            shape: Original image shape (h, w)
            conf_threshold: Confidence threshold
            inpt: Pre-processed image (RGB, HWC, uint8)
            scale_factor: Resize scale factor
            offset: Padding offset (left, top)

        Returns:
            List of detection dicts
        """
        # Convert to model input format: HWC -> CHW, normalize
        blob = inpt.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0

        # Run inference
        outputs = self.session.run(None, {self.input_name: blob})

        # Handle embedded NMS output (single output)
        if len(outputs) == 1:
            return self._res2ori(outputs[0][0], shape, scale_factor, offset, conf_threshold)

        # Handle raw outputs (multiple outputs) - apply NMS
        if len(outputs) > 2:
            pred_cls, pred_bbox = self._decode_raw_outputs(outputs)
        else:
            pred_cls, pred_bbox = outputs

        # Apply offset and scale correction before NMS
        rev_tensor = np.array([scale_factor, offset[0], offset[1], offset[0], offset[1]], dtype=np.float32)
        pred_bbox = (pred_bbox - rev_tensor[None, None, 1:]) / rev_tensor[0]

        predicts = self._apply_nms(pred_cls, pred_bbox)

        detections = []
        if len(predicts) > 0 and len(predicts[0]) > 0:
            for box in predicts[0]:
                cls, x1, y1, x2, y2, score = box
                if score >= conf_threshold:
                    label = self.class_list[int(cls)]
                    detections.append({
                        "box": list(map(int, map(round, [x1, y1, x2, y2]))),
                        "score": float(score),
                        "label": label,
                    })

        return detections

    def batch_predict(self, images) -> List[List[dict]]:
        """Batch image prediction. images: List of BGR numpy arrays."""
        if not images:
            return []

        imgsz = self.image_size
        same_shapes = len({img.shape for img in images}) == 1

        def _preprocess_single_image(img):
            if same_shapes:
                new_img, ratio, (left, top) = self.make_rect_input(img, target_long_size=imgsz, stride=32)
            else:
                new_img, ratio, (left, top) = self.make_square_input(img, target_size=imgsz)
            input_img = new_img[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)  # BGR -> RGB + normalize
            input_img = np.ascontiguousarray(input_img.transpose(2, 0, 1))  # HWC -> CHW
            return input_img, ratio, left, top

        results = [_preprocess_single_image(img) for img in images]
        input_imgs = []
        rev_tensors = []

        for input_img, ratio, left, top in results:
            input_imgs.append(input_img)
            rev_tensors.append([ratio, left, top, left, top])

        input_imgs = np.stack(input_imgs, axis=0).astype(np.float32)
        rev_tensors = np.array(rev_tensors, dtype=np.float32)

        # Run ONNX inference
        ort_inputs = {self.input_name: input_imgs}
        ort_outputs = self.session.run(self.output_names, ort_inputs)

        batch_detections = []
        if len(ort_outputs) == 1:
            dets = ort_outputs[0].copy()
            dets[:, :, :4] = (dets[:, :, :4] - rev_tensors[:, None, 1:]) / rev_tensors[:, 0:1, None]

            for i in range(dets.shape[0]):
                detections = []
                for det in dets[i]:
                    x1, y1, x2, y2, score, cls = det.tolist()
                    if score <= 0:
                        continue
                    cls_idx = int(cls)
                    if 0 <= cls_idx < len(self.class_list):
                        label = self.class_list[cls_idx]
                        if label in ["fire", "smoke"]:
                            detections.append({
                                "box": list(map(int, map(round, [x1, y1, x2, y2]))),
                                "score": float(score),
                                "label": label,
                            })
                batch_detections.append(detections)
        else:
            if len(ort_outputs) > 2:
                pred_cls, pred_bbox = self._decode_raw_outputs(ort_outputs)
            else:
                pred_cls, pred_bbox = ort_outputs
            pred_bbox = (pred_bbox - rev_tensors[:, None, 1:]) / rev_tensors[:, 0:1, None]
            predicts = self._apply_nms(pred_cls, pred_bbox)

            for i in range(len(predicts)):
                detections = []
                boxes = predicts[i]
                for box in boxes:
                    if len(box) == 0:
                        continue
                    cls, x1, y1, x2, y2, score = box
                    label = self.class_list[int(cls)]
                    if label in ["fire", "smoke"]:
                        detections.append({
                            "box": list(map(int, map(round, [x1, y1, x2, y2]))),
                            "score": float(score),
                            "label": label,
                        })
                batch_detections.append(detections)

        return batch_detections
