import onnxruntime as ort
import numpy as np
import cv2
import math

class ONNXDetector:
    def __init__(self, type, model_path):
        self.cls_name = []
        self.type = type
        # 스레드 수 설정
        if self.type == 'fire':
            self.cls_name = ['smoke', 'fire']
        elif self.type == 'coco':
            self.cls_name = ['person']
        elif self.type == 'plate':
            self.cls_name = ['plate']

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(model_path, sess_options,
                                            providers=['OpenVINOExecutionProvider', 'CPUExecutionProvider'])

    def _make_inpt(self, img, target_long_size=640, stride=32):
        img_h, img_w, _ = img.shape
        longside = max(img_h, img_w)
        scale_factor = target_long_size / longside
        scale_factor = min(scale_factor, 1.0)  # target_long_size보다 작은 경우 upscale X

        # aspect ratio 맞춰서 resize
        resized_h = int(round(img_h * scale_factor))
        resized_w = int(round(img_w * scale_factor))
        img = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

        # stride에 맞춰서 패딩
        total_padding_h = (math.ceil(resized_h / stride) * stride) - resized_h
        total_padding_w = (math.ceil(resized_w / stride) * stride) - resized_w

        side_padding_h = total_padding_h / 2
        side_padding_w = total_padding_w / 2

        top, bottom = int(round(side_padding_h - 0.1)), int(round(side_padding_h + 0.1))
        left, right = int(round(side_padding_w - 0.1)), int(round(side_padding_w + 0.1))

        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        return img, scale_factor, (left, top)

    def _res2ori(self, pred_boxes, ori_shape, scale_factor, offset, conf_threshold):
        '''
        pred_boxes : (n, 6) np.array
        ori_shape : (ori_h, ori_w) tuple
        scale_factor : float
        offset : (w_offset, h_offset) tuple
        '''

        ori_h, ori_w = ori_shape
        pred_boxes = pred_boxes[pred_boxes[:, 4] != 0]  # 빈 결과 제거

        detections = []
        if len(pred_boxes) > 0:
            w_offset, h_offset = offset

            pred_boxes[:, 0] = pred_boxes[:, 0] - w_offset
            pred_boxes[:, 1] = pred_boxes[:, 1] - h_offset
            pred_boxes[:, 2] = pred_boxes[:, 2] - w_offset
            pred_boxes[:, 3] = pred_boxes[:, 3] - h_offset

            pred_boxes[:, :4] = pred_boxes[:, :4] / scale_factor

            pred_boxes[:, :4] = np.round(pred_boxes[:, :4])

            pred_boxes[:, 0] = np.clip(pred_boxes[:, 0], 0, ori_w - 1)  # x1
            pred_boxes[:, 1] = np.clip(pred_boxes[:, 1], 0, ori_h - 1)  # y1
            pred_boxes[:, 2] = np.clip(pred_boxes[:, 2], 0, ori_w - 1)  # x2
            pred_boxes[:, 3] = np.clip(pred_boxes[:, 3], 0, ori_h - 1)  # y2

            pred_coords = pred_boxes[:, :4].astype(int)
            confs = pred_boxes[:, 4]
            cls_ids = pred_boxes[:, 5].astype(int)

            for coord, conf, cls_id in zip(pred_coords, confs, cls_ids):
                if conf.item() >= conf_threshold:
                    detections.append({
                        "box": coord.tolist(),
                        "score": conf.item(),
                        "label": self.cls_name[cls_id]
                    })

        return detections

    def predict(self, img, conf_threshold):
        inpt, scale_factor, offset = self._make_inpt(img)

        blob = inpt.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: blob})

        final_res = self._res2ori(outputs[0][0], img.shape[:2], scale_factor, offset, conf_threshold)

        return final_res

    def predict_without_inpt(self, shape, conf_threshold, inpt, scale_factor, offset):
        blob = inpt.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: blob})

        final_res = self._res2ori(outputs[0][0], shape, scale_factor, offset, conf_threshold)

        return final_res