#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
번호판 및 사람 감지/비식별화 도구
OpenCV DNN을 사용하여 번호판과 사람을 감지하고 자동으로 모자이크 처리
다양한 플랫폼(Windows, macOS, Linux)에서 실행 가능
"""

import os
import cv2
import numpy as np
import time
import platform
from pathlib import Path
from src.logger import inference_logger as logger


class AnonymizationTool:
    """
    번호판 및 사람 감지/비식별화 도구
    """

    def __init__(self, conf_threshold=0.5, nms_threshold=0.4, temp_path=""):
        # 기본 설정
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_width = 416
        self.input_height = 416

        # 모델 초기화
        self.net = None
        self.labels = []

        # 모델 경로
        self.models_dir = temp_path
        if temp_path != "":
            os.makedirs(self.models_dir, exist_ok=True)

        # 클래스 ID (초기화 후 load_model에서 설정됨)
        self.person_id = -1
        self.vehicle_ids = []
        self.plate_id = -1

        # 플랫폼 감지
        self.system_platform = platform.system()
        self.cpu_info = self._get_cpu_info()
        logger.debug(f"run environment: {self.system_platform}, CPU: {self.cpu_info}")

    def _get_cpu_info(self):
        """CPU 정보 확인"""
        if platform.system() == "Darwin":  # macOS
            try:
                import subprocess
                output = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
                return output
            except:
                if platform.processor() == "arm":
                    return "Apple Silicon"
                else:
                    return "Intel Mac"
        elif platform.system() == "Windows":
            return platform.processor()
        else:  # Linux 및 기타
            try:
                with open('/proc/cpuinfo', 'r') as f:
                    for line in f:
                        if line.startswith('model name'):
                            return line.split(':')[1].strip()
            except:
                pass
            return platform.processor()

    def load_model(self):
        """YOLO 모델 로드"""
        try:
            # 라벨 로드
            labels_path = os.path.join(self.models_dir, "coco.names")
            if os.path.exists(labels_path):
                with open(labels_path, 'r') as f:
                    self.labels = [line.strip() for line in f.readlines()]
                # 번호판 클래스 추가 (COCO에는 없음)
                if "license plate" not in self.labels:
                    self.labels.append("license plate")
                logger.debug(f"class label loaded: {len(self.labels)} classes")
            else:
                # 기본 COCO 라벨
                self.labels = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck",
                               "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
                               "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
                               "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
                               "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
                               "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
                               "banana",
                               "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
                               "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop",
                               "mouse",
                               "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
                               "refrigerator",
                               "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
                               "license plate"]
                logger.debug("using basic class label")

            # 관심 클래스 ID 설정
            self.person_id = self.labels.index("person") if "person" in self.labels else -1
            vehicle_classes = ["car", "truck", "bus", "motorbike"]
            self.vehicle_ids = [self.labels.index(cls) for cls in vehicle_classes if cls in self.labels]
            self.plate_id = self.labels.index("license plate") if "license plate" in self.labels else -1

            logger.debug(f"person class ID: {self.person_id}")
            logger.debug(f"car class ID: {self.vehicle_ids}")
            logger.debug(f"license plate class ID: {self.plate_id}")

            # YOLO 모델 로드 (우선순위 순)
            model_candidates = [
                # 표준 YOLOv3
                {"cfg": os.environ.get('YOLO3_SCALE'), "weights": os.environ.get('YOLO3_WEIGHT')},
                # 더 빠른 YOLOv3-tiny
                {"cfg": os.environ.get('YOLO3T_SCALE'), "weights": os.environ.get('YOLO3T_WEIGHT')}
            ]

            # 사용 가능한 모델 찾기
            model_found = False
            for model in model_candidates:
                cfg_path = os.path.join(self.models_dir, model["cfg"])
                weights_path = os.path.join(self.models_dir, model["weights"])

                if os.path.exists(cfg_path) and os.path.exists(weights_path):
                    logger.debug(f"model to use: {cfg_path} + {weights_path}")

                    # YOLO 모델 로드
                    self.net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)

                    # CPU 유형에 따른 최적화 설정
                    self._set_dnn_backend()

                    # 출력 레이어 이름 가져오기
                    layer_names = self.net.getLayerNames()
                    try:
                        # OpenCV 4.5.4 이상
                        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
                    except:
                        # OpenCV 4.5.3 이하
                        self.output_layers = [layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]

                    model_found = True
                    break

            if not model_found:
                logger.debug("Cannot find YOLO model file. use --download option.")
                return False

            logger.info("Model loaded")
            return True

        except Exception as e:
            logger.error(f"Error occurred while loading model: {e}")
            return False

    def _set_dnn_backend(self):
        """시스템 환경에 따른 DNN 백엔드 설정"""
        try:
            # 1. CUDA 지원 확인 (NVIDIA GPU가 있는 경우)
            use_cuda = False
            if cv2.__version__ >= '4.2.0':
                if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                    logger.debug("detected NVIDIA GPU / CUDA support.")
                    try:
                        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                        logger.debug("CUDA backend, target setting complete.")
                        use_cuda = True
                    except:
                        logger.debug("CUDA backend, target setting failed. going to try alternative method.")

            # 2. CUDA 사용이 불가능한 경우
            if not use_cuda:
                # 2-1. Intel CPU 최적화 (OpenVINO)
                if "Intel" in self.cpu_info:
                    try:
                        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
                        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                        logger.debug("Intel CPU Detected, Use OpenVINO Backend")
                    except:
                        logger.debug("Cannot Use OpenVINO Backend. Use OpenCV Basic Backend.")
                        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

                # 2-2. Apple Silicon (Metal 성능 컨트롤러)
                elif "Apple" in self.cpu_info and "Silicon" in self.cpu_info:
                    # macOS에서는 OpenCV DNN_BACKEND_OPENCV가 최적화되어 있음
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    logger.debug("Apple Silicon Detected, Use Optimized OpenCV Backend")

                # 2-3. 기타 CPU (기본 OpenCV 백엔드)
                else:
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    logger.debug("Use OpenCV Basic Backend.")

        except Exception as e:
            logger.debug(f"Error Occured while Setting DNN Backend: {e}")
            logger.debug("Use OpenCV Basic Backend.")
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect_objects(self, image):
        """YOLO를 사용하여 이미지에서 객체 감지"""
        if self.net is None:
            logger.debug("Model Not Loaded. call function load_model()")
            return []

        height, width, _ = image.shape

        # 이미지 전처리
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (self.input_width, self.input_height),
                                     [0, 0, 0], swapRB=True, crop=False)
        self.net.setInput(blob)

        # 객체 감지 실행
        start_time = time.time()
        layer_outputs = self.net.forward(self.output_layers)

        # 결과 처리
        boxes = []
        confidences = []
        class_ids = []

        for output in layer_outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > self.conf_threshold:
                    # 바운딩 박스 좌표 계산
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)

                    # 좌상단 좌표 계산
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)

                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # NMS(Non-Maximum Suppression) 적용
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)

        detected_objects = []
        if len(indices) > 0:
            indices = indices.flatten()
            for i in indices:
                detected_objects.append((class_ids[i], confidences[i], boxes[i]))

        return detected_objects

    def detect_plates_and_persons(self, image):
        """번호판과 사람을 모두 감지"""
        height, width, _ = image.shape

        # 감지 결과 저장용
        plates = []
        persons = []

        # YOLO 모델로 객체 감지
        detected_objects = self.detect_objects(image)

        # 차량, 번호판, 사람 구분
        vehicles = []

        for obj in detected_objects:
            class_id, confidence, box = obj

            # 사람 감지
            if class_id == self.person_id:
                x, y, w, h = box
                persons.append(
                    {
                        "confidence": confidence,
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h
                    }
                )

            # 직접적인 번호판 감지
            elif class_id == self.plate_id:
                x, y, w, h = box
                plates.append(
                    {
                        "confidence": confidence,
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h
                    }
                )

            # 차량 감지 (추후 번호판 검색용)
            elif class_id in self.vehicle_ids:
                vehicles.append(obj)

        # 차량 내 번호판 영역 추가 감지 (윤곽선 기반)
        if len(vehicles) > 0:
            plate_candidates = self._detect_plates_by_contour(image, vehicles)
            plates.extend(plate_candidates)

        # # 번호판 중복 제거
        # if len(plates) > 1:
        #     plates = self._remove_duplicates(plates)

        return plates, persons

    def _detect_plates_by_contour(self, image, vehicles):
        """윤곽선 기반 번호판 감지 (한국 번호판 형태 특화)"""
        height, width, _ = image.shape
        detected_plates = []

        # 한국 번호판 특성
        korean_ratio_min = 1.8
        korean_ratio_max = 4.5

        for _, _, vehicle_box in vehicles:
            vx, vy, vw, vh = vehicle_box

            # 차량 ROI 추출
            roi_x = max(0, vx - int(vw * 0.05))
            roi_y = max(0, vy - int(vh * 0.05))
            roi_w = min(width - roi_x, vw + int(vw * 0.1))
            roi_h = min(height - roi_y, vh + int(vh * 0.1))

            roi = image[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
            if roi.size == 0:
                continue

            # 그레이스케일 변환
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

            # 이진화 (한국 번호판은 흰색 배경에 검은색 글자)
            _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

            # 모폴로지 연산으로 노이즈 제거
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            # 윤곽선 찾기
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                # 윤곽선 면적이 너무 작으면 건너뛰기
                if cv2.contourArea(cnt) < 100:
                    continue

                # 윤곽선을 감싸는 직사각형
                x, y, w, h = cv2.boundingRect(cnt)

                # 번호판 후보 필터링
                ratio = w / h
                if korean_ratio_min <= ratio <= korean_ratio_max:
                    # 추가 검증: 윤곽선 내 텍스트 특성 체크
                    # 한국 번호판은 숫자와 한글이 일정 간격으로 배치됨
                    roi_plate = binary[y:y + h, x:x + w]
                    if roi_plate.size == 0:
                        continue

                    # 수직 프로젝션 (텍스트 영역 검증)
                    v_proj = np.sum(roi_plate == 0, axis=0) / h
                    # 글자 영역이 있는지 확인 (검은색 픽셀 비율)
                    char_regions = np.sum(v_proj > 0.2) / w

                    if 0.3 <= char_regions <= 0.8:  # 글자 영역이 적절하게 분포
                        # ROI 좌표를 원본 이미지 좌표로 변환
                        abs_x = roi_x + x
                        abs_y = roi_y + y
                        detected_plates.append(
                            {
                                "confidence": 0.6,
                                "x": abs_x,
                                "y": abs_y,
                                "w": w,
                                "h": h
                            }
                        )

            # 추가 접근법: 에지 검출 기반
            edges = cv2.Canny(gray, 100, 200)
            contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            # 사각형 형태 검출 (번호판 형태)
            for cnt in contours:
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

                # 사각형에 가까운 형태만 선택
                if 4 <= len(approx) <= 6:
                    x, y, w, h = cv2.boundingRect(cnt)

                    # 번호판 비율 검사
                    ratio = w / h
                    if korean_ratio_min <= ratio <= korean_ratio_max and w > 60 and h > 20:
                        # ROI 좌표를 원본 이미지 좌표로 변환
                        abs_x = roi_x + x
                        abs_y = roi_y + y
                        detected_plates.append(
                            {
                                "confidence": 0.5,
                                "x": abs_x,
                                "y": abs_y,
                                "w": w,
                                "h": h
                            }
                        )

        return detected_plates

    def _remove_duplicates(self, regions):
        """중복 감지된 영역 제거 (NMS 적용)"""
        if len(regions) <= 1:
            return regions

        # NMS용 데이터 변환
        region_boxes = []  # [x1, y1, x2, y2] 형식
        region_scores = []

        for conf, x, y, w, h in regions:
            region_boxes.append([x, y, x + w, y + h])
            region_scores.append(conf)

        # OpenCV NMS 적용
        indices = cv2.dnn.NMSBoxes(
            [tuple(box) for box in region_boxes],
            region_scores,
            0.3, 0.4
        ).flatten()

        # 필터링된 결과 반환
        filtered_regions = [regions[i] for i in indices]
        return filtered_regions

    def anonymize_image(self, image, plates=None, persons=None, method="mosaic", strength=15):
        """이미지 내 번호판과 사람 영역 익명화 처리"""
        if image is None or len(image.shape) < 3:
            logger.error("invalid Image")
            return image

        result = image.copy()
        img_h, img_w = image.shape[:2]

        # 번호판 익명화
        if plates:
            for _, x, y, w, h in plates:
                # 이미지 경계 확인 및 조정
                x, y = max(0, x), max(0, y)

                # 번호판이 이미지 영역을 벗어나면 건너뛰기
                if x >= img_w or y >= img_h:
                    continue

                # 폭과 높이가 이미지 경계를 넘지 않도록 조정
                w = min(img_w - x, w)
                h = min(img_h - y, h)

                # 폭이나 높이가 0 이하면 건너뛰기
                if w <= 0 or h <= 0:
                    continue

                # 번호판 영역 추출
                roi = result[y:y + h, x:x + w]

                # 익명화 처리 적용
                roi = self._apply_anonymization(roi, method, strength)

                # 처리된 ROI 적용
                result[y:y + h, x:x + w] = roi

                # 번호판 영역 표시 (빨간색 테두리)
                cv2.rectangle(result, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # 사람 익명화
        if persons:
            for _, x, y, w, h in persons:
                # 이미지 경계 확인 및 조정
                x, y = max(0, x), max(0, y)

                # 영역이 이미지를 벗어나면 건너뛰기
                if x >= img_w or y >= img_h:
                    continue

                # 폭과 높이가 이미지 경계를 넘지 않도록 조정
                w = min(img_w - x, w)
                h = min(img_h - y, h)

                # 폭이나 높이가 0 이하면 건너뛰기
                if w <= 0 or h <= 0:
                    continue

                # 사람 영역 추출 (얼굴 부분만 처리할 수도 있음)
                # 여기서는 전체 사람을 처리하지만, 얼굴 영역만 찾아 처리하는 것도 가능
                roi = result[y:y + h, x:x + w]

                # 사람 영역 익명화 처리
                roi = self._apply_anonymization(roi, method, strength)

                # 처리된 ROI 적용
                result[y:y + h, x:x + w] = roi

                # 사람 영역 표시 (파란색 테두리)
                cv2.rectangle(result, (x, y), (x + w, y + h), (255, 0, 0), 2)

        return result

    def _apply_anonymization(self, roi, method="mosaic", strength=15):
        """익명화 방법 적용 (모자이크, 블러, 블랙아웃)"""
        try:
            h, w = roi.shape[:2]

            if method == "mosaic":
                # 모자이크 처리
                s = max(1, strength)  # 0으로 나누는 것 방지

                # 최소 크기 보장 (0이 되지 않도록)
                min_size_w = max(1, w // s)
                min_size_h = max(1, h // s)

                try:
                    # 축소 후 확대로 모자이크 효과 생성
                    small = cv2.resize(roi, (min_size_w, min_size_h), interpolation=cv2.INTER_LINEAR)
                    roi = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
                except cv2.error as e:
                    logger.error(f"OpenCV Mosaic Error: {e}")
                    # 오류 발생 시 간단한 대체 모자이크 방법 적용
                    factor = max(1, min(w, h) // 10)  # 적절한 모자이크 크기 계산
                    for i in range(0, h, factor):
                        for j in range(0, w, factor):
                            block_h = min(factor, h - i)
                            block_w = min(factor, w - j)
                            if block_h > 0 and block_w > 0:
                                roi[i:i + block_h, j:j + block_w] = roi[i, j]

            elif method == "blur":
                # 가우시안 블러 처리 - 커널 크기는 항상 홀수여야 함
                kernel_size = max(3, strength)
                if kernel_size % 2 == 0:
                    kernel_size += 1
                roi = cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)

            elif method == "blackout":
                # 검은색으로 가리기
                roi.fill(0)

            return roi

        except Exception as e:
            logger.error(f"Anonymization Error: {e}")
            return roi

    def process_image(self, image_path, output_path=None, anonymize_method="mosaic", anonymize_strength=15,
                      anonymize_plates=True, anonymize_persons=True):
        """이미지 처리 메인 함수"""
        try:
            # 이미지 로드
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Error: Cannot load image: {image_path}")
                return None

            # 출력 경로 설정
            if output_path is None:
                input_path = Path(image_path)
                output_path = str(input_path.parent / f"{input_path.stem}_anonymized{input_path.suffix}")

            # 모델 로드 (필요한 경우)
            if self.net is None:
                if not self.load_model():
                    logger.error("Model load Failed.")
                    return None

            # 번호판과 사람 감지
            start_time = time.time()
            plates, persons = self.detect_plates_and_persons(image)
            detection_time = time.time() - start_time

            logger.debug(f"YOLOv3 Anonymization Completed: {image_path}")
            logger.debug(f"- Detected License Plate: {len(plates)}")
            logger.debug(f"- Detected Person: {len(persons)}")
            logger.debug(f"- Detection Time: {detection_time:.3f}초")

            return plates, persons

        except Exception as e:
            logger.error(f"Error occurred when processing Image: {e}")
            return None