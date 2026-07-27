"""
Unified Inference Engine
Handles both fire/smoke detection and anonymization with platform optimizations
"""
import asyncio
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import cv2
from src.detection_types import Detection, InferenceResult
from src.logging_object import InferenceLoggingDataObject
import torch
import numpy as np
from PIL import Image
import io
import math
from src.logger import inference_logger as logger, log_inference
from src.config_manager import InferenceConfig, AnonymizationConfig
from src.onnx_detector import ONNXDetector
from src.fs_yolo_detector import FSYoloONNXDetector
from src.platform_detector import get_platform_detector
from src.metrics_manager import get_metrics_manager

class InferenceEngine:
    """Unified inference engine with platform optimizations"""
    
    def __init__(
        self,
        inference_config: InferenceConfig,
        anonymization_config: AnonymizationConfig,
        temp_path: str = ""
    ):
        self.inference_config = inference_config
        self.anonymization_config = anonymization_config
        self.platform_detector = get_platform_detector()
        
        # Determine actual device to use
        self.device = self._setup_device()
        logger.info(f"Inference engine using device: {self.device}")
        
        # Load models
        self.fire_model: Optional[FSYoloONNXDetector] = None
        self.coco_model: Optional[ONNXDetector] = None
        self.plate_model: Optional[ONNXDetector] = None
        self.temp_path = temp_path
        
        # Performance settings
        self._setup_performance_optimizations()
        
    def _setup_device(self) -> str:
        """Setup and validate device"""
        device = self.inference_config.device
        
        if device == "auto":
            device = self.platform_detector.get_optimal_device()
        
        # Validate device availability
        if device == "cuda":
            if not torch.cuda.is_available():
                logger.info("CUDA requested but not available, using CPU")
                device = "cpu"
            else:
                logger.info(f"CUDA device: {torch.cuda.get_device_name()}")
        elif device == "mps":
            if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                logger.info("MPS requested but not available, using CPU")
                device = "cpu"
            else:
                logger.info("Using Apple Metal Performance Shaders")
        
        return device
    
    def _setup_performance_optimizations(self):
        """Setup platform-specific performance optimizations"""
        hw_info = self.platform_detector.hardware_info
        
        # CUDA optimizations
        if self.device == "cuda":
            # Enable cuDNN autotuner for better performance
            torch.backends.cudnn.benchmark = True
            
            # Set memory fraction if needed
            if hw_info.gpu_devices:
                gpu_memory_mb = hw_info.gpu_devices[0].get('memory_mb', 4096)
                if gpu_memory_mb < 4096:  # Less than 4GB
                    torch.cuda.set_per_process_memory_fraction(0.8)
        
        # CPU optimizations
        elif self.device == "cpu":
            # Set thread count for CPU inference
            torch.set_num_threads(min(8, hw_info.cpu_cores))
            
            # Intel specific optimizations
            if "intel" in hw_info.cpu_model.lower():
                try:
                    import intel_extension_for_pytorch as ipex
                    logger.info("Intel Extension for PyTorch detected")
                except ImportError:
                    pass
    
    def load_models(self):
        """Load both detection models"""
        # Load fire/smoke detection model
        logger.info(f"Loading fire detection model from {self.inference_config.fire_model_path}")
        self.fire_model = FSYoloONNXDetector(model_path=self.inference_config.fire_model_path, device=self.device)
        
        # Load anonymization model
        if self.anonymization_config.enabled:
            logger.info("Loading anonymization models")
            self.coco_model = ONNXDetector(type="coco", model_path=self.anonymization_config.coco_path)
            self.plate_model = ONNXDetector(type="plate", model_path=self.anonymization_config.plate_path)
    
    async def process_image(
        self,
        img: cv2.typing.MatLike,
        inference_logging_data_object: InferenceLoggingDataObject = None,
        run_anonymization: bool = True,
        fire_threshold: Optional[float] = None,
        smoke_threshold: Optional[float] = None,
        person_threshold: Optional[float] = None,
        plate_threshold: Optional[float] = None
    ) -> InferenceResult:
        """
        Process image through complete pipeline
        
        Args:
            img: cv2 image
            run_anonymization: Whether to run anonymization
            
        Returns:
            Complete inference result
        """

        loop = asyncio.get_event_loop()
        inpt, shape, scale_factor, offset = await loop.run_in_executor(
            None,
            self._preprocess_image,
            img
        )
        # Run fire/smoke detection
        logger.warning(f"Running fire/smoke detection on {self.inference_config.enable}")
        logging_enabled = inference_logging_data_object is not None

        if self.inference_config.enable :
            fire_start = time.time()
            if logging_enabled: inference_logging_data_object.fire_and_smoke_detection_start_timestamp = int(time.time() * 1000)
            fire_detections, smoke_detections = await self._detect_fire_smoke(inpt, shape, scale_factor, offset)
            fire_time = int((time.time() - fire_start) * 1000)
            if logging_enabled: inference_logging_data_object.fire_and_smoke_detection_end_timestamp = int(time.time() * 1000)

            # Record fire detection metrics
            metrics_mgr = get_metrics_manager()
            if metrics_mgr:
                metrics_mgr.record_fire_detection(float(fire_time))
        
            # Calculate max confidences
            fire_confidence = max(
                (d.confidence for d in fire_detections),
                default=0.0
            )
            smoke_confidence = max(
                (d.confidence for d in smoke_detections),
                default=0.0
            )
        else :
            fire_detections = []
            smoke_detections = []
            fire_confidence = 0.0
            smoke_confidence = 0.0
            fire_time = 0
        if logging_enabled:
            inference_logging_data_object.fire_confidence_ai_box = fire_confidence if fire_confidence is not None else 0.0
            inference_logging_data_object.smoke_confidence_ai_box = smoke_confidence if smoke_confidence is not None else 0.0
        
        # Run anonymization if needed
        person_detections = []
        plate_detections = []
        anon_time = 0
        
        if (fire_threshold is not None and fire_confidence < fire_threshold) and \
              (smoke_threshold is not None and smoke_confidence < smoke_threshold): 
            run_anonymization = False
            
        
        if run_anonymization and self.anonymization_config.enabled and self.coco_model and self.plate_model:
            anon_start = time.time()
            person_detections, plate_detections = await self._detect_credentials(inpt, shape, scale_factor, offset, inference_logging_data_object)
            anon_time = int((time.time() - anon_start) * 1000)
            person_confidence = max(
                (d.confidence for d in person_detections),
                default=0.0
            )
            plate_confidence = max(
                (d.confidence for d in plate_detections),
                default=0.0
            )
            
            if (person_threshold is not None and person_confidence < person_threshold) :
                person_detections = []
            if (plate_threshold is not None and plate_confidence < plate_threshold) :
                plate_detections = []
            
            if logging_enabled:
                inference_logging_data_object.person_confidence_ai_box = person_confidence
                inference_logging_data_object.plate_confidence_ai_box = plate_confidence
        
        # Log inference results
        log_inference(
            model="fire_detection",
            inference_time=fire_time,
            detections={
                "fire": len(fire_detections),
                "smoke": len(smoke_detections)
            },
            device=self.device,
            max_fire_confidence=fire_confidence,
            max_smoke_confidence=smoke_confidence
        )
        
        if anon_time > 0:
            log_inference(
                model="anonymization",
                inference_time=anon_time,
                detections={
                    "person": len(person_detections),
                    "plate": len(plate_detections)
                },
                device="cpu"  # Anonymization runs on CPU
            )
        
        return InferenceResult(
            fire_detections=fire_detections,
            smoke_detections=smoke_detections,
            person_detections=person_detections,
            plate_detections=plate_detections,
            fire_confidence=fire_confidence,
            smoke_confidence=smoke_confidence,
            inference_time_ms=fire_time,
            anonymization_time_ms=anon_time,
            device_used=self.device
        )
    
    async def _detect_fire_smoke(self, inpt, shape, scale_factor, offset) -> Tuple[List[Detection], List[Detection]]:
        """Run fire/smoke detection"""
        if not self.fire_model:
            raise RuntimeError("Fire detection model not loaded")
        
        # Run inference
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            self._run_yolo_inference,
            inpt, shape, scale_factor, offset
        )
        
        # Parse results
        fire_detections = []
        smoke_detections = []

        for r in results:
            xmin, ymin, xmax, ymax = r['box']

            if r['label'].lower() == 'fire':
                detection = Detection(
                    class_name='fire',
                    confidence=r['score'],
                    bbox=(xmin, ymin, xmax - xmin, ymax - ymin)
                )
                fire_detections.append(detection)
            elif r['label'].lower() == 'smoke':
                detection = Detection(
                    class_name='smoke',
                    confidence=r['score'],
                    bbox=(xmin, ymin, xmax - xmin, ymax - ymin)
                )
                smoke_detections.append(detection)
        
        return fire_detections, smoke_detections

    def _preprocess_image(self, img, target_long_size=640, stride=32):
        shape = img.shape[:2]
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

        return img, shape, scale_factor, (left, top)

    def _run_yolo_inference(self, inpt, shape, scale_factor, offset):
        """Synchronous YOLO inference"""
        return self.fire_model.predict_without_inpt(shape, self.inference_config.conf_threshold, inpt, scale_factor, offset)
    
    async def _detect_credentials(self, inpt, shape, scale_factor, offset, inference_logging_data_object) -> Tuple[List[Detection], List[Detection]]:
        """Run person/plate detection for anonymization"""
        if not self.plate_model or not self.coco_model:
            return [], []
        logging_enabled = inference_logging_data_object is not None

        try:
            # Run detection
            loop = asyncio.get_event_loop()
            plate_start = time.time()
            if logging_enabled: inference_logging_data_object.anonymization_plate_start_timestamp = int(time.time() * 1000)
            plate_result = await loop.run_in_executor(
                None,
                self.plate_model.predict_without_inpt,
                shape, self.inference_config.conf_threshold, inpt, scale_factor, offset
            )
            plate_time_ms = (time.time() - plate_start) * 1000
            if logging_enabled:
                inference_logging_data_object.anonymization_plate_end_timestamp = int(time.time() * 1000)
                inference_logging_data_object.anonymization_human_start_timestamp = int(time.time() * 1000)

            human_start = time.time()
            coco_result = await loop.run_in_executor(
                None,
                self.coco_model.predict_without_inpt,
                shape, self.inference_config.conf_threshold, inpt, scale_factor, offset
            )
            human_time_ms = (time.time() - human_start) * 1000
            if logging_enabled: inference_logging_data_object.anonymization_human_end_timestamp = int(time.time() * 1000)

            # Record plate and human detection metrics
            metrics_mgr = get_metrics_manager()
            if metrics_mgr:
                metrics_mgr.record_plate_detection(plate_time_ms)
                metrics_mgr.record_human_detection(human_time_ms)
            
            # Handle None result
            if coco_result is None or plate_result is None:
                logger.info("Anonymization returned None, using empty lists")
                return [], []
            
            plates, persons = plate_result, coco_result

            person_detections = []
            plate_detections = []

            # Convert to Detection objects
            for p in persons:
                xmin, ymin, xmax, ymax = p['box']
                person_detections.append(
                    Detection(
                        class_name='person',
                        confidence= round(p['score'], 2),
                        bbox=(xmin, ymin, xmax - xmin, ymax - ymin)
                    )
                )

            for p in plates:
                xmin, ymin, xmax, ymax = p['box']
                plate_detections.append(
                    Detection(
                        class_name='plate',
                        confidence= round(p['score'], 2),
                        bbox=(xmin, ymin, xmax - xmin, ymax - ymin)
                    )
                )
            
            return person_detections, plate_detections
            
        except Exception as e:
            logger.error(f"Error in credential detection: {e}")
            return [], []
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        info = {
            'device': self.device,
            'platform': self.platform_detector.hardware_info.platform.value,
            'gpu_type': self.platform_detector.hardware_info.gpu_type.value
        }
        
        if self.fire_model:
            info['fire_model'] = {
                'path': self.inference_config.fire_model_path,
                'classes': list(self.fire_model.cls_name),
                'image_size': self.inference_config.image_size
            }
        
        if self.coco_model and self.plate_model:
            info['anonymization'] = {
                'enabled': True,
                'blur_method': self.anonymization_config.blur_method
            }
        
        return info
    
    def cleanup(self):
        """Cleanup resources"""
        # Clear CUDA cache if using GPU
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        # Clear models
        self.fire_model = None
        self.coco_model = None
        self.plate_model = None