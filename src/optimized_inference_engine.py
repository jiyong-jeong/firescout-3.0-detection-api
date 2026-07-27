"""
Optimized Inference Engine with Non-blocking Architecture
Minimizes blocking operations for better performance
"""
import asyncio
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import threading
import queue
import torch
import math
import numpy as np
from PIL import Image
import io
import os
import cv2
from src.logger import inference_logger as logger, log_inference
from src.config_manager import InferenceConfig, AnonymizationConfig
from src.onnx_detector import ONNXDetector
from src.platform_detector import get_platform_detector
from src.inference_engine import Detection, InferenceResult


class ModelPool:
    """
    Model pool for parallel inference without blocking
    Pre-loads multiple model instances to avoid contention
    """
    
    def __init__(self, model_path: str, device: str, pool_size: int = 2):
        self.model_path = model_path
        self.device = device
        self.pool_size = pool_size
        self.models = queue.Queue(maxsize=pool_size)
        self._lock = threading.Lock()
        self._initialized = False
        
    def initialize(self):
        """Initialize model pool"""
        with self._lock:
            if self._initialized:
                return
            
            logger.info(f"Initializing model pool with {self.pool_size} instances")
            
            for i in range(self.pool_size):
                model = ONNXDetector(type="fire", model_path=self.model_path)
                
                # Warm up model with dummy inference
                self._warmup_model(model)
                
                self.models.put(model)
                logger.info(f"Model instance {i+1}/{self.pool_size} ready")
            
            self._initialized = True
    
    def _warmup_model(self, model):
        """Warm up model to avoid first-inference delay"""
        try:
            test_img = Image.fromarray(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))
            test_img.save("test_img.jpg")
            test_img_matlike = cv2.imread("test_img.jpg")
            results = model.predict(test_img_matlike, conf_threshold=0.01)
            os.remove("test_img.jpg")
            logger.debug("Model warmup completed")
        except Exception as e:
            logger.info(f"Model warmup failed: {e}")
    
    def acquire(self, timeout: float = 30.0) -> ONNXDetector:
        """Acquire a model from pool"""
        try:
            return self.models.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError("No available models in pool")
    
    def release(self, model: ONNXDetector):
        """Release model back to pool"""
        try:
            self.models.put_nowait(model)
        except queue.Full:
            logger.error("Model pool is full, this should not happen")


class OptimizedInferenceEngine:
    """
    Optimized inference engine with non-blocking operations
    
    Key optimizations:
    1. Model pooling - Multiple model instances to avoid contention
    2. Image preprocessing in thread pool
    3. Batch processing support
    4. Async result parsing
    5. Memory-mapped temporary files for anonymization
    """
    
    def __init__(
        self,
        inference_config: InferenceConfig,
        anonymization_config: AnonymizationConfig,
        temp_coco_path: str = "",
        temp_plate_path: str = "",
        model_pool_size: int = 2,
        thread_pool_size: int = 4
    ):
        self.inference_config = inference_config
        self.anonymization_config = anonymization_config
        self.platform_detector = get_platform_detector()
        
        # Setup device
        self.device = self._setup_device()
        logger.info(f"Optimized inference engine using device: {self.device}")
        
        # Model pool for parallel inference
        self.model_pool = ModelPool(
            model_path=inference_config.fire_model_path,
            device=self.device,
            pool_size=model_pool_size
        )
        
        # Thread pool for CPU-bound operations
        self.thread_pool = ThreadPoolExecutor(
            max_workers=thread_pool_size,
            thread_name_prefix="inference"
        )
        
        # Anonymization setup
        self.coco_model: Optional[ONNXDetector] = None
        self.plate_model: Optional[ONNXDetector] = None
        self.temp_coco_path = temp_coco_path
        self.temp_plate_path = temp_plate_path
        
        # Performance settings
        self._setup_performance_optimizations()
        
        # Preprocessing cache
        self._preprocessing_cache = {}
        self._cache_lock = threading.Lock()
    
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
                # Enable TF32 for better performance on Ampere GPUs
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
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
            # Enable cuDNN autotuner
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
            # Memory optimization
            if hw_info.gpu_devices:
                gpu_memory_mb = hw_info.gpu_devices[0].get('memory_mb', 4096)
                if gpu_memory_mb < 4096:
                    torch.cuda.set_per_process_memory_fraction(0.8)
        
        # CPU optimizations
        elif self.device == "cpu":
            # Set thread count
            torch.set_num_threads(min(8, hw_info.cpu_cores))
            # Enable MKL optimizations
            torch.set_num_interop_threads(2)
    
    async def initialize(self):
        """Async initialization of models"""
        # Initialize model pool in background
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.thread_pool, self.model_pool.initialize)
        
        # Load anonymization model if needed
        if self.anonymization_config.enabled:
            await self._load_anonymization_model()
    
    async def _load_anonymization_model(self):
        """Load anonymization model asynchronously"""
        loop = asyncio.get_event_loop()
        
        def load_sync():
            logger.info("Loading anonymization models")
            self.coco_model = ONNXDetector(type="coco", model_path=self.temp_coco_path)
            self.plate_model = ONNXDetector(type="plate", model_path=self.temp_plate_path)
            return self.coco_model is not None and self.plate_model is not None
        
        success = await loop.run_in_executor(self.thread_pool, load_sync)
        if not success:
            logger.info("Failed to load anonymization model")
            self.coco_model = None
            self.plate_model = None
        else:
            logger.info("Anonymization model loaded successfully")
    
    async def process_image(
        self,
        img: cv2.typing.MatLike,
        run_anonymization: bool = True
    ) -> InferenceResult:
        """
        Process image with minimal blocking
        """
        # Start timing
        start_time = time.time()

        shape, inpt, scale_factor, offset = await self._preprocess_image_async(img)

        # Run detection and anonymization in parallel
        tasks = []
        
        # Fire/smoke detection task
        detection_task = asyncio.create_task(
            self._detect_fire_smoke_async(shape, inpt, scale_factor, offset)
        )
        tasks.append(detection_task)
        
        # Anonymization task (if needed)
        anon_task = None
        if run_anonymization and self.anonymization_config.enabled and self.coco_model and self.plate_model:
            anon_task = asyncio.create_task(
                self._detect_credentials_async(shape, inpt, scale_factor, offset)
            )
            tasks.append(anon_task)
        
        # Wait for all tasks
        results = await asyncio.gather(*tasks)
        
        # Parse results
        fire_detections, smoke_detections = results[0]
        person_detections = []
        plate_detections = []
        anon_time = 0
        
        if anon_task:
            person_detections, plate_detections = results[1]
            anon_time = int((time.time() - start_time) * 1000) - int((time.time() - start_time) * 1000)
        
        # Calculate metrics
        total_time = int((time.time() - start_time) * 1000)
        fire_time = total_time - anon_time
        
        # Calculate confidences
        fire_confidence = max((d.confidence for d in fire_detections), default=0.0)
        smoke_confidence = max((d.confidence for d in smoke_detections), default=0.0)
        
        # Log results
        log_inference(
            model="fire_detection_optimized",
            inference_time=fire_time,
            detections={
                "fire": len(fire_detections),
                "smoke": len(smoke_detections)
            },
            device=self.device,
            max_fire_confidence=fire_confidence,
            max_smoke_confidence=smoke_confidence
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

    async def _preprocess_image_async(self, img, target_long_size=640, stride=32):
        """Preprocess image asynchronously"""
        loop = asyncio.get_event_loop()

        def preprocess(ori_img):
            shape = ori_img.shape[:2]
            img_h, img_w, _ = ori_img.shape
            longside = max(img_h, img_w)
            scale_factor = target_long_size / longside
            scale_factor = min(scale_factor, 1.0)  # target_long_size보다 작은 경우 upscale X

            # aspect ratio 맞춰서 resize
            resized_h = int(round(img_h * scale_factor))
            resized_w = int(round(img_w * scale_factor))
            img = cv2.resize(ori_img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

            # stride에 맞춰서 패딩
            total_padding_h = (math.ceil(resized_h / stride) * stride) - resized_h
            total_padding_w = (math.ceil(resized_w / stride) * stride) - resized_w

            side_padding_h = total_padding_h / 2
            side_padding_w = total_padding_w / 2

            top, bottom = int(round(side_padding_h - 0.1)), int(round(side_padding_h + 0.1))
            left, right = int(round(side_padding_w - 0.1)), int(round(side_padding_w + 0.1))

            img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            return shape, img, scale_factor, (left, top)

        return await loop.run_in_executor(self.thread_pool, preprocess, img)
    
    async def _detect_fire_smoke_async(self, shape, inpt, scale_factor, offset) -> Tuple[List[Detection], List[Detection]]:
        """Run fire/smoke detection asynchronously with model pool"""
        loop = asyncio.get_event_loop()
        
        def run_detection():
            # Acquire model from pool
            model = self.model_pool.acquire()
            try:
                # Run inference
                results = model.predict_without_inpt(shape, self.inference_config.conf_threshold, inpt, scale_factor, offset)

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
                
            finally:
                # Always release model back to pool
                self.model_pool.release(model)
        
        return await loop.run_in_executor(None, run_detection)
    
    async def _detect_credentials_async(self, shape, inpt, scale_factor, offset) -> Tuple[List[Detection], List[Detection]]:
        """Run anonymization detection asynchronously"""
        if not self.coco_model or not self.plate_model:
            return [], []
        
        loop = asyncio.get_event_loop()
        
        # Use memory-mapped temp file for better performance
        import tempfile
        import mmap
        
        def run_anonymization(shape, inpt, scale_factor, offset):
            plate_result = self.plate_model.predict_without_inpt(shape, 0.01, inpt, scale_factor, offset)
            coco_result = self.coco_model.predict_without_inpt(shape, 0.01, inpt, scale_factor, offset)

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
                        confidence=round(p['score'], 2),
                        bbox=(xmin, ymin, xmax - xmin, ymax - ymin)
                    )
                )

            for p in plates:
                xmin, ymin, xmax, ymax = p['box']
                plate_detections.append(
                    Detection(
                        class_name='plate',
                        confidence=round(p['score'], 2),
                        bbox=(xmin, ymin, xmax - xmin, ymax - ymin)
                    )
                )
            return person_detections, plate_detections

        return await loop.run_in_executor(self.thread_pool, run_anonymization, shape, inpt, scale_factor, offset)
    
    def cleanup(self):
        """Cleanup resources"""
        # Shutdown thread pool
        self.thread_pool.shutdown(wait=True)
        
        # Clear cache
        with self._cache_lock:
            self._preprocessing_cache.clear()
        
        # Clear models
        while not self.model_pool.models.empty():
            try:
                model = self.model_pool.models.get_nowait()
                del model
            except queue.Empty:
                break
        
        # Clear CUDA cache
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


class BatchInferenceEngine(OptimizedInferenceEngine):
    """
    Batch processing extension for even better throughput
    Accumulates requests and processes them in batches
    """
    
    def __init__(self, *args, batch_size: int = 8, batch_timeout: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout
        self.batch_queue = asyncio.Queue(maxsize=batch_size * 2)
        self.batch_processor_task = None
    
    async def initialize(self):
        """Initialize with batch processor"""
        await super().initialize()
        # Start batch processor
        self.batch_processor_task = asyncio.create_task(self._batch_processor())
    
    async def process_image_batch(self, image_data: bytes) -> InferenceResult:
        """Add image to batch queue"""
        future = asyncio.Future()
        await self.batch_queue.put((image_data, future))
        return await future
    
    async def _batch_processor(self):
        """Process images in batches"""
        while True:
            batch = []
            futures = []
            
            # Collect batch
            try:
                # Wait for first item
                image_data, future = await asyncio.wait_for(
                    self.batch_queue.get(),
                    timeout=1.0
                )
                batch.append(image_data)
                futures.append(future)
                
                # Collect more items up to batch size
                deadline = time.time() + self.batch_timeout
                while len(batch) < self.batch_size and time.time() < deadline:
                    try:
                        image_data, future = await asyncio.wait_for(
                            self.batch_queue.get(),
                            timeout=max(0.001, deadline - time.time())
                        )
                        batch.append(image_data)
                        futures.append(future)
                    except asyncio.TimeoutError:
                        break
                
                # Process batch
                if batch:
                    logger.debug(f"Processing batch of {len(batch)} images")
                    results = await self._process_batch(batch)
                    
                    # Return results
                    for future, result in zip(futures, results):
                        future.set_result(result)
                        
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Batch processor error: {e}")
                # Set error on all futures
                for future in futures:
                    if not future.done():
                        future.set_exception(e)
    
    async def _process_batch(self, image_batch: List[bytes]) -> List[InferenceResult]:
        """Process a batch of images efficiently"""
        # TODO: Implement actual batch processing
        # For now, process sequentially (but this can be optimized)
        tasks = [self.process_image(img_data) for img_data in image_batch]
        return await asyncio.gather(*tasks)
    
    def cleanup(self):
        """Cleanup with batch processor"""
        if self.batch_processor_task:
            self.batch_processor_task.cancel()
        super().cleanup()