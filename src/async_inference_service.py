"""
Asynchronous Inference Service
Provides immediate response with task tracking for long-running inference operations
"""
import asyncio
import uuid
import time
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta
import cv2
import numpy
import json

from src.logger import logger
from src.inference_engine import InferenceEngine, InferenceResult
from src.cloud_service import CloudService, CloudEvent
from src.logging_object import InferenceLoggingDataObject


class TaskStatus(Enum):
    """Task status enumeration"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    EXPIRED = "expired"


@dataclass
class InferenceTask:
    """Represents an inference task"""
    task_id: str
    camera_uuid: str
    filename: str
    image_data: bytes
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[InferenceResult] = None
    error: Optional[str] = None
    cloud_sent: bool = False
    inference_logging_data_object: Optional[InferenceLoggingDataObject] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response"""
        return {
            "task_id": self.task_id,
            "camera_uuid": self.camera_uuid,
            "filename": self.filename,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "processing_time_ms": self._get_processing_time(),
            "result": self.result.to_dict() if self.result else None,
            "error": self.error,
            "cloud_sent": self.cloud_sent,
            "inference_logging_data_object": self.inference_logging_data_object.to_dict() if self.inference_logging_data_object else None
        }
    
    def _get_processing_time(self) -> Optional[int]:
        """Get processing time in milliseconds"""
        if self.started_at and self.completed_at:
            delta = self.completed_at - self.started_at
            return int(delta.total_seconds() * 1000)
        return None


class AsyncInferenceService:
    """
    Asynchronous inference service with task queue and result caching
    """
    
    def __init__(
        self,
        inference_engine: InferenceEngine,
        cloud_service: Optional[CloudService] = None,
        max_queue_size: int = 100,
        max_workers: int = 4,
        task_ttl_minutes: int = 5
    ):
        self.inference_engine = inference_engine
        self.cloud_service = cloud_service
        self.max_queue_size = max_queue_size
        self.max_workers = max_workers
        self.task_ttl = timedelta(minutes=task_ttl_minutes)
        
        # Task storage
        self.tasks: Dict[str, InferenceTask] = {}
        self.task_queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)
        
        # Worker management
        self.workers = []
        self.running = False
        
        # Statistics
        self.stats = {
            "total_tasks": 0,
            "completed_tasks": 0,
            "failed_tasks": 0,
            "avg_processing_time_ms": 0,
            "queue_size": 0
        }
    
    async def start(self):
        """Start the async inference service"""
        if self.running:
            return
        
        self.running = True
        logger.info(f"Starting async inference service with {self.max_workers} workers")
        
        # Start worker tasks
        for i in range(self.max_workers):
            worker = asyncio.create_task(self._worker(f"worker-{i}"))
            self.workers.append(worker)
        
        # Start cleanup task
        asyncio.create_task(self._cleanup_expired_tasks())
    
    async def stop(self):
        """Stop the async inference service"""
        logger.info("Stopping async inference service")
        self.running = False
        
        # Cancel all workers
        for worker in self.workers:
            worker.cancel()
        
        # Wait for workers to finish
        await asyncio.gather(*self.workers, return_exceptions=True)
        self.workers.clear()
    
    async def submit_task(
        self,
        inference_logging_data_object: InferenceLoggingDataObject,
        filename: str,
        image_data: bytes,
        send_to_cloud: bool = True,
        priority: int = 0
    ) -> str:
        """
        Submit an inference task and return immediately with task ID
        
        Args:
            camera_uuid: Camera identifier
            filename: Image filename
            image_data: Raw image data
            send_to_cloud: Whether to send results to cloud
            priority: Task priority (higher = more priority)
            
        Returns:
            Task ID for tracking
        """
        # Generate task ID
        task_id = str(uuid.uuid4())
        inference_logging_data_object.detection_queue_task_id = task_id
        # system time 
        inference_logging_data_object.detection_queue_start_timestamp = int(time.time() * 1000)
        camera_uuid = inference_logging_data_object.camera_uuid
        # Create task
        task = InferenceTask(
            task_id=task_id,
            camera_uuid=camera_uuid,
            filename=filename,
            image_data=image_data,
            inference_logging_data_object=inference_logging_data_object
        )
        
        # Store task
        self.tasks[task_id] = task
        
        # Queue for processing
        await self.task_queue.put((priority, task_id, send_to_cloud, inference_logging_data_object))
        
        # Update stats
        self.stats["total_tasks"] += 1
        self.stats["queue_size"] = self.task_queue.qsize()
        
        logger.info(f"Task {task_id} submitted for camera {camera_uuid}")
        
        return task_id
    
    async def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Get task status and result"""
        task = self.tasks.get(task_id)
        if not task:
            return None
        
        return task.to_dict()
    
    async def get_task_result(self, task_id: str, timeout: float = 30.0) -> Optional[Dict[str, Any]]:
        """
        Wait for task completion and return result
        
        Args:
            task_id: Task ID to wait for
            timeout: Maximum wait time in seconds
            
        Returns:
            Task result or None if timeout
        """
        start_time = time.time()
        
        while (time.time() - start_time) < timeout:
            task = self.tasks.get(task_id)
            if not task:
                return None
            
            if task.status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                return task.to_dict()
            
            await asyncio.sleep(0.1)
        
        # Timeout reached
        return None
    
    async def _worker(self, worker_id: str):
        """Worker coroutine for processing tasks"""
        logger.info(f"Worker {worker_id} started")
        
        while self.running:
            try:
                # Get task from queue (wait up to 1 second)
                priority, task_id, send_to_cloud, inference_logging_data_object = await asyncio.wait_for(
                    self.task_queue.get(),
                    timeout=1.0
                )
                
                # Get task
                task = self.tasks.get(task_id)
                if not task:
                    logger.info(f"Task {task_id} not found")
                    continue
                
                # Process task
                await self._process_task(task, send_to_cloud)
                
                # Update stats
                self.stats["queue_size"] = self.task_queue.qsize()
                
            except asyncio.TimeoutError:
                # No tasks available, continue
                continue
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")
        
        logger.info(f"Worker {worker_id} stopped")
    
    async def _process_task(self, task: InferenceTask, send_to_cloud: bool):
        """Process a single inference task"""
        logger.info(f"Processing task {task.task_id}")
        
        # Update task status
        task.status = TaskStatus.PROCESSING
        task.started_at = datetime.utcnow()
        inference_logging_data_object = task.inference_logging_data_object
        try:
            img = cv2.imdecode(numpy.fromstring(task.image_data, numpy.uint8), cv2.IMREAD_UNCHANGED)
            # Run inference
            timestamp = int(time.time() * 1000)
            inference_logging_data_object.detection_queue_end_timestamp = timestamp
            result = await self.inference_engine.process_image(
                img=img,
                run_anonymization=self.cloud_service.anonymization_config.enabled,
                inference_logging_data_object=inference_logging_data_object, 
                fire_threshold=self.cloud_service.config.fire_threshold,
                smoke_threshold=self.cloud_service.config.smoke_threshold,
                person_threshold=self.cloud_service.config.person_threshold,
                plate_threshold=self.cloud_service.config.plate_threshold
            )
            
            # Update task with result
            task.result = result
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.utcnow()
            
            # Update statistics
            self.stats["completed_tasks"] += 1
            self._update_avg_processing_time(task._get_processing_time())
            
            # Send to cloud if needed
            if send_to_cloud and self.cloud_service:
                await self._send_to_cloud(task)
            else:
                # Release image_data memory if not sending to cloud
                task.image_data = b''

            logger.info(
                f"Task {task.task_id} completed in {task._get_processing_time()}ms"
            )

            # Remove completed task from dict to prevent memory accumulation
            self.tasks.pop(task.task_id, None)

        except Exception as e:
            logger.error(f"Task {task.task_id} failed: {e}")
            task.status = TaskStatus.FAILED
            task.error = str(e)
            task.completed_at = datetime.utcnow()
            task.image_data = b''  # Release memory on failure
            self.stats["failed_tasks"] += 1

            # Remove failed task from dict to prevent memory accumulation
            self.tasks.pop(task.task_id, None)
    
    async def _send_to_cloud(self, task: InferenceTask):
        """Send task result to cloud"""
        if not task.result:
            return
        
        try:
            # Check thresholds
            config = self.cloud_service.config
            inference_logging_data_object = task.inference_logging_data_object
            if config.upload_camera_image:
                await self.cloud_service._send_camera_image_to_cloud(
                    image_data=task.image_data,
                    camera_uuid=task.camera_uuid,
                )
            
            if (task.result.fire_confidence < config.fire_threshold and
                task.result.smoke_confidence < config.smoke_threshold):
                logger.warning(inference_logging_data_object.printString())
                return
            
            inference_logging_data_object.fire_detections = task.result.fire_detections
            inference_logging_data_object.smoke_detections = task.result.smoke_detections
            inference_logging_data_object.person_detections = task.result.person_detections
            inference_logging_data_object.plate_detections = task.result.plate_detections
            
            # Create cloud event
            event = CloudEvent(
                camera_uuid=task.camera_uuid,
                image_id=f"{task.camera_uuid}_{int(time.time()*1000)}",
                image_data=task.image_data,
                fire_confidence=task.result.fire_confidence,
                smoke_confidence=task.result.smoke_confidence,
                detections=[d.to_dict() for d in task.result.fire_detections + task.result.smoke_detections],
                credential_regions=[d.to_dict() for d in task.result.person_detections + task.result.plate_detections],
                inference_logging_data_object=inference_logging_data_object
            )
            
            # Send to cloud
            await self.cloud_service.send_detection_event(
                event
            )
            task.cloud_sent = True

        except Exception as e:
            logger.error(f"Failed to send task {task.task_id} to cloud: {e}")
        finally:
            # Release image_data memory after cloud send attempt
            task.image_data = b''

    async def _cleanup_expired_tasks(self):
        """Periodically clean up expired tasks"""
        while self.running:
            try:
                current_time = datetime.utcnow()
                expired_tasks = []
                
                for task_id, task in self.tasks.items():
                    if current_time - task.created_at > self.task_ttl:
                        expired_tasks.append(task_id)
                
                # Remove expired tasks
                for task_id in expired_tasks:
                    task = self.tasks.pop(task_id, None)
                    if task and task.status == TaskStatus.PENDING:
                        task.status = TaskStatus.EXPIRED
                        logger.info(f"Task {task_id} expired")
                
                # Wait before next cleanup
                await asyncio.sleep(60)  # Check every minute
                
            except Exception as e:
                logger.error(f"Cleanup error: {e}")
    
    def _update_avg_processing_time(self, new_time: Optional[int]):
        """Update average processing time"""
        if not new_time:
            return
        
        completed = self.stats["completed_tasks"]
        if completed == 1:
            self.stats["avg_processing_time_ms"] = new_time
        else:
            # Running average
            avg = self.stats["avg_processing_time_ms"]
            self.stats["avg_processing_time_ms"] = int((avg * (completed - 1) + new_time) / completed)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get service statistics"""
        return {
            **self.stats,
            "active_workers": len(self.workers),
            "pending_tasks": sum(1 for t in self.tasks.values() if t.status == TaskStatus.PENDING),
            "processing_tasks": sum(1 for t in self.tasks.values() if t.status == TaskStatus.PROCESSING)
        }