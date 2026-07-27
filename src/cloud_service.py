"""
Enhanced Firescout Cloud Service
Handles cloud communication with retry logic and circuit breaker
"""
import asyncio
import time
import json
from datetime import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum
import aiohttp
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from src.logger import cloud_logger as logger, log_cloud_event
from src.config_manager import AnonymizationConfig, CloudConfig
from src.logging_object import InferenceLoggingDataObject


class CircuitState(Enum):
    """Circuit breaker states"""
    CLOSED = "closed"  # Normal operation
    OPEN = "open"      # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class CloudEvent:
    """Cloud event data"""
    camera_uuid: str
    image_id: str
    image_data: bytes
    fire_confidence: float
    smoke_confidence: float
    detections: List[Dict[str, Any]]
    credential_regions: List[Dict[str, Any]]
    timestamp: float = None
    inference_logging_data_object: InferenceLoggingDataObject = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


class CircuitBreaker:
    """Circuit breaker pattern implementation"""
    
    def __init__(self, failure_threshold: int = 5, recovery_timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
        
    def call_succeeded(self):
        """Reset circuit breaker on success"""
        self.failure_count = 0
        self.state = CircuitState.CLOSED
        
    def call_failed(self):
        """Record failure and potentially open circuit"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.info(f"Circuit breaker opened after {self.failure_count} failures")
            
    def can_execute(self) -> bool:
        """Check if request can be executed"""
        if self.state == CircuitState.CLOSED:
            return True
            
        if self.state == CircuitState.OPEN:
            # Check if recovery timeout has passed
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                logger.info("Circuit breaker entering half-open state")
                return True
            return False
            
        # HALF_OPEN state
        return True
        
    def get_state(self) -> str:
        """Get current circuit state"""
        return self.state.value


class CloudService:
    """Enhanced cloud service with resilience patterns"""
    
    def __init__(self, config: CloudConfig, anonymization_config: AnonymizationConfig, server_version: str = "unknown"):
        """ Initialize cloud service"""
        self.config = config
        self.anonymization_config = anonymization_config
        self.server_version = server_version
        self.session: Optional[aiohttp.ClientSession] = None
        self.circuit_breaker = CircuitBreaker()
        self.blur_executor = ThreadPoolExecutor(max_workers=4)
        self.upload_camera_image = config.upload_camera_image
        
        # Statistics
        self.stats = {
            'events_sent': 0,
            'events_failed': 0,
            'total_bytes_sent': 0,
            'avg_response_time_ms': 0,
            'circuit_breaker_state': 'closed'
        }
        
        # Event queue for failed sends (optional recovery)
        self.failed_queue: List[CloudEvent] = []
        self.max_queue_size = 100
        
    async def __aenter__(self):
        """Async context manager entry"""
        connector = aiohttp.TCPConnector(
            limit=self.config.connection_pool_size,
            limit_per_host=30,
            ttl_dns_cache=300,
            enable_cleanup_closed=True
        )
        
        timeout = aiohttp.ClientTimeout(
            total=self.config.timeout_seconds,
            connect=5,
            sock_read=self.config.timeout_seconds
        )
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={
                'User-Agent': 'Firescout-Detection-API/2.0'
            }
        )
        
        # Start background task for retry queue processing
        asyncio.create_task(self._process_retry_queue())
        
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
        self.blur_executor.shutdown(wait=True)
        
    async def send_detection_event(
        self,
        event: CloudEvent,
        # apply_blur: bool = True
    ) -> Dict[str, Any]:
        """
        Send detection event to cloud with resilience
        
        Args:
            event: Cloud event data
            apply_blur: Whether to apply blur to credential regions
            
        Returns:
            Response data or error information
        """    
        # Check circuit breaker
        if not self.circuit_breaker.can_execute():
            logger.info("Circuit breaker is open, queuing event")
            self._queue_failed_event(event)
            return {
                'success': False,
                'error': 'Circuit breaker open',
                'queued': True
            }
        
        # Apply blur if needed
        processed_image = event.image_data
        apply_blur = self.anonymization_config.enabled
        if apply_blur and event.credential_regions:
            try:
                if event.inference_logging_data_object:
                    event.inference_logging_data_object.anonymization_blur_start_timestamp = int(time.time() * 1000)
                processed_image = await self._apply_blur_async(
                    event.image_data,
                    event.credential_regions
                )
                if event.inference_logging_data_object:
                    event.inference_logging_data_object.anonymization_blur_end_timestamp = int(time.time() * 1000)
                logger.warning(f"Applied blur to {len(event.credential_regions)} regions")
            except Exception as e:
                logger.error(f"Blur processing failed: {e}")
        else:
            logger.warning("Blur processing skipped")
        
        # Attempt to send with retries
        # for attempt in range(self.config.retry_count):
        for attempt in range(1):
            try:
                
                result = await self._send_event_to_cloud(
                    processed_image,
                    event.camera_uuid,
                    event.image_id,
                    event.inference_logging_data_object
                )
                
                # Success
                self.circuit_breaker.call_succeeded()
                self.stats['events_sent'] += 1
                self.stats['total_bytes_sent'] += len(processed_image)
                
                return {
                    'success': True,
                    'response': result,
                    'attempt': attempt + 1
                }
                
            except Exception as e:
                # logger.error(f"Cloud send attempt {attempt + 1} failed: {e}")
                
                if attempt < self.config.retry_count - 1:
                    # Exponential backoff
                    delay = self.config.retry_delay * (2 ** attempt)
                    await asyncio.sleep(delay)
                else:
                    # Final attempt failed
                    self.circuit_breaker.call_failed()
                    self.stats['events_failed'] += 1
                    # 해당 failed event를 큐에 추가 하는 사항은 이후에 활성화 예정
                    # self._queue_failed_event(event)
                    
                    return {
                        'success': False,
                        'error': str(e),
                        'attempts': self.config.retry_count,
                        'queued': True
                    }
        
        return {'success': False, 'error': 'Unknown error'}
    
    async def _send_event_to_cloud(
        self,
        image_data: bytes,
        camera_uuid: str,
        image_id: str,
        inference_logging_data_object: InferenceLoggingDataObject
    ) -> Dict[str, Any]:
        """Internal method to send data to cloud"""
        if not self.session:
            raise RuntimeError("Session not initialized")
        
        # Check image size
        image_size_mb = len(image_data) / (1024 * 1024)
        if image_size_mb > self.config.max_image_size_mb:
            # Compress image if too large
            image_data = await self._compress_image(image_data)
            logger.info(f"Compressed image from {image_size_mb:.1f}MB to {len(image_data)/(1024*1024):.1f}MB")
        
        # Prepare form data
        form_data = aiohttp.FormData()
        inference_logging_data_object.event_request_start_timestamp = int(time.time() * 1000)
        event_info = {
            "cameraId": camera_uuid,
            "sendNotification": True,
            "byPassInference": self.config.bypass_inference,
            "inferenceLoggingData": inference_logging_data_object.model_dump(by_alias=True)
        }
        
        form_data.add_field(
            'eventInfo',
            json.dumps(event_info),
            content_type='application/json'
        )
        
        form_data.add_field(
            'image',
            image_data,
            filename=f'{image_id}.jpg',
            content_type='image/jpeg'
        )
        
        headers = {
            'Authorization': f'Bearer {self.config.token}',
            'X-Request-Source' : 'WEB'
        }
        
        start_time = time.time()
        # logger.warning(f"{inference_logging_data_object}")
        logger.warning(inference_logging_data_object.printString())
        async with self.session.post(
            f'{self.config.url}/events',
            data=form_data,
            headers=headers
        ) as response:
            response_time = (time.time() - start_time) * 1000
            self._update_avg_response_time(response_time)
            
            # if response.status not in (200, 201):
            #     body = await response.text()
            #     raise Exception(f"Cloud API error {response.status}: {body}")
            
            return await response.json()
        
    async def sync_backend_to_cloud(
        self
    ) -> Dict[str, Any]:
        if not self.session:
            raise RuntimeError("Session not initialized")
        
        headers = {
            'Authorization': f'Bearer {self.config.token}',
            'X-Request-Source' : 'WEB',
            'Content-Type': 'application/json'
        }
        
        # Filter processed_cameras to only include cameras that exist in sync_cameras
        filtered_cameras = []
        if hasattr(self.config, 'processed_cameras') and hasattr(self.config, 'sync_cameras'):
            for camera_uuid, processed_at in self.config.processed_cameras.items():
                if camera_uuid in self.config.sync_cameras:
                    # Create Map with uuid as key and processed_at as value
                    camera_map = {camera_uuid: processed_at}
                    filtered_cameras.append(camera_map)
        
        # Prepare request body
        request_body = {
            'cameras': filtered_cameras
        }
        
        logger.info(f"Sending {len(filtered_cameras)} camera configurations to cloud")
    
        try:
            # First, send POST request with camera data
            async with self.session.post(
                f'{self.config.url}/devices/config',
                headers=headers,
                json=request_body,
                timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    logger.error(f"Sync failed with status {response.status}: {await response.text()}")
                    
            # If POST fails or for initial sync, fall back to GET request
            async with self.session.get(
                f'{self.config.url}/devices/config',
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    logger.error(f"Sync failed : {response}")
                    return {'success': False, 'error': 'Sync failed'}
        except aiohttp.ClientError as e:
            logger.error(f"Sync request error: {e}")
            return {'success': False, 'error': str(e)}

            
    async def send_monitoring_data(
        self,
        avg_capture_success_rate: float,
        avg_processing_time_ms: float, 
        disconnected_camera_ids: List[str],
        metrics_data: Dict[str, Any],
        additional_metrics: Dict[str, Any] = None,
        ai_box_version: str = "unknown"
    ) -> Dict[str, Any]:
        """
        Send monitoring data to backend
        
        Args:
            avg_capture_success_rate: Daily average frame capture success rate (%)
            avg_processing_time_ms: Daily average capture processing time (ms)
            disconnected_camera_ids: List of disconnected camera UUIDs
            metrics_data: Aggregated metrics from metrics_manager
            
        Returns:
            Response from backend API
        """
        if not self.session:
            raise RuntimeError("Session not initialized")
        
        headers = {
            'Authorization': f'Bearer {self.config.token}',
            'X-Request-Source': 'WEB',
            'Content-Type': 'application/json'
        }
        
        # Extract averages from metrics_data
        averages = metrics_data.get('averages', {})
        
        # Prepare monitoring data matching backend DTO structure
        monitoring_data = {
            'timestamp': datetime.now().isoformat(),
            'avgFrameCaptureSuccessRate': avg_capture_success_rate,
            'avgProcessingTimeMs': avg_processing_time_ms,
            'cameras': disconnected_camera_ids,  # This maps to disconnectedCameraIds in backend
            'avgFireDetectionTimeMs': averages.get('fire_avg_ms', 0.0),
            'avgAnonymizationTimeMs': averages.get('human_avg_ms', 0.0),
            'ai_box_version': ai_box_version,
            'detection_api_version': self.server_version
        }
        
        # Add additional_metrics if provided
        if additional_metrics:
            # Transform camera_stats from list to dict with camera_uuid as key
            camera_stats_dict = {}
            if 'camera_stats' in additional_metrics and isinstance(additional_metrics['camera_stats'], list):
                for camera in additional_metrics['camera_stats']:
                    camera_uuid = camera.get('camera_uuid')
                    if camera_uuid:
                        # Transform to match backend DTO structure
                        camera_stats_dict[camera_uuid] = {
                            'capture_attempts': camera.get('capture_count', 0),
                            'successful_captures': camera.get('success_count', 0),
                            'duplicate_images': camera.get('duplicate_image_count', 0),
                            'filtered_by_size': camera.get('filtered_by_size_count', 0),
                            'processed_frames': camera.get('capture_count', 0),  # Using capture_count as processed_frames
                            'avg_processing_time_ms': camera.get('avg_processing_time_ms', 0.0),
                            'fire_detection_time_ms': 0.0,  # These might come from metrics_data later
                            'anonymization_time_ms': 0.0
                        }
            
            monitoring_data['additional_metrics'] = {
                'total_successful_captures': additional_metrics.get('total_successful_captures', 0),
                'total_cameras_monitored': additional_metrics.get('total_cameras_monitored', 0),
                'total_processed_frames': additional_metrics.get('total_processed_frames', 0),
                'total_capture_attempts': additional_metrics.get('total_capture_attempts', 0),
                'total_duplicate_images': additional_metrics.get('total_duplicate_images', 0),
                'total_filtered_by_size': additional_metrics.get('total_filtered_by_size', 0),
                'avg_filtering_rate': additional_metrics.get('avg_filtering_rate', 0.0),
                'camera_stats': camera_stats_dict
            }
        
        # Log the complete monitoring data being sent
        logger.info(f"[MONITORING] Sending to backend: {json.dumps(monitoring_data, indent=2)}")
        
        try:
            async with self.session.post(
                f'{self.config.url}/monitoring',
                json=monitoring_data,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                response_text = await response.text()
                
                if response.status in (200, 201):
                    logger.info(f"Monitoring data sent successfully: {response.status}")
                    return {
                        'success': True,
                        'status': response.status,
                        'response': response_text
                    }
                else:
                    logger.error(f"Failed to send monitoring data: {response.status} - {response_text}")
                    return {
                        'success': False,
                        'status': response.status,
                        'error': response_text
                    }
        except aiohttp.ClientError as e:
            logger.error(f"Monitoring data send request error: {e}")
            return {
                'success': False,
                'error': str(e)
            }
        except Exception as e:
            logger.error(f"Unexpected error sending monitoring data: {e}")
            return {
                'success': False,
                'error': str(e)
            }
                
    async def _send_camera_image_to_cloud(
        self,
        image_data: bytes,
        camera_uuid: str
    ) -> Dict[str, Any]:
        """Internal method to send data to cloud"""
        if not self.session:
            raise RuntimeError("Session not initialized")
        
        # Check image size
        image_size_mb = len(image_data) / (1024 * 1024)
        if image_size_mb > self.config.max_image_size_mb:
            # Compress image if too large
            image_data = await self._compress_image(image_data)
            logger.info(f"Compressed image from {image_size_mb:.1f}MB to {len(image_data)/(1024*1024):.1f}MB")
        
        # Prepare form data
        form_data = aiohttp.FormData()
        camera_image_info = {
            "cameraId": camera_uuid,
        }
        
        form_data.add_field(
            'uploadInfo',
            json.dumps(camera_image_info),
            content_type='application/json'
        )
        
        form_data.add_field(
            'image',
            image_data,
            filename=f'{camera_uuid}.jpg',
            content_type='image/jpeg'
        )
        
        headers = {
            'Authorization': f'Bearer {self.config.token}',
            'X-Request-Source' : 'WEB'
        }
        async with self.session.post(
            f'{self.config.url}/cameras/image',
            data=form_data,
            headers=headers
        ) as response:        
            return await response.json()    
    
    async def _apply_blur_async(
        self,
        image_data: bytes,
        regions: List[Dict[str, Any]]
    ) -> bytes:
        """Apply blur asynchronously"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.blur_executor,
            self._apply_blur_sync,
            image_data,
            regions
        )
    
    def _apply_blur_sync(
        self,
        image_data: bytes,
        regions: List[Dict[str, Any]]
    ) -> bytes:
        """Synchronous blur operation"""
        # Decode image
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return image_data
        
        # Apply blur to each region
        for region in regions:
            x, y, w, h = region['x'], region['y'], region['w'], region['h']
            
            # Ensure bounds
            x = max(0, x)
            y = max(0, y)
            w = min(w, image.shape[1] - x)
            h = min(h, image.shape[0] - y)
            
            if w > 0 and h > 0:
                roi = image[y:y+h, x:x+w]
                blurred = cv2.GaussianBlur(roi, (21, 21), 0)
                image[y:y+h, x:x+w] = blurred
        
        # Encode back
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return buffer.tobytes()
    
    
    
    async def _compress_image(self, image_data: bytes, quality: int = 85) -> bytes:
        """Compress image to reduce size"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.blur_executor,
            self._compress_image_sync,
            image_data,
            quality
        )
    
    def _compress_image_sync(self, image_data: bytes, quality: int) -> bytes:
        """Synchronous image compression"""
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return image_data
        
        # Resize if very large
        height, width = image.shape[:2]
        if width > 1920 or height > 1920:
            scale = min(1920/width, 1920/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        # Compress
        _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buffer.tobytes()
    
    def _queue_failed_event(self, event: CloudEvent):
        """Queue failed event for retry"""
        if len(self.failed_queue) < self.max_queue_size:
            self.failed_queue.append(event)
            logger.info(f"Queued failed event, queue size: {len(self.failed_queue)}")
        else:
            logger.info("Failed event queue is full, dropping event")
    
    async def _process_retry_queue(self):
        """Background task to process retry queue"""
        while True:
            try:
                await asyncio.sleep(30)  # Check every 30 seconds
                
                if self.failed_queue and self.circuit_breaker.can_execute():
                    logger.info(f"Processing {len(self.failed_queue)} queued events")
                    
                    # Process queue
                    retry_events = self.failed_queue[:10]  # Process up to 10 at a time
                    self.failed_queue = self.failed_queue[10:]
                    
                    for event in retry_events:
                        try:
                            await self.send_detection_event(
                                event, 
                                # apply_blur=False
                            )
                        except Exception as e:
                            logger.error(f"Retry failed for queued event: {e}")
                            
            except Exception as e:
                logger.error(f"Error in retry queue processor: {e}")
    
    def _update_avg_response_time(self, response_time: float):
        """Update average response time statistic"""
        current_avg = self.stats['avg_response_time_ms']
        total_requests = self.stats['events_sent'] + self.stats['events_failed']
        
        if total_requests == 0:
            self.stats['avg_response_time_ms'] = response_time
        else:
            self.stats['avg_response_time_ms'] = (
                (current_avg * total_requests + response_time) / (total_requests + 1)
            )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get service statistics"""
        self.stats['circuit_breaker_state'] = self.circuit_breaker.get_state()
        self.stats['queued_events'] = len(self.failed_queue)
        return self.stats.copy()
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check"""
        if not self.session:
            return {'healthy': False, 'error': 'Session not initialized'}
        
        try:
            async with self.session.get(
                f'{self.config.url}/health',
                headers={'Authorization': f'Bearer {self.config.token}'},
                timeout=aiohttp.ClientTimeout(total=5)
            ) as response:
                return {
                    'healthy': response.status == 200,
                    'status_code': response.status,
                    'circuit_breaker': self.circuit_breaker.get_state()
                }
        except Exception as e:
            return {
                'healthy': False,
                'error': str(e),
                'circuit_breaker': self.circuit_breaker.get_state()
            }