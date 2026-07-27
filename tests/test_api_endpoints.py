#!/usr/bin/env python3
"""
API 엔드포인트 단위 테스트

실행 방법:
    pytest tests/test_api_endpoints.py -v
    pytest tests/test_api_endpoints.py -v -k "test_process_async"
"""
import pytest
import json
import time
import numpy as np
import cv2
from pathlib import Path
from unittest.mock import Mock, AsyncMock, patch, MagicMock
import sys

# 프로젝트 루트를 path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.logging_object import InferenceLoggingDataObject, ImageDataObject


class TestInferenceLoggingDataObject:
    """InferenceLoggingDataObject 테스트"""

    def test_create_with_snake_case(self):
        """snake_case 필드명으로 생성"""
        data = InferenceLoggingDataObject(
            camera_uuid="test-camera-001",
            capture_start_timestamp=1234567890000,
            capture_end_timestamp=1234567891000
        )

        assert data.camera_uuid == "test-camera-001"
        assert data.capture_start_timestamp == 1234567890000

    def test_create_with_camel_case_alias(self):
        """camelCase alias로 생성 (JSON 파싱 시뮬레이션)"""
        json_data = {
            "cameraUuid": "test-camera-002",
            "captureStartTimestamp": 1234567890000,
            "rtspUrl": "rtsp://example.com/stream"
        }

        data = InferenceLoggingDataObject(**json_data)

        assert data.camera_uuid == "test-camera-002"
        assert data.capture_start_timestamp == 1234567890000
        assert data.rtsp_url == "rtsp://example.com/stream"

    def test_print_string(self):
        """printString 메서드 테스트"""
        data = InferenceLoggingDataObject(
            camera_uuid="test-camera",
            capture_start_timestamp=1234567890000
        )

        result = data.printString()

        assert isinstance(result, str)
        assert "test-camera" in result

    def test_default_values(self):
        """기본값 테스트"""
        data = InferenceLoggingDataObject()

        assert data.camera_uuid is None
        assert data.fire_confidence_ai_box is None
        assert data.fire_detections == []
        assert data.smoke_detections == []

    def test_detection_queue_task_id(self):
        """detection_queue_task_id 필드 테스트"""
        data = InferenceLoggingDataObject()
        data.detection_queue_task_id = "task-123"

        assert data.detection_queue_task_id == "task-123"


class TestImageDataObject:
    """ImageDataObject 테스트"""

    def test_create_basic(self):
        """기본 생성 테스트"""
        data = ImageDataObject(
            id="img-001",
            camera_uuid="cam-001"
        )

        assert data.id == "img-001"
        assert data.camera_uuid == "cam-001"

    def test_timestamp_fields(self):
        """타임스탬프 필드 테스트"""
        now = int(time.time() * 1000)

        data = ImageDataObject(
            capture_start_timestamp=now,
            capture_end_timestamp=now + 100,
            queue_start_timestamp=now + 200,
            queue_end_timestamp=now + 300
        )

        assert data.capture_end_timestamp - data.capture_start_timestamp == 100
        assert data.queue_end_timestamp - data.queue_start_timestamp == 100


class TestAsyncInferenceServiceUnit:
    """AsyncInferenceService 단위 테스트 (모킹 사용)"""

    @pytest.fixture
    def mock_inference_engine(self):
        """Mock InferenceEngine"""
        engine = Mock()
        engine.device = "cpu"
        engine.process_image = AsyncMock()
        return engine

    @pytest.fixture
    def mock_cloud_service(self):
        """Mock CloudService"""
        service = Mock()
        service.config = Mock()
        service.config.fire_threshold = 0.5
        service.config.smoke_threshold = 0.5
        service.config.person_threshold = 0.5
        service.config.plate_threshold = 0.5
        service.config.upload_camera_image = False
        service.anonymization_config = Mock()
        service.anonymization_config.enabled = False
        service.send_detection_event = AsyncMock()
        return service

    def test_task_status_enum(self):
        """TaskStatus enum 테스트"""
        from src.async_inference_service import TaskStatus

        assert TaskStatus.PENDING.value == "pending"
        assert TaskStatus.PROCESSING.value == "processing"
        assert TaskStatus.COMPLETED.value == "completed"
        assert TaskStatus.FAILED.value == "failed"
        assert TaskStatus.EXPIRED.value == "expired"

    def test_inference_task_to_dict(self):
        """InferenceTask.to_dict() 테스트"""
        from src.async_inference_service import InferenceTask, TaskStatus
        from datetime import datetime

        task = InferenceTask(
            task_id="test-task-001",
            camera_uuid="cam-001",
            filename="test.jpg",
            image_data=b"fake-image-data",
            status=TaskStatus.PENDING
        )

        result = task.to_dict()

        assert result["task_id"] == "test-task-001"
        assert result["camera_uuid"] == "cam-001"
        assert result["status"] == "pending"
        assert result["filename"] == "test.jpg"

    def test_inference_task_processing_time(self):
        """InferenceTask 처리 시간 계산 테스트"""
        from src.async_inference_service import InferenceTask, TaskStatus
        from datetime import datetime, timedelta

        task = InferenceTask(
            task_id="test-task-002",
            camera_uuid="cam-001",
            filename="test.jpg",
            image_data=b"fake-image-data"
        )

        task.started_at = datetime.utcnow()
        task.completed_at = task.started_at + timedelta(milliseconds=150)

        processing_time = task._get_processing_time()

        assert processing_time == 150

    @pytest.mark.asyncio
    async def test_async_service_init(self, mock_inference_engine, mock_cloud_service):
        """AsyncInferenceService 초기화 테스트"""
        from src.async_inference_service import AsyncInferenceService

        service = AsyncInferenceService(
            inference_engine=mock_inference_engine,
            cloud_service=mock_cloud_service,
            max_workers=2,
            max_queue_size=50
        )

        assert service.max_workers == 2
        assert service.max_queue_size == 50
        assert service.running is False

    @pytest.mark.asyncio
    async def test_async_service_stats(self, mock_inference_engine, mock_cloud_service):
        """AsyncInferenceService 통계 테스트"""
        from src.async_inference_service import AsyncInferenceService

        service = AsyncInferenceService(
            inference_engine=mock_inference_engine,
            cloud_service=mock_cloud_service
        )

        stats = service.get_stats()

        assert "total_tasks" in stats
        assert "completed_tasks" in stats
        assert "failed_tasks" in stats
        assert "avg_processing_time_ms" in stats
        assert stats["total_tasks"] == 0


class TestImagePreprocessorIntegration:
    """ImagePreprocessor 통합 테스트"""

    @pytest.fixture
    def preprocessor(self):
        from src.image_preprocessor import ImagePreprocessor
        return ImagePreprocessor(save_debug_images=False)

    @pytest.fixture
    def sample_image_bytes(self):
        """테스트용 이미지 바이트 생성"""
        img = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', img)
        return buffer.tobytes()

    def test_detect_image_format_jpg(self, preprocessor, sample_image_bytes):
        """JPG 형식 감지"""
        detected = preprocessor.detect_image_format(sample_image_bytes)
        assert detected == 'jpg'

    def test_detect_image_format_png(self, preprocessor):
        """PNG 형식 감지"""
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.png', img)
        png_bytes = buffer.tobytes()

        detected = preprocessor.detect_image_format(png_bytes)
        assert detected == 'png'

    def test_process_normal_camera(self, preprocessor, sample_image_bytes):
        """NORMAL 카메라 처리 - 원본 반환"""
        processed, info = preprocessor.process(
            image_data=sample_image_bytes,
            camera_uuid="normal-cam",
            camera_type="NORMAL"
        )

        assert processed == sample_image_bytes
        assert info is None

    def test_process_fisheye_camera(self, preprocessor, sample_image_bytes):
        """FISHEYE 카메라 처리"""
        processed, info = preprocessor.process(
            image_data=sample_image_bytes,
            camera_uuid="fisheye-cam",
            camera_type="FISHEYE"
        )

        assert processed != sample_image_bytes
        assert info is not None
        assert info["type"] == "fisheye"
        assert "timing_ms" in info

    def test_process_dewarped_fisheye_camera(self, preprocessor, sample_image_bytes):
        """DEWARPED_FISHEYE 카메라 처리"""
        processed, info = preprocessor.process(
            image_data=sample_image_bytes,
            camera_uuid="dewarped-cam",
            camera_type="DEWARPED_FISHEYE"
        )

        assert processed != sample_image_bytes
        assert info is not None
        assert info["type"] == "dewarped-fisheye"

    def test_process_auto_with_sync_cameras(self, preprocessor, sample_image_bytes):
        """process_auto - sync_cameras 기반 자동 처리"""
        sync_cameras = {
            "fisheye-cam-001": {"type": "FISHEYE", "rtspUrl": "rtsp://..."},
            "normal-cam-001": {"type": "NORMAL", "rtspUrl": "rtsp://..."}
        }

        # FISHEYE 카메라
        processed, info, cam_type = preprocessor.process_auto(
            image_data=sample_image_bytes,
            camera_uuid="fisheye-cam-001",
            sync_cameras=sync_cameras
        )
        assert cam_type == "FISHEYE"
        assert info is not None

        # NORMAL 카메라
        processed, info, cam_type = preprocessor.process_auto(
            image_data=sample_image_bytes,
            camera_uuid="normal-cam-001",
            sync_cameras=sync_cameras
        )
        assert cam_type == "NORMAL"
        assert info is None

    def test_process_auto_unknown_camera(self, preprocessor, sample_image_bytes):
        """process_auto - 미등록 카메라는 NORMAL 처리"""
        sync_cameras = {}

        processed, info, cam_type = preprocessor.process_auto(
            image_data=sample_image_bytes,
            camera_uuid="unknown-cam",
            sync_cameras=sync_cameras
        )

        assert cam_type == "NORMAL"
        assert info is None
        assert processed == sample_image_bytes


class TestCameraTypeHandling:
    """카메라 타입 처리 테스트"""

    @pytest.fixture
    def preprocessor(self):
        from src.image_preprocessor import ImagePreprocessor
        return ImagePreprocessor(save_debug_images=False)

    def test_get_camera_type_fisheye(self, preprocessor):
        """FISHEYE 카메라 타입 조회"""
        sync_cameras = {"cam-1": {"type": "FISHEYE"}}

        result = preprocessor.get_camera_type("cam-1", sync_cameras)

        assert result == "FISHEYE"

    def test_get_camera_type_dewarped(self, preprocessor):
        """DEWARPED_FISHEYE 카메라 타입 조회"""
        sync_cameras = {"cam-2": {"type": "DEWARPED_FISHEYE"}}

        result = preprocessor.get_camera_type("cam-2", sync_cameras)

        assert result == "DEWARPED_FISHEYE"

    def test_get_camera_type_unknown_defaults_to_normal(self, preprocessor):
        """미등록 카메라는 NORMAL 기본값"""
        sync_cameras = {}

        result = preprocessor.get_camera_type("unknown-cam", sync_cameras)

        assert result == "NORMAL"

    def test_get_camera_type_missing_type_defaults_to_normal(self, preprocessor):
        """type 필드 없으면 NORMAL 기본값"""
        sync_cameras = {"cam-3": {"rtspUrl": "rtsp://..."}}  # type 필드 없음

        result = preprocessor.get_camera_type("cam-3", sync_cameras)

        assert result == "NORMAL"


class TestProcessAsyncDataValidation:
    """/process/async 엔드포인트 데이터 검증 테스트"""

    def test_inference_data_from_json_string(self):
        """JSON 문자열에서 InferenceLoggingDataObject 생성"""
        json_str = json.dumps({
            "cameraUuid": "cam-async-001",
            "captureStartTimestamp": 1234567890000,
            "captureEndTimestamp": 1234567891000,
            "rtspUrl": "rtsp://192.168.1.100/stream"
        })

        data_dict = json.loads(json_str)
        inference_data = InferenceLoggingDataObject(**data_dict)

        assert inference_data.camera_uuid == "cam-async-001"
        assert inference_data.capture_start_timestamp == 1234567890000
        assert inference_data.rtsp_url == "rtsp://192.168.1.100/stream"

    def test_inference_data_with_all_timestamps(self):
        """모든 타임스탬프 필드가 있는 경우"""
        now = int(time.time() * 1000)

        data = InferenceLoggingDataObject(
            camera_uuid="cam-full",
            capture_start_timestamp=now,
            capture_end_timestamp=now + 50,
            queue_start_timestamp=now + 100,
            queue_end_timestamp=now + 150,
            inference_request_start_timestamp=now + 200,
            inference_request_end_timestamp=now + 250,
            detection_queue_start_timestamp=now + 300,
            detection_queue_end_timestamp=now + 500,
            fire_and_smoke_detection_start_timestamp=now + 310,
            fire_and_smoke_detection_end_timestamp=now + 400
        )

        assert data.detection_queue_end_timestamp > data.detection_queue_start_timestamp

    def test_inference_data_update_timestamps(self):
        """타임스탬프 업데이트 테스트"""
        data = InferenceLoggingDataObject(camera_uuid="cam-update")

        # 초기값
        assert data.inference_request_end_timestamp is None

        # 업데이트
        data.inference_request_end_timestamp = int(time.time() * 1000)

        assert data.inference_request_end_timestamp is not None


class TestEdgeCases:
    """엣지 케이스 테스트"""

    def test_empty_sync_cameras(self):
        """빈 sync_cameras 딕셔너리"""
        from src.image_preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor(save_debug_images=False)
        sync_cameras = {}

        result = preprocessor.get_camera_type("any-camera", sync_cameras)

        assert result == "NORMAL"

    def test_none_camera_uuid(self):
        """None camera_uuid 처리"""
        data = InferenceLoggingDataObject(camera_uuid=None)

        camera_uuid = data.camera_uuid if data.camera_uuid else "unknown"

        assert camera_uuid == "unknown"

    def test_small_image_processing(self):
        """작은 이미지 처리"""
        from src.image_preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor(save_debug_images=False)

        # 64x64 작은 이미지
        small_img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', small_img)
        small_bytes = buffer.tobytes()

        # 작은 이미지도 처리 가능해야 함
        processed, info = preprocessor.process(
            image_data=small_bytes,
            camera_uuid="small-cam",
            camera_type="FISHEYE"
        )

        assert processed is not None

    def test_grayscale_image_handling(self):
        """그레이스케일 이미지 처리"""
        from src.image_preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor(save_debug_images=False)

        # 그레이스케일 이미지 생성 후 JPG로 인코딩
        gray_img = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', gray_img)
        gray_bytes = buffer.tobytes()

        # NORMAL 타입은 원본 반환
        processed, info = preprocessor.process(
            image_data=gray_bytes,
            camera_uuid="gray-cam",
            camera_type="NORMAL"
        )

        assert processed == gray_bytes


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
