#!/usr/bin/env python3
"""
FISHEYE / DEWARPED_FISHEYE 전처리 유닛 테스트

실행 방법:
    pytest tests/test_fisheye_dewarp.py -v
    pytest tests/test_fisheye_dewarp.py -v -k "test_fisheye"
    pytest tests/test_fisheye_dewarp.py -v -k "test_dewarped"
"""
import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

# 프로젝트 루트를 path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.fisheye_dewarper import process_image_dewarp
from src.image_preprocessor import ImagePreprocessor
from src.split_rotator import process_split_rotate, create_output_image


class TestFisheyeDewarper:
    """fisheye_dewarper.py 테스트"""

    @pytest.fixture
    def dummy_fisheye_image(self):
        """테스트용 더미 fisheye 이미지 생성 (1920x1080)"""
        return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

    @pytest.fixture
    def small_fisheye_image(self):
        """작은 테스트 이미지 (640x480)"""
        return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    def test_process_image_dewarp_returns_dict(self, dummy_fisheye_image):
        """process_image_dewarp가 올바른 딕셔너리를 반환하는지 테스트"""
        result = process_image_dewarp(
            image=dummy_fisheye_image,
            view_width=960,
            view_height=540,
            horizontal_fov=100,
            vertical_fov=80,
            add_labels_flag=False
        )

        assert isinstance(result, dict)
        assert 'quad_view' in result
        assert 'views' in result
        assert 'timing_ms' in result

    def test_process_image_dewarp_quad_view_shape(self, dummy_fisheye_image):
        """quad_view 출력 크기가 올바른지 테스트"""
        view_width = 960
        view_height = 540

        result = process_image_dewarp(
            image=dummy_fisheye_image,
            view_width=view_width,
            view_height=view_height,
            horizontal_fov=100,
            vertical_fov=80,
            add_labels_flag=False
        )

        quad_view = result['quad_view']
        expected_height = view_height * 2
        expected_width = view_width * 2

        assert quad_view.shape[0] == expected_height, f"Expected height {expected_height}, got {quad_view.shape[0]}"
        assert quad_view.shape[1] == expected_width, f"Expected width {expected_width}, got {quad_view.shape[1]}"
        assert quad_view.shape[2] == 3, "Expected 3 channels (BGR)"

    def test_process_image_dewarp_views_is_empty_dict(self, dummy_fisheye_image):
        """최적화 후 views가 빈 딕셔너리인지 테스트 (버그 수정 확인)"""
        result = process_image_dewarp(
            image=dummy_fisheye_image,
            view_width=960,
            view_height=540,
            horizontal_fov=100,
            vertical_fov=80,
            add_labels_flag=False
        )

        # 버그 수정 후 views는 빈 딕셔너리여야 함
        assert result['views'] == {}, f"Expected empty dict, got {result['views']}"

    def test_process_image_dewarp_timing(self, dummy_fisheye_image):
        """처리 시간이 기록되는지 테스트"""
        result = process_image_dewarp(
            image=dummy_fisheye_image,
            view_width=960,
            view_height=540,
            horizontal_fov=100,
            vertical_fov=80,
            add_labels_flag=False
        )

        assert result['timing_ms'] > 0, "Processing time should be positive"

    def test_process_image_dewarp_with_labels(self, dummy_fisheye_image):
        """라벨 추가 옵션 테스트"""
        result = process_image_dewarp(
            image=dummy_fisheye_image,
            view_width=960,
            view_height=540,
            horizontal_fov=100,
            vertical_fov=80,
            add_labels_flag=True
        )

        assert result['quad_view'] is not None
        assert result['quad_view'].shape[0] == 1080
        assert result['quad_view'].shape[1] == 1920

    def test_process_image_dewarp_small_image(self, small_fisheye_image):
        """작은 이미지도 처리 가능한지 테스트"""
        result = process_image_dewarp(
            image=small_fisheye_image,
            view_width=320,
            view_height=240,
            horizontal_fov=100,
            vertical_fov=80,
            add_labels_flag=False
        )

        assert result['quad_view'].shape == (480, 640, 3)


class TestSplitRotator:
    """split_rotator.py 테스트 (DEWARPED_FISHEYE용)"""

    @pytest.fixture
    def dummy_dewarped_image(self):
        """테스트용 더미 dewarped fisheye 이미지"""
        return np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

    def test_process_split_rotate_returns_dict(self, dummy_dewarped_image):
        """process_split_rotate가 올바른 딕셔너리를 반환하는지 테스트"""
        result = process_split_rotate(
            image=dummy_dewarped_image,
            output_format='jpg'
        )

        assert isinstance(result, dict)
        assert 'processed_image' in result
        assert 'original_size' in result
        assert 'split_point' in result
        assert 'timing_ms' in result

    def test_process_split_rotate_split_point(self, dummy_dewarped_image):
        """분할점이 이미지 중간인지 테스트"""
        result = process_split_rotate(
            image=dummy_dewarped_image,
            output_format='jpg'
        )

        expected_split_point = dummy_dewarped_image.shape[0] // 2
        assert result['split_point'] == expected_split_point

    def test_create_output_image(self, dummy_dewarped_image):
        """출력 이미지 생성 테스트"""
        result = process_split_rotate(
            image=dummy_dewarped_image,
            output_format='jpg'
        )

        output_bytes = create_output_image(result, 'jpg')

        assert isinstance(output_bytes, bytes)
        assert len(output_bytes) > 0


class TestImagePreprocessor:
    """image_preprocessor.py 통합 테스트"""

    @pytest.fixture
    def preprocessor(self):
        """ImagePreprocessor 인스턴스"""
        return ImagePreprocessor(save_debug_images=False)

    @pytest.fixture
    def dummy_image_bytes(self):
        """테스트용 이미지 바이트 데이터"""
        img = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', img)
        return buffer.tobytes()

    def test_process_normal_returns_original(self, preprocessor, dummy_image_bytes):
        """NORMAL 타입은 원본을 반환하는지 테스트"""
        processed_data, preprocessing_info = preprocessor.process(
            image_data=dummy_image_bytes,
            camera_uuid='test-camera',
            camera_type='NORMAL'
        )

        assert processed_data == dummy_image_bytes
        assert preprocessing_info is None

    def test_process_fisheye_returns_processed(self, preprocessor, dummy_image_bytes):
        """FISHEYE 타입은 처리된 이미지를 반환하는지 테스트"""
        processed_data, preprocessing_info = preprocessor.process(
            image_data=dummy_image_bytes,
            camera_uuid='test-camera',
            camera_type='FISHEYE'
        )

        # 처리된 이미지는 원본과 달라야 함
        assert processed_data != dummy_image_bytes
        assert preprocessing_info is not None
        assert preprocessing_info['type'] == 'fisheye'
        assert 'timing_ms' in preprocessing_info

    def test_process_dewarped_fisheye_returns_processed(self, preprocessor, dummy_image_bytes):
        """DEWARPED_FISHEYE 타입은 처리된 이미지를 반환하는지 테스트"""
        processed_data, preprocessing_info = preprocessor.process(
            image_data=dummy_image_bytes,
            camera_uuid='test-camera',
            camera_type='DEWARPED_FISHEYE'
        )

        assert processed_data != dummy_image_bytes
        assert preprocessing_info is not None
        assert preprocessing_info['type'] == 'dewarped-fisheye'

    def test_process_auto_with_sync_cameras(self, preprocessor, dummy_image_bytes):
        """process_auto가 sync_cameras 기반으로 동작하는지 테스트"""
        sync_cameras = {
            'test-fisheye-cam': {'type': 'FISHEYE'},
            'test-normal-cam': {'type': 'NORMAL'}
        }

        # FISHEYE 카메라
        processed_data, preprocessing_info, camera_type = preprocessor.process_auto(
            image_data=dummy_image_bytes,
            camera_uuid='test-fisheye-cam',
            sync_cameras=sync_cameras
        )
        assert camera_type == 'FISHEYE'
        assert preprocessing_info is not None

        # NORMAL 카메라
        processed_data, preprocessing_info, camera_type = preprocessor.process_auto(
            image_data=dummy_image_bytes,
            camera_uuid='test-normal-cam',
            sync_cameras=sync_cameras
        )
        assert camera_type == 'NORMAL'
        assert preprocessing_info is None

    def test_process_auto_unknown_camera_defaults_to_normal(self, preprocessor, dummy_image_bytes):
        """sync_cameras에 없는 카메라는 NORMAL로 처리되는지 테스트"""
        sync_cameras = {}

        processed_data, preprocessing_info, camera_type = preprocessor.process_auto(
            image_data=dummy_image_bytes,
            camera_uuid='unknown-camera',
            sync_cameras=sync_cameras
        )

        assert camera_type == 'NORMAL'
        assert preprocessing_info is None

    def test_get_camera_type(self, preprocessor):
        """get_camera_type 메서드 테스트"""
        sync_cameras = {
            'cam-1': {'type': 'FISHEYE'},
            'cam-2': {'type': 'DEWARPED_FISHEYE'},
            'cam-3': {'type': 'NORMAL'}
        }

        assert preprocessor.get_camera_type('cam-1', sync_cameras) == 'FISHEYE'
        assert preprocessor.get_camera_type('cam-2', sync_cameras) == 'DEWARPED_FISHEYE'
        assert preprocessor.get_camera_type('cam-3', sync_cameras) == 'NORMAL'
        assert preprocessor.get_camera_type('unknown', sync_cameras) == 'NORMAL'


class TestFisheyeDewarpRegression:
    """버그 재발 방지를 위한 회귀 테스트"""

    def test_views_variable_not_undefined(self):
        """
        회귀 테스트: 'views' 변수 미정의 버그 확인

        버그 설명:
        - 커밋 e07c1c6 (2026-02-09)에서 메모리 최적화 중 views 딕셔너리 생성 로직 제거
        - 하지만 return 문에서 views를 여전히 참조하여 NameError 발생
        - 결과: FISHEYE 전처리 실패 → 원본 이미지가 S3에 저장됨
        """
        img = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

        # NameError가 발생하지 않아야 함
        try:
            result = process_image_dewarp(
                image=img,
                view_width=960,
                view_height=540,
                horizontal_fov=100,
                vertical_fov=80,
                add_labels_flag=False
            )
            assert 'views' in result, "Result should contain 'views' key"
        except NameError as e:
            pytest.fail(f"NameError 발생 - 버그 재발: {e}")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
