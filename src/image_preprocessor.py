"""
이미지 전처리 모듈
카메라 타입에 따른 자동 전처리 처리
"""

import os
import time
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from PIL import Image
import io

from src.logger import logger
from src.fisheye_dewarper import process_image_dewarp
from src.split_rotator import process_split_rotate, create_output_image


class ImagePreprocessor:
    """이미지 전처리 클래스"""
    
    def __init__(self, save_debug_images: bool = None):
        """
        초기화
        
        Args:
            save_debug_images: 디버그 이미지 저장 여부 (None이면 환경변수 확인)
        """
        if save_debug_images is None:
            self.save_debug_images = os.getenv('SAVE_PREPROCESSED_IMAGES', 'false').lower() == 'true'
        else:
            self.save_debug_images = save_debug_images
            
        if self.save_debug_images:
            self.debug_dir = Path('debug_preprocessed')
            self.debug_dir.mkdir(exist_ok=True)
            logger.info(f"디버그 이미지 저장 활성화: {self.debug_dir}")
    
    def get_camera_type(self, camera_uuid: str, sync_cameras: Dict) -> str:
        """
        카메라 타입 확인
        
        Args:
            camera_uuid: 카메라 UUID
            sync_cameras: 동기화된 카메라 정보
            
        Returns:
            카메라 타입 (NORMAL, FISHEYE, DEWARPED_FISHEYE)
        """
        if camera_uuid in sync_cameras:
            camera_info = sync_cameras[camera_uuid]
            camera_type = camera_info.get('type', 'NORMAL')
            logger.info(f"카메라 {camera_uuid} 타입 확인: {camera_type}")
        else:
            camera_type = 'NORMAL'
            logger.warning(f"카메라 {camera_uuid}는 sync_cameras에 없음, 기본 타입(NORMAL) 사용")
        
        return camera_type
    
    def detect_image_format(self, image_data: bytes) -> str:
        """
        이미지 형식 감지
        
        Args:
            image_data: 이미지 바이트 데이터
            
        Returns:
            이미지 형식 (jpg 또는 png)
        """
        try:
            pil_img = Image.open(io.BytesIO(image_data))
            if pil_img.format and pil_img.format.lower() in ['jpeg', 'jpg']:
                return 'jpg'
            return 'png'
        except:
            return 'png'
    
    def save_debug_image(self, image_data: bytes, camera_uuid: str, prefix: str, format: str = None):
        """
        디버그 이미지 저장
        
        Args:
            image_data: 이미지 데이터
            camera_uuid: 카메라 UUID
            prefix: 파일명 접두사 (original, dewarp, split_rotate)
            format: 이미지 형식 (None이면 자동 감지)
        """
        if not self.save_debug_images:
            return
            
        if format is None:
            format = self.detect_image_format(image_data)
            
        timestamp = int(time.time() * 1000)
        filename = self.debug_dir / f"{prefix}_{camera_uuid}_{timestamp}.{format}"
        
        with open(filename, 'wb') as f:
            f.write(image_data)
        
        logger.info(f"[디버그] 이미지 저장: {filename}")
    
    def process_dewarp(self, image_data: bytes, camera_uuid: str) -> Tuple[bytes, Dict[str, Any]]:
        """
        어안렌즈 디워핑 처리 (최적화 버전)

        Args:
            image_data: 원본 이미지 데이터
            camera_uuid: 카메라 UUID

        Returns:
            (처리된 이미지 데이터, 전처리 정보)
        """
        # np.fromstring -> np.frombuffer (deprecation warning 방지)
        img = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)

        # 이미지 크기 기반 동적 파라미터 계산
        height, width = img.shape[:2]
        view_width = width // 2
        view_height = height // 2

        # 이미지 비율에 맞춰 FOV 동적 조정
        aspect_ratio = width / height if height > 0 else 1.0
        horizontal_fov = min(120, max(80, int(100 * min(aspect_ratio, 1.5))))
        vertical_fov = min(100, max(60, int(80 / max(aspect_ratio, 0.67))))

        # 디워핑 처리 (캐시된 맵 사용)
        dewarp_result = process_image_dewarp(
            image=img,
            view_width=view_width,
            view_height=view_height,
            horizontal_fov=horizontal_fov,
            vertical_fov=vertical_fov,
            add_labels_flag=False
        )

        # 원본 이미지 메모리 해제
        del img

        # 입력 이미지 형식 유지
        img_format = self.detect_image_format(image_data)
        quad_view = dewarp_result['quad_view']

        if img_format == 'jpg':
            _, buffer = cv2.imencode('.jpg', quad_view, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            _, buffer = cv2.imencode('.png', quad_view)

        processed_data = buffer.tobytes()

        # 중간 결과 메모리 해제
        del quad_view

        # 디버그 이미지 저장
        self.save_debug_image(processed_data, camera_uuid, 'fisheye', img_format)

        preprocessing_info = {
            "type": "fisheye",
            "timing_ms": dewarp_result['timing_ms'],
            "original_size": f"{width}x{height}",
            "view_size": f"{view_width}x{view_height}",
            "fov": f"H:{horizontal_fov}°, V:{vertical_fov}°"
        }

        logger.info(f"[전처리 적용] 카메라: {camera_uuid}, 타입: FISHEYE, "
                   f"원본: {width}x{height}, 뷰: {view_width}x{view_height}, "
                   f"FOV: H:{horizontal_fov}° V:{vertical_fov}°")

        return processed_data, preprocessing_info
    
    def process_split_rotate(self, image_data: bytes, camera_uuid: str) -> Tuple[bytes, Dict[str, Any]]:
        """
        이미지 분할/회전 처리 (최적화 버전)

        Args:
            image_data: 원본 이미지 데이터
            camera_uuid: 카메라 UUID

        Returns:
            (처리된 이미지 데이터, 전처리 정보)
        """
        # np.fromstring -> np.frombuffer (deprecation warning 방지)
        img = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
        original_height, original_width = img.shape[:2]

        # 입력 이미지 형식 감지
        img_format = self.detect_image_format(image_data)
        output_format = 'jpg' if img_format == 'jpg' else 'png'

        # 분할 및 회전 처리
        split_result = process_split_rotate(
            image=img,
            output_format=output_format
        )

        # 원본 이미지 메모리 해제
        del img

        processed_data = create_output_image(split_result, output_format)

        # 디버그 이미지 저장
        self.save_debug_image(processed_data, camera_uuid, 'dewarped_fisheye', output_format)

        preprocessing_info = {
            "type": "dewarped-fisheye",
            "timing_ms": split_result['timing_ms'],
            "original_size": f"{original_width}x{original_height}",
            "split_point": split_result['split_point']
        }

        # 중간 결과 메모리 해제
        del split_result

        logger.info(f"[전처리 적용] 카메라: {camera_uuid}, 타입: DEWARPED_FISHEYE, "
                   f"원본: {original_width}x{original_height}, 분할점: {preprocessing_info['split_point']}px")

        return processed_data, preprocessing_info
    
    def process(self, image_data: bytes, camera_uuid: str, camera_type: str) -> Tuple[bytes, Optional[Dict[str, Any]]]:
        """
        카메라 타입에 따른 전처리 수행
        
        Args:
            image_data: 원본 이미지 데이터
            camera_uuid: 카메라 UUID
            camera_type: 카메라 타입
            
        Returns:
            (처리된 이미지 데이터, 전처리 정보) - 전처리 없으면 (원본, None)
        """
        # 원본 이미지 저장 (디버깅용)
        self.save_debug_image(image_data, camera_uuid, 'original')
        
        if camera_type == 'NORMAL':
            logger.info(f"[전처리 없음] 카메라: {camera_uuid}, 타입: NORMAL, 원본 이미지 사용")
            return image_data, None
            
        elif camera_type in ['FISHEYE', 'DEWARP']:  # DEWARP는 하위 호환성을 위해 유지
            try:
                return self.process_dewarp(image_data, camera_uuid)
            except Exception as e:
                logger.error(f"카메라 {camera_uuid} {camera_type} 실패: {e}")
                return image_data, None
                
        elif camera_type in ['DEWARPED_FISHEYE', 'SPLIT_ROTATE']:  # SPLIT_ROTATE는 하위 호환성을 위해 유지
            try:
                return self.process_split_rotate(image_data, camera_uuid)
            except Exception as e:
                logger.error(f"카메라 {camera_uuid} {camera_type} 실패: {e}")
                return image_data, None
        
        else:
            logger.warning(f"알 수 없는 카메라 타입: {camera_type}, 원본 이미지 사용")
            return image_data, None
    
    def process_auto(self, image_data: bytes, camera_uuid: str, sync_cameras: Dict) -> Tuple[bytes, Optional[Dict[str, Any]], str]:
        """
        sync_cameras 정보를 기반으로 자동 전처리
        
        Args:
            image_data: 원본 이미지 데이터
            camera_uuid: 카메라 UUID
            sync_cameras: 동기화된 카메라 정보
            
        Returns:
            (처리된 이미지 데이터, 전처리 정보, 카메라 타입)
        """
        camera_type = self.get_camera_type(camera_uuid, sync_cameras)
        processed_data, preprocessing_info = self.process(image_data, camera_uuid, camera_type)
        return processed_data, preprocessing_info, camera_type