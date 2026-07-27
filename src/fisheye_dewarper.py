"""
Fisheye lens image dewarping module
Converts fisheye images to quad view (4 directional views)
"""

import cv2
import numpy as np
import time
import threading
from typing import Tuple, Dict, Optional, Any
from pathlib import Path
import io
from PIL import Image

# 전역 맵 캐시 (thread-safe)
_map_cache: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
_cache_lock = threading.Lock()
_MAX_CACHE_SIZE = 10  # 최대 캐시 항목 수


def _get_cache_key(image_width: int, image_height: int, view_width: int,
                   view_height: int, horizontal_fov: float, vertical_fov: float) -> str:
    """캐시 키 생성"""
    return f"{image_width}x{image_height}_{view_width}x{view_height}_{horizontal_fov}_{vertical_fov}"


def _get_cached_maps(cache_key: str) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """캐시에서 맵 조회"""
    with _cache_lock:
        return _map_cache.get(cache_key)


def _set_cached_maps(cache_key: str, maps: Dict[str, Tuple[np.ndarray, np.ndarray]]):
    """캐시에 맵 저장"""
    with _cache_lock:
        # 캐시 크기 제한 - LRU 대신 간단히 오래된 것 제거
        if len(_map_cache) >= _MAX_CACHE_SIZE:
            oldest_key = next(iter(_map_cache))
            del _map_cache[oldest_key]
        _map_cache[cache_key] = maps


class FisheyeDewarper:
    """Fisheye lens image dewarping class for quad view transformation"""

    def __init__(self, image_width: int, image_height: int, 
                 center_x: Optional[int] = None, 
                 center_y: Optional[int] = None, 
                 radius: Optional[float] = None):
        """
        Initialize the dewarper
        
        Args:
            image_width: Input image width
            image_height: Input image height
            center_x: Fisheye center X coordinate (auto if None)
            center_y: Fisheye center Y coordinate (auto if None)
            radius: Fisheye radius (auto if None)
        """
        self.width = image_width
        self.height = image_height
        
        self.center_x = center_x if center_x is not None else image_width // 2
        self.center_y = center_y if center_y is not None else image_height // 2
        self.radius = radius if radius is not None else min(self.center_x, self.center_y) * 1.0
        
        self.quad_maps = None

    def _create_perspective_map(self, angle_center: float, angle_width: float,
                               fov_vertical: float, view_width: int,
                               view_height: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create perspective projection mapping (optimized version)

        Args:
            angle_center: Center angle in degrees
            angle_width: Horizontal field of view in degrees
            fov_vertical: Vertical field of view in degrees
            view_width: Output width
            view_height: Output height

        Returns:
            map_x, map_y: Coordinate maps for remapping
        """
        angle_center_rad = np.deg2rad(angle_center)
        angle_width_rad = np.deg2rad(angle_width)
        fov_vertical_rad = np.deg2rad(fov_vertical)

        # 1D 배열로 먼저 계산 후 브로드캐스팅 (메모리 효율)
        x_1d = np.arange(view_width, dtype=np.float32)
        y_1d = np.arange(view_height, dtype=np.float32)

        u_1d = (x_1d / view_width) - 0.5
        v_1d = 0.025 - (y_1d / view_height)

        theta_1d = angle_center_rad + u_1d * angle_width_rad
        phi_1d = v_1d * fov_vertical_rad

        # 브로드캐스팅으로 2D 계산 (중간 배열 최소화)
        cos_phi = np.cos(phi_1d)[:, np.newaxis]  # (height, 1)
        sin_phi = np.sin(phi_1d)[:, np.newaxis]  # (height, 1)
        cos_theta = np.cos(theta_1d)[np.newaxis, :]  # (1, width)
        sin_theta = np.sin(theta_1d)[np.newaxis, :]  # (1, width)

        # 최종 맵을 직접 계산 (중간 배열 생성 최소화)
        vec_x = cos_phi * cos_theta
        vec_y = cos_phi * sin_theta
        vec_z = np.broadcast_to(sin_phi, (view_height, view_width))

        # r_angle 계산
        xy_mag = np.sqrt(vec_x**2 + vec_y**2)
        r_angle = np.arctan2(xy_mag, -vec_z)

        # 명시적으로 중간 변수 해제
        del vec_z, xy_mag

        r = self.radius * r_angle / (np.pi / 2)
        del r_angle

        azimuth = np.arctan2(vec_y, vec_x)
        del vec_x, vec_y

        # 최종 결과 계산
        map_x = (self.center_x + r * np.cos(azimuth)).astype(np.float32)
        map_y = (self.center_y + r * np.sin(azimuth)).astype(np.float32)

        return map_x, map_y

    def initialize_maps(self, view_width: int = 800, view_height: int = 600, 
                       horizontal_fov: float = 100, vertical_fov: float = 80):
        """
        Initialize remapping maps for quad view
        
        Args:
            view_width: Width of each view
            view_height: Height of each view
            horizontal_fov: Horizontal field of view in degrees
            vertical_fov: Vertical field of view in degrees
        """
        self.quad_maps = {}
        angles = [('top', 0), ('right', 90), ('bottom', 180), ('left', 270)]
        
        for name, angle in angles:
            map_x, map_y = self._create_perspective_map(
                angle_center=angle,
                angle_width=horizontal_fov,
                fov_vertical=vertical_fov,
                view_width=view_width,
                view_height=view_height
            )
            self.quad_maps[name] = (map_x, map_y)

    def dewarp(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Dewarp fisheye image to 4 directional views
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Dictionary with dewarped images for each direction
        """
        if self.quad_maps is None:
            raise RuntimeError("initialize_maps() must be called first")
        
        views = {}
        for name in ['top', 'right', 'bottom', 'left']:
            map_x, map_y = self.quad_maps[name]
            views[name] = cv2.remap(image, map_x, map_y, 
                                   cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
        
        return views

    def create_quad_grid(self, views: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Combine 4 views into a 2x2 grid
        
        Args:
            views: Dictionary with images for each direction
            
        Returns:
            2x2 grid image
        """
        top_row = np.hstack([views['left'], views['top']])
        bottom_row = np.hstack([views['bottom'], views['right']])
        quad_grid = np.vstack([top_row, bottom_row])
        
        return quad_grid

    def add_labels(self, quad_grid: np.ndarray) -> np.ndarray:
        """
        Add labels to quad view
        
        Args:
            quad_grid: 2x2 grid image
            
        Returns:
            Image with labels added
        """
        result = quad_grid.copy()
        h, w = result.shape[:2]
        
        # Draw grid lines
        cv2.line(result, (w//2, 0), (w//2, h), (0, 255, 255), 3)
        cv2.line(result, (0, h//2), (w, h//2), (0, 255, 255), 3)
        
        # Add labels
        font = cv2.FONT_HERSHEY_DUPLEX
        label_config = [
            ("LEFT", 30, 50, (0, 0)),
            ("TOP", w//2 + 30, 50, (w//2, 0)),
            ("BOTTOM", 30, h//2 + 50, (0, h//2)),
            ("RIGHT", w//2 + 30, h//2 + 50, (w//2, h//2))
        ]
        
        for label, x, y, corner in label_config:
            (text_w, text_h), _ = cv2.getTextSize(label, font, 1.2, 2)
            cv2.rectangle(result,
                         (corner[0] + 20, corner[1] + 25),
                         (corner[0] + text_w + 40, corner[1] + text_h + 35),
                         (0, 0, 0), -1)
            cv2.putText(result, label, (x, y), font, 1.2, (0, 255, 0), 2)
        
        return result


def process_image_dewarp(image: np.ndarray,
                         view_width: int = 800,
                         view_height: int = 600,
                         horizontal_fov: float = 100,
                         vertical_fov: float = 80,
                         add_labels_flag: bool = False) -> Dict[str, Any]:
    """
    Process single image for dewarping (optimized with map caching)

    Args:
        image: Input image as numpy array
        view_width: Width of each view
        view_height: Height of each view
        horizontal_fov: Horizontal field of view
        vertical_fov: Vertical field of view
        add_labels_flag: Whether to add labels

    Returns:
        Dictionary containing:
            - quad_view: 2x2 grid image
            - views: Dictionary with individual views
            - timing_ms: Processing time in milliseconds
    """
    h, w = image.shape[:2]
    start_time = time.time()

    # 캐시 키 생성 및 조회
    cache_key = _get_cache_key(w, h, view_width, view_height, horizontal_fov, vertical_fov)
    cached_maps = _get_cached_maps(cache_key)

    if cached_maps is not None:
        # 캐시된 맵 사용 - 빠른 경로
        quad_maps = cached_maps
    else:
        # 맵 새로 생성 후 캐시
        dewarper = FisheyeDewarper(w, h)
        dewarper.initialize_maps(
            view_width=view_width,
            view_height=view_height,
            horizontal_fov=horizontal_fov,
            vertical_fov=vertical_fov
        )
        quad_maps = dewarper.quad_maps
        _set_cached_maps(cache_key, quad_maps)

    # 최종 배열 미리 할당 (중간 배열 제거 최적화)
    channels = image.shape[2] if len(image.shape) == 3 else 1
    quad_grid = np.empty((view_height * 2, view_width * 2, channels), dtype=image.dtype)

    # 직접 목표 위치에 remap (중간 배열 없음)
    positions = [
        ('left', 0, 0),
        ('top', 0, view_width),
        ('bottom', view_height, 0),
        ('right', view_height, view_width)
    ]

    for name, y_off, x_off in positions:
        map_x, map_y = quad_maps[name]
        target_slice = quad_grid[y_off:y_off + view_height, x_off:x_off + view_width]
        cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                  dst=target_slice, borderMode=cv2.BORDER_CONSTANT)

    if add_labels_flag:
        # 라벨 추가 (필요시에만)
        result = quad_grid.copy()
        h_grid, w_grid = result.shape[:2]

        cv2.line(result, (w_grid//2, 0), (w_grid//2, h_grid), (0, 255, 255), 3)
        cv2.line(result, (0, h_grid//2), (w_grid, h_grid//2), (0, 255, 255), 3)

        font = cv2.FONT_HERSHEY_DUPLEX
        label_config = [
            ("LEFT", 30, 50, (0, 0)),
            ("TOP", w_grid//2 + 30, 50, (w_grid//2, 0)),
            ("BOTTOM", 30, h_grid//2 + 50, (0, h_grid//2)),
            ("RIGHT", w_grid//2 + 30, h_grid//2 + 50, (w_grid//2, h_grid//2))
        ]

        for label, x, y, corner in label_config:
            (text_w, text_h), _ = cv2.getTextSize(label, font, 1.2, 2)
            cv2.rectangle(result,
                         (corner[0] + 20, corner[1] + 25),
                         (corner[0] + text_w + 40, corner[1] + text_h + 35),
                         (0, 0, 0), -1)
            cv2.putText(result, label, (x, y), font, 1.2, (0, 255, 0), 2)
        quad_grid = result

    processing_time = (time.time() - start_time) * 1000

    return {
        "quad_view": quad_grid,
        "views": {},  # 최적화로 개별 뷰는 더 이상 저장하지 않음
        "timing_ms": processing_time
    }


def create_output_images(result: Dict[str, Any]) -> Dict[str, bytes]:
    """
    Convert dewarped images to bytes for response
    
    Args:
        result: Result from process_image_dewarp
        
    Returns:
        Dictionary with image bytes for each view
    """
    output = {}
    
    # Convert quad view to bytes
    _, buffer = cv2.imencode('.png', result['quad_view'])
    output['quad_view'] = buffer.tobytes()
    
    # Convert individual views to bytes
    for name, view_image in result['views'].items():
        _, buffer = cv2.imencode('.png', view_image)
        output[f'view_{name}'] = buffer.tobytes()
    
    return output