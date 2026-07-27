"""
Image split and rotate module
Splits image horizontally and rotates bottom half 180 degrees
"""

import cv2
import numpy as np
import time
from typing import Dict, Any, Optional
import io


class SplitRotator:
    """Class for splitting and rotating images"""
    
    def __init__(self):
        """Initialize the split rotator"""
        pass
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Split image horizontally and rotate bottom half 180 degrees
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Processed image with rotated bottom half
        """
        height, width = image.shape[:2]
        
        # Split at midpoint
        mid_point = height // 2
        top_half = image[:mid_point, :]
        bottom_half = image[mid_point:, :]
        
        # Rotate bottom half 180 degrees
        bottom_rotated = cv2.rotate(bottom_half, cv2.ROTATE_180)
        
        # Stack vertically
        result = np.vstack([top_half, bottom_rotated])
        
        return result


def process_split_rotate(image: np.ndarray, 
                         output_format: str = "png") -> Dict[str, Any]:
    """
    Process image with split and rotate
    
    Args:
        image: Input image as numpy array
        output_format: Output image format (png, jpg, jpeg)
        
    Returns:
        Dictionary containing:
            - processed_image: Processed image array
            - original_size: Tuple of (width, height) 
            - split_point: Y coordinate where split occurred
            - timing_ms: Processing time in milliseconds
    """
    start_time = time.time()
    
    height, width = image.shape[:2]
    split_point = height // 2
    
    # Create processor and process image
    processor = SplitRotator()
    result_image = processor.process(image)
    
    processing_time = (time.time() - start_time) * 1000
    
    return {
        "processed_image": result_image,
        "original_size": (width, height),
        "split_point": split_point,
        "timing_ms": processing_time
    }


def create_output_image(result: Dict[str, Any], 
                       output_format: str = "png") -> bytes:
    """
    Convert processed image to bytes
    
    Args:
        result: Result from process_split_rotate
        output_format: Output format (png, jpg, jpeg)
        
    Returns:
        Image bytes
    """
    # Determine encoding format
    if output_format.lower() in ['jpg', 'jpeg']:
        encode_format = '.jpg'
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    else:
        encode_format = '.png'
        encode_params = []
    
    # Encode image
    _, buffer = cv2.imencode(encode_format, result['processed_image'], encode_params)
    return buffer.tobytes()


def create_comparison_image(original: np.ndarray, 
                           processed: np.ndarray) -> np.ndarray:
    """
    Create side-by-side comparison image
    
    Args:
        original: Original image
        processed: Processed image
        
    Returns:
        Side-by-side comparison image
    """
    # Ensure same height
    height = max(original.shape[0], processed.shape[0])
    
    # Resize if needed
    if original.shape[0] != height:
        scale = height / original.shape[0]
        new_width = int(original.shape[1] * scale)
        original = cv2.resize(original, (new_width, height))
    
    if processed.shape[0] != height:
        scale = height / processed.shape[0]
        new_width = int(processed.shape[1] * scale)
        processed = cv2.resize(processed, (new_width, height))
    
    # Add separator line
    separator = np.ones((height, 5, 3), dtype=np.uint8) * 128
    
    # Concatenate horizontally
    comparison = np.hstack([original, separator, processed])
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(comparison, "Original", (20, 40), font, 1.5, (0, 255, 0), 2)
    cv2.putText(comparison, "Processed", (original.shape[1] + 25, 40), font, 1.5, (0, 255, 0), 2)
    
    return comparison