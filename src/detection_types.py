"""
Detection data types
Shared between inference_engine and logging_object to avoid circular imports
"""
from typing import Dict, Any, Tuple, List
from dataclasses import dataclass


@dataclass
class Detection:
    """Detection result"""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'class': self.class_name,
            'confidence': float(self.confidence),
            'x': int(self.bbox[0]),
            'y': int(self.bbox[1]),
            'w': int(self.bbox[2]),
            'h': int(self.bbox[3])
        }


@dataclass
class InferenceResult:
    """Complete inference result"""
    fire_detections: List[Detection]
    smoke_detections: List[Detection]
    person_detections: List[Detection]
    plate_detections: List[Detection]
    fire_confidence: float
    smoke_confidence: float
    inference_time_ms: int
    anonymization_time_ms: int
    device_used: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'fire_confidence': float(self.fire_confidence),
            'smoke_confidence': float(self.smoke_confidence),
            'detections': {
                'fire': [d.to_dict() for d in self.fire_detections],
                'smoke': [d.to_dict() for d in self.smoke_detections]
            },
            'anonymization': {
                'persons': [d.to_dict() for d in self.person_detections],
                'plates': [d.to_dict() for d in self.plate_detections]
            },
            'timing': {
                'inference_ms': self.inference_time_ms,
                'anonymization_ms': self.anonymization_time_ms
            },
            'device': self.device_used
        }