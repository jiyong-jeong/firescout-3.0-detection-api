
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_snake

from src.detection_types import Detection

class ImageDataObject(BaseModel):
    id: Optional[str] = None
    camera_uuid: Optional[str] = Field(None, alias="cameraUuid")
    rtsp_url: Optional[str] = Field(None, alias="rtspUrl")
    capture_start_timestamp: Optional[int] = Field(None, alias="captureStartTimestamp")
    capture_end_timestamp: Optional[int] = Field(None, alias="captureEndTimestamp")
    queue_start_timestamp: Optional[int] = Field(None, alias="queueStartTimestamp")
    queue_end_timestamp: Optional[int] = Field(None, alias="queueEndTimestamp")
    consume_start_timestamp: Optional[int] = Field(None, alias="consumeStartTimestamp")
    consume_end_timestamp: Optional[int] = Field(None, alias="consumeEndTimestamp")
    inference_request_start_timestamp: Optional[int] = Field(None, alias="inferenceRequestStartTimestamp")
    inference_request_end_timestamp: Optional[int] = Field(None, alias="inferenceRequestEndTimestamp")
    reference_count: Optional[int] = Field(None, alias="referenceCount")
    released: Optional[bool] = Field(None, alias="released")

    model_config = ConfigDict(
        populate_by_name=True,
        allow_population_by_field_name = True
    )
    
class InferenceLoggingDataObject(ImageDataObject):
    detection_queue_task_id: Optional[str] = Field(None, alias="detectionQueueTaskId")
    detection_queue_start_timestamp: Optional[int] = Field(None, alias="detectionQueueStartTimestamp")
    detection_queue_end_timestamp: Optional[int] = Field(None, alias="detectionQueueEndTimestamp")
    fire_and_smoke_detection_start_timestamp: Optional[int] = Field(None, alias="fireAndSmokeDetectionStartTimestamp")
    fire_and_smoke_detection_end_timestamp: Optional[int] = Field(None, alias="fireAndSmokeDetectionEndTimestamp")
    anonymization_human_start_timestamp: Optional[int] = Field(None, alias="anonymizationHumanStartTimestamp")
    anonymization_human_end_timestamp: Optional[int] = Field(None, alias="anonymizationHumanEndTimestamp")
    anonymization_plate_start_timestamp: Optional[int] = Field(None, alias="anonymizationPlateStartTimestamp")
    anonymization_plate_end_timestamp: Optional[int] = Field(None, alias="anonymizationPlateEndTimestamp")
    anonymization_blur_start_timestamp: Optional[int] = Field(None, alias="anonymizationBlurStartTimestamp")
    anonymization_blur_end_timestamp: Optional[int] = Field(None, alias="anonymizationBlurEndTimestamp")
    event_request_start_timestamp: Optional[int] = Field(None, alias="eventRequestStartTimestamp")
    fire_confidence_ai_box: Optional[float] = Field(None, alias="fireConfidenceAiBox")
    smoke_confidence_ai_box: Optional[float] = Field(None, alias="smokeConfidenceAiBox")
    person_confidence_ai_box: Optional[float] = Field(None, alias="personConfidenceAiBox")
    plate_confidence_ai_box: Optional[float] = Field(None, alias="plateConfidenceAiBox")
    fire_detections: List[Detection] = Field(default_factory=list, alias="fireDetections")
    smoke_detections: List[Detection] = Field(default_factory=list, alias="smokeDetections")
    person_detections: List[Detection] = Field(default_factory=list, alias="personDetections")
    plate_detections: List[Detection] = Field(default_factory=list, alias="plateDetections")
    
    def printString(self) -> str:
        data = self.model_dump(by_alias=True)
        values = [str(v) if v is not None else "" for v in data.values()]
        return ",".join(values)
     
__all__ = [
    'ImageDataObject',
    'InferenceLoggingDataObject'
]
