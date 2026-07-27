"""
Firescout Detection API v2
Unified detection service with cloud integration and platform optimizations
"""
# Configure logging before other imports
import asyncio
import logging
import os
from pydantic import BaseModel
from src.logging_object import InferenceLoggingDataObject

# Suppress noisy loggers
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("multipart").setLevel(logging.WARNING)
logging.getLogger("multipart.multipart").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

# Set environment variable to disable multipart debug logs
os.environ["MULTIPART_DEBUG"] = "0"

from contextlib import asynccontextmanager
import time
import json
import tempfile
import shutil
import signal
import cv2
import numpy
from pathlib import Path
from typing import Dict, Any, Optional
import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from src.logger import logger, log_inference, log_cloud_event
from src.log_middleware import LogMiddleware
from src.platform_detector import get_platform_detector
from src.config_manager import get_config_manager
from src.cloud_service import CloudService, CloudEvent
from src.inference_engine import InferenceEngine
from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary
from src.async_inference_service import AsyncInferenceService
from src.fisheye_dewarper import process_image_dewarp, create_output_images
from src.split_rotator import process_split_rotate, create_output_image, create_comparison_image
from src.image_preprocessor import ImagePreprocessor
from src.metrics_manager import MetricsManager, get_metrics_manager


# Global instances
metrics_manager: Optional[MetricsManager] = None
config_manager: Optional[Any] = None
inference_engine: Optional[InferenceEngine] = None
cloud_service: Optional[CloudService] = None
platform_detector: Optional[Any] = None
async_inference: Optional[AsyncInferenceService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global config_manager, inference_engine, cloud_service, platform_detector, metrics_manager

    # Initialize metrics manager for this worker
    metrics_manager = get_metrics_manager()
    if metrics_manager:
        logger.info(f"Metrics manager initialized for worker PID: {os.getpid()}")

    # Load configuration
    config_manager = get_config_manager()
    config = config_manager.config

    # Detect platform
    platform_detector = get_platform_detector()
    platform_detector.log_info()
    config_manager.log_config()
    
    # Load encryption credentials
    binary_file_path = "credentials.bin"
    ENC_KEY, ENC_IV = load_credentials_from_binary(binary_file_path)
    if ENC_KEY is None or ENC_IV is None:
        logger.error("Failed to load credentials from binary.")
        os.kill(os.getpid(), signal.SIGTERM)
        return
    
    # Decrypt model files
    MODEL_SOURCE_DIR = Path("./model")
    TEMP_DECRYPTED_DIR_NAME_PREFIX = "fastapi_decrypted_models_"
    
    app.state.TEMP_DECRYPTED_DIR_PATH = Path(tempfile.mkdtemp(prefix=TEMP_DECRYPTED_DIR_NAME_PREFIX))
    logger.info(f"Temporary decrypted folder: {app.state.TEMP_DECRYPTED_DIR_PATH}")
    
    app.state.DECRYPTED_FILES_MAP = {}
    
    if MODEL_SOURCE_DIR.is_dir():
        logger.info("Decrypting model files...")
        for item_path in MODEL_SOURCE_DIR.iterdir():
            if item_path.is_file() and item_path.suffix == '.encrypted':
                try:
                    parsed_path = os.path.join(
                        app.state.TEMP_DECRYPTED_DIR_PATH,
                        item_path.stem  # Remove .encrypted extension
                    )
                    
                    decrypt_file_aes256_cbc(item_path, parsed_path, ENC_KEY, ENC_IV)
                    app.state.DECRYPTED_FILES_MAP[item_path.name] = str(parsed_path)
                    logger.info(f"Decrypted: {item_path.name} -> {parsed_path}")
                    
                except Exception as e:
                    logger.error(f"Failed to decrypt {item_path.name}: {e}")
        
        # List all decrypted files
        logger.info("Decrypted files in temp directory:")
        for f in app.state.TEMP_DECRYPTED_DIR_PATH.iterdir():
            logger.info(f"  - {f.name} ({f.stat().st_size / 1024 / 1024:.1f} MB)")
    
    # Update model paths in config to use decrypted versions
    if config.inference.fire_model_path.endswith('best.onnx'):
        model_name = os.path.basename(config.inference.fire_model_path)
        decrypted_path = os.path.join(app.state.TEMP_DECRYPTED_DIR_PATH, model_name)
        if os.path.exists(decrypted_path):
            config.inference.fire_model_path = decrypted_path
    
    # Update anonymization model paths to use decrypted versions
    # Check if decrypted YOLO v3 files exist
    coco_path_decrypted = os.path.join(app.state.TEMP_DECRYPTED_DIR_PATH, config.anonymization.coco_path)
    plate_path_decrypted = os.path.join(app.state.TEMP_DECRYPTED_DIR_PATH, config.anonymization.plate_path)
    
    if os.path.exists(coco_path_decrypted) and os.path.exists(plate_path_decrypted):
        # Set environment variables with full paths to decrypted files
        os.environ['COCO_PATH'] = config.anonymization.coco_path
        os.environ['PLATE_PATH'] = config.anonymization.plate_path
        logger.info(f"Anonymization models found in decrypted folder")
        config.anonymization.coco_path = coco_path_decrypted
        config.anonymization.plate_path = plate_path_decrypted
    else:
        logger.info(f"Anonymization models not found in decrypted folder")
        logger.info(f"Expected: {coco_path_decrypted} and {plate_path_decrypted}")
    
    logger.info(f"AnonymizationTool will look for models in: {app.state.TEMP_DECRYPTED_DIR_PATH}")
    
    # Initialize inference engine
    logger.info("Initializing inference engine...")
    
    # Check if optimized engine is requested
    use_optimized = os.getenv("USE_OPTIMIZED_ENGINE", "false").lower() == "true"
    
    if use_optimized:
        from src.optimized_inference_engine import OptimizedInferenceEngine
        logger.info("Using optimized inference engine")
        inference_engine = OptimizedInferenceEngine(
            inference_config=config.inference,
            anonymization_config=config.anonymization,
            temp_coco_path=config.anonymization.coco_path,
            temp_plate_path=config.anonymization.plate_path,
            model_pool_size=int(os.getenv("MODEL_POOL_SIZE", "2")),
            thread_pool_size=int(os.getenv("THREAD_POOL_SIZE", "4"))
        )
        await inference_engine.initialize()
    else:
        inference_engine = InferenceEngine(
            inference_config=config.inference,
            anonymization_config=config.anonymization,
            temp_path=str(app.state.TEMP_DECRYPTED_DIR_PATH)
        )

        inference_engine.load_models()
    
    # Initialize cloud service
    if config.cloud.enabled:
        logger.info("Initializing cloud service...")
        cloud_service = CloudService(config.cloud, config.anonymization, config.server.version)
        await cloud_service.__aenter__()
        
        
        # 주기적으로 sync_backend_to_cloud 호출
        async def periodic_sync():
            while True:
                try:
                    result = await cloud_service.sync_backend_to_cloud()
                    # logger.warning(f"Periodic sync result: {result}")
                    is_vlm_bypass = result.get("isVlmBypass", False)
                    is_captured_image_upload = result.get("isCapturedImageUpload", False)
                    is_inference_bypass = result.get("isInferenceBypass", True)
                    is_anonymization_bypass = result.get("isAnonymizationBypass", False)
                    fire_threshold = result.get("fireThreshold", 0.1)
                    smoke_threshold = result.get("smokeThreshold", 0.1)
                    person_threshold = result.get("personThreshold", 0.1)
                    plate_threshold = result.get("plateThreshold", 0.1)
                    image_capture_interval = result.get("imageCaptureInterval", 10)
                    cameras = result.get("cameras", [])
                    
                    # 카메라 데이터 상세 로깅 (디버깅용)
                    if cameras:
                        logger.info(f"[동기화 디버그] 받은 카메라 데이터 샘플: {cameras[0] if cameras else 'None'}")
                    
                    logger.warning(f"isVlmBypass: {is_vlm_bypass}, isCapturedImageUpload: {is_captured_image_upload}, isInferenceBypass: {is_inference_bypass}, isAnonymizationBypass: {is_anonymization_bypass}, "
                        f"fireThreshold: {fire_threshold}, smokeThreshold: {smoke_threshold}, personThreshold: {person_threshold}, plateThreshold: {plate_threshold}, "
                        f"imageCaptureInterval: {image_capture_interval}, cameras: {len(cameras)} cameras")
                    config.cloud.bypass_inference = is_vlm_bypass
                    config.cloud.upload_camera_image = is_captured_image_upload
                    config.cloud.fire_threshold = fire_threshold
                    config.cloud.smoke_threshold = smoke_threshold
                    config.inference.enable = not is_inference_bypass
                    config.anonymization.enabled = not is_anonymization_bypass
                    config.cloud.person_threshold = person_threshold
                    config.cloud.plate_threshold = plate_threshold
                    config.cloud.image_capture_interval = image_capture_interval
                    config.cloud.cameras = cameras  # 기존 list 형태 유지 (호환성)
                    
                    # sync_cameras를 Map 형태로 변환
                    from datetime import datetime
                    sync_cameras_map = {}
                    for camera in cameras:
                        uuid = camera.get('uuid')
                        # 백엔드에서 rtspUrl 필드로 전달될 수 있음
                        rtsp_url = camera.get('rtspUrl') or camera.get('rtsp_url') or ''
                        # 백엔드에서 cameraType 필드로 전달될 수 있음
                        camera_type = camera.get('cameraType') or camera.get('type') or 'NORMAL'
                        if uuid:
                            sync_cameras_map[uuid] = {
                                'updatedAt': datetime.now().isoformat(),
                                'rtspUrl': rtsp_url,
                                'type': camera_type  # 카메라 타입 추가
                            }
                            # 카메라 타입 로깅
                            
                    config.cloud.sync_cameras = sync_cameras_map
                    
                    # 카메라 타입 요약 로깅
                    type_summary = {}
                    for uuid, cam_info in sync_cameras_map.items():
                        cam_type = cam_info.get('type', 'NORMAL')
                        type_summary[cam_type] = type_summary.get(cam_type, 0) + 1
                    
                    logger.warning(f"config.cloud.bypass_inference: {config.cloud.bypass_inference}, config.cloud.upload_camera_image: {config.cloud.upload_camera_image}, "
                                      f"config.inference.enable: {config.inference.enable}, config.anonymization.enable: {config.anonymization.enabled}, "
                                        f"config.cloud.fire_threshold: {config.cloud.fire_threshold}, config.cloud.smoke_threshold: {config.cloud.smoke_threshold}, "
                                        f"config.cloud.person_threshold: {config.cloud.person_threshold}, config.cloud.plate_threshold: {config.cloud.plate_threshold}, "
                                        f"config.cloud.image_capture_interval: {config.cloud.image_capture_interval}, cameras count: {len(config.cloud.cameras)}")
                                        
                except Exception as e:
                    logger.error(f"Periodic sync failed: {e}")
                finally:
                    await asyncio.sleep(10)  # 60초마다 실행
                    
                
                
        # 백그라운드 태스크 시작
        asyncio.create_task(periodic_sync())
    
    # Initialize async inference service
    global async_inference
    async_inference = AsyncInferenceService(
        inference_engine=inference_engine,
        cloud_service=cloud_service,
        max_workers=4,  # Adjust based on your system
        max_queue_size=100,
        task_ttl_minutes=5
    )
    await async_inference.start()
    
    # Store in app state
    app.state.config = config
    app.state.inference_engine = inference_engine
    app.state.cloud_service = cloud_service
    app.state.async_inference = async_inference
    
    logger.info("=" * 60)
    logger.info("FIRESCOUT DETECTION API V2 READY")
    logger.info("=" * 60)
    
    yield
    
    # Cleanup
    logger.info("Shutting down...")
    
    if async_inference:
        await async_inference.stop()
    
    if cloud_service:
        await cloud_service.__aexit__(None, None, None)
    
    if inference_engine:
        inference_engine.cleanup()

    # Clean up metrics shared memory
    if metrics_manager:
        MetricsManager.cleanup()

    # Clean up decrypted files
    temp_dir = getattr(app.state, "TEMP_DECRYPTED_DIR_PATH", None)
    if temp_dir and temp_dir.exists():
        try:
            shutil.rmtree(temp_dir)
            logger.info(f"Cleaned up temporary folder: {temp_dir}")
        except Exception as e:
            logger.error(f"Failed to clean up temporary folder: {e}")
    
    logger.info("Shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="Firescout Detection API",
    version="v1.9.0",
    lifespan=lifespan
)

# Add middleware
app.add_middleware(LogMiddleware)

# CORS settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint"""
    config = app.state.config
    return {
        "service": "Firescout Detection API",
        "version": config.server.version,
        "status": "running"
    }


@app.get("/version")
async def get_version():
    """Get Docker image version"""
    config = app.state.config
    return {"version": config.server.version}


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    health = {
        "status": "healthy",
        "timestamp": time.time(),
        "platform": platform_detector.hardware_info.platform.value if platform_detector else "unknown",
        "device": inference_engine.device if inference_engine else "unknown"
    }
    
    # Check cloud service health
    if cloud_service:
        cloud_health = await cloud_service.health_check()
        health["cloud"] = cloud_health
    
    return health


@app.get("/cameras/sync")
async def get_sync_cameras():
    """Get synchronized cameras and capture interval configuration"""
    config = app.state.config
    
    # Convert sync_cameras dict to list format for easier consumption
    cameras_list = []
    if hasattr(config.cloud, 'sync_cameras'):
        for uuid, camera_info in config.cloud.sync_cameras.items():
            cameras_list.append({
                "uuid": uuid,
                "rtspUrl": camera_info.get('rtspUrl', ''),
                "type": camera_info.get('type', 'NORMAL'),  # 카메라 타입 추가
                "updatedAt": camera_info.get('updatedAt', '')
            })
    
    return {
        "success": True,
        "imageCaptureInterval": config.cloud.image_capture_interval,
        "totalCameras": len(cameras_list),
        "cameras": cameras_list
    }


@app.get("/stats")
async def get_statistics():
    """Get service statistics"""
    stats = {
        "platform": platform_detector.to_dict() if platform_detector else {},
        "inference": inference_engine.get_model_info() if inference_engine else {},
        "cloud": cloud_service.get_stats() if cloud_service else {}
    }
    return stats


@app.get("/metrics")
async def get_metrics():
    """
    Get aggregated processing metrics from the PREVIOUS (completed) period.
    This shows the last completed period's stats (e.g., yesterday's metrics in production).

    Returns:
        - per_worker: Individual worker metrics (processing time and call count)
        - totals: Sum of all worker metrics
        - averages: Average processing times (total_time / total_count)
        - period_info: Information about the completed period
    """
    if not metrics_manager:
        raise HTTPException(status_code=503, detail="Metrics manager not initialized")

    return JSONResponse(content=metrics_manager.get_aggregated_metrics())


@app.get("/metrics/current")
async def get_current_metrics():
    """
    Get currently collecting metrics (not yet completed).
    Use this to see real-time collection status for the current period.

    Returns:
        - per_worker: Individual worker metrics being collected
        - totals: Sum of all worker metrics
        - averages: Average processing times so far
        - period_info: Information about the current collection period
    """
    if not metrics_manager:
        raise HTTPException(status_code=503, detail="Metrics manager not initialized")

    return JSONResponse(content=metrics_manager.get_current_metrics())


@app.post("/metrics/reset")
async def reset_metrics():
    """Force reset all metrics."""
    if not metrics_manager:
        raise HTTPException(status_code=503, detail="Metrics manager not initialized")

    metrics_manager.force_reset()
    return JSONResponse(content={"status": "success", "message": "Metrics reset successfully"})


@app.post("/process")
async def process_unified(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    camera_uuid: str = Form("unknown"),
    conf_threshold: Optional[float] = Form(None),
    iou_threshold: Optional[float] = Form(None),
    send_to_cloud: bool = Form(True)
):
    """
    Unified processing endpoint - fire detection + anonymization + cloud
    This is the new recommended endpoint for AI-Box integration
    """
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    start_time = time.time()
    
    # Read image
    # Note: Don't use file.seek(0) with UploadFile - it may cause issues
    image_data = await file.read()
    image_size_mb = len(image_data) / (1024 * 1024)
    img = cv2.imdecode(numpy.fromstring(image_data, numpy.uint8), cv2.IMREAD_UNCHANGED)
    
    if len(image_data) == 0:
        logger.error("Received empty image data")
        raise HTTPException(status_code=400, detail="Empty image data")
    
    # Verify it's a valid image
    try:
        from PIL import Image
        import io
        test_img = Image.open(io.BytesIO(image_data))
    except Exception as e:
        logger.error(f"Invalid image data: {e}")
        # Save the problematic data for debugging
        import tempfile
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.bin', delete=False) as f:
            f.write(image_data)
            logger.error(f"Saved problematic data to: {f.name}")
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
    
    # Override thresholds if provided
    original_conf = inference_engine.inference_config.conf_threshold
    original_iou = inference_engine.inference_config.iou_threshold
    
    if conf_threshold is not None:
        inference_engine.inference_config.conf_threshold = conf_threshold
    if iou_threshold is not None:
        inference_engine.inference_config.iou_threshold = iou_threshold
    
    try:
        # Run complete inference pipeline
        result = await inference_engine.process_image(
            img=img,
            run_anonymization=False  # Always run for cloud events
        )
        
        # Prepare response
        response = {
            "success": True,
            "camera_uuid": camera_uuid,
            "filename": file.filename,
            "image_size_mb": round(image_size_mb, 2),
            "fire_confidence": result.fire_confidence,
            "smoke_confidence": result.smoke_confidence,
            "detections": {
                "fire": len(result.fire_detections),
                "smoke": len(result.smoke_detections),
                "persons": len(result.person_detections),
                "plates": len(result.plate_detections)
            },
            "timing": {
                "inference_ms": result.inference_time_ms,
                "anonymization_ms": result.anonymization_time_ms,
                "total_ms": int((time.time() - start_time) * 1000)
            },
            "device": result.device_used,
            "cloud_queued": False
        }
        
        # Check if we should send to cloud
        config = app.state.config
        should_send = (
            send_to_cloud and
            cloud_service and
            config.cloud.enabled and
            (result.fire_confidence >= config.cloud.fire_threshold or
             result.smoke_confidence >= config.cloud.smoke_threshold)
        )
        
        if should_send:
            # Create cloud event
            event = CloudEvent(
                camera_uuid=camera_uuid,
                image_id=f"{camera_uuid}_{int(time.time()*1000)}",
                image_data=image_data,
                fire_confidence=result.fire_confidence,
                smoke_confidence=result.smoke_confidence,
                detections=[d.to_dict() for d in result.fire_detections + result.smoke_detections],
                credential_regions=[d.to_dict() for d in result.person_detections + result.plate_detections]
            )
            
            # Send to cloud in background
            background_tasks.add_task(
                cloud_service.send_detection_event,
                event,
                # False  # Apply blur
            )
            response["cloud_queued"] = True
            
            logger.info(
                f"Detection event queued for cloud: camera={camera_uuid}, "
                f"fire={result.fire_confidence:.3f}, smoke={result.smoke_confidence:.3f}"
            )
        
        return JSONResponse(content=response)
        
    finally:
        # Restore original thresholds
        inference_engine.inference_config.conf_threshold = original_conf
        inference_engine.inference_config.iou_threshold = original_iou

@app.post("/process/async")
async def process_async(
    file: UploadFile = File(...), 
    data: str = Form(...), # ImageData.toString()으로 전달된 문자열
    conf_threshold: Optional[float] = Form(None),
    iou_threshold: Optional[float] = Form(None),
    send_to_cloud: bool = Form(True)
):
    """
    Asynchronous processing endpoint - returns immediately with task ID
    Use /process/async/{task_id} to check status
    """
    if not async_inference:
        raise HTTPException(status_code=503, detail="Async service not initialized")
    
    # 1. Read image data
    image = await file.read()
    
    if len(image) == 0:
        raise HTTPException(status_code=400, detail="Empty image data")
    
    # 1. 데이터 확인
    # logger.warning(f"{data}")

    # 2. JSON 파싱 시도
    try:
        data_dict = json.loads(data)
        inference_data = InferenceLoggingDataObject(**data_dict)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid ImageData JSON: {str(e)}")

    # 3. cameraUuid 등 필요한 필드 사용
    camera_uuid = inference_data.camera_uuid if inference_data.camera_uuid else "unknown"
    inference_data.inference_request_end_timestamp = int(time.time() * 1000)
    # Quick validation
    try:
        from PIL import Image
        import io
        Image.open(io.BytesIO(image))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
    
    # 4. 카메라 타입 확인 및 자동 전처리 적용
    config = app.state.config
    sync_cameras = getattr(config.cloud, 'sync_cameras', {}) if hasattr(config.cloud, 'sync_cameras') else {}
    
    # ImagePreprocessor 인스턴스 생성 (환경변수 자동 확인)
    preprocessor = ImagePreprocessor()
    
    # 자동 전처리 수행
    processed_image_data, preprocessing_info, camera_type = preprocessor.process_auto(
        image_data=image,
        camera_uuid=camera_uuid,
        sync_cameras=sync_cameras
    )
    
    # 전처리된(또는 원본) 이미지로 비동기 추론 제출
    task_id = await async_inference.submit_task(
        inference_logging_data_object=inference_data,
        filename=file.filename,
        image_data=processed_image_data,
        send_to_cloud=send_to_cloud
    )
    
    # Update processed_cameras with current processing info
    from datetime import datetime
    config.cloud.processed_cameras[camera_uuid] = datetime.now().isoformat()
    
    # 응답 생성 (전처리 정보 포함)
    response_content = {
        "task_id": task_id,
        "status": "pending",
        "camera_uuid": camera_uuid,
        "camera_type": camera_type,
        "filename": file.filename,
        "check_url": f"/process/async/{task_id}"
    }
    
    # 전처리 정보가 있으면 추가
    if preprocessing_info:
        response_content["preprocessing"] = preprocessing_info
    
    return JSONResponse(content=response_content, status_code=202)


@app.get("/process/async/{task_id}")
async def get_async_task_status(task_id: str):
    """Get status of async processing task"""
    if not async_inference:
        raise HTTPException(status_code=503, detail="Async service not initialized")
    
    result = await async_inference.get_task_status(task_id)
    if not result:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return JSONResponse(content=result)


@app.get("/process/async/{task_id}/wait")
async def wait_for_async_task(
    task_id: str,
    timeout: float = 30.0
):
    """Wait for async task completion (long polling)"""
    if not async_inference:
        raise HTTPException(status_code=503, detail="Async service not initialized")
    
    result = await async_inference.get_task_result(task_id, timeout=timeout)
    if not result:
        raise HTTPException(status_code=408, detail="Request timeout")
    
    return JSONResponse(content=result)


@app.post("/process/dewarp/async")
async def process_dewarp_async(
    file: UploadFile = File(...),
    data: str = Form(...),  # ImageData.toString()으로 전달된 문자열
    conf_threshold: Optional[float] = Form(None),
    iou_threshold: Optional[float] = Form(None),
    send_to_cloud: bool = Form(True)
):
    """
    어안렌즈 이미지를 디워핑 후 화재 탐지를 비동기로 수행
    
    1. 어안렌즈 이미지를 quad view로 디워핑 (이미지 크기 기반 자동 파라미터)
    2. 변환된 이미지로 화재/연기 탐지 수행
    3. 비동기 추적을 위한 task ID 반환
    """
    if not async_inference:
        raise HTTPException(status_code=503, detail="Async service not initialized")
    
    # 이미지 읽기 및 검증
    image_data = await file.read()
    
    if len(image_data) == 0:
        raise HTTPException(status_code=400, detail="Empty image data")
    
    # ImageData JSON 파싱
    try:
        data_dict = json.loads(data)
        inference_data = InferenceLoggingDataObject(**data_dict)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid ImageData JSON: {str(e)}")
    
    camera_uuid = inference_data.camera_uuid if inference_data.camera_uuid else "unknown"
    inference_data.inference_request_end_timestamp = int(time.time() * 1000)
    
    # 이미지 형식 검증
    try:
        from PIL import Image
        import io
        Image.open(io.BytesIO(image_data))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
    
    # ImagePreprocessor를 사용하여 FISHEYE 처리
    preprocessor = ImagePreprocessor()
    processed_image_data, preprocessing_info = preprocessor.process(image_data, camera_uuid, 'FISHEYE')
    
    # 디워핑 실패시 에러 처리
    if preprocessing_info is None:
        raise HTTPException(status_code=400, detail="Dewarping failed")
    
    # 디워핑된 이미지로 비동기 추론 제출
    task_id = await async_inference.submit_task(
        inference_logging_data_object=inference_data,
        filename=f"dewarped_{file.filename}",
        image_data=processed_image_data,
        send_to_cloud=send_to_cloud
    )
    
    # 처리된 카메라 업데이트
    from datetime import datetime
    config = app.state.config
    config.cloud.processed_cameras[camera_uuid] = datetime.now().isoformat()
    
    # 작업 정보 반환
    return JSONResponse(
        content={
            "task_id": task_id,
            "status": "pending",
            "camera_uuid": camera_uuid,
            "filename": f"dewarped_{file.filename}",
            "preprocessing": preprocessing_info,
            "check_url": f"/process/async/{task_id}"
        },
        status_code=202
    )


@app.post("/process/split-rotate/async")
async def process_split_rotate_async(
    file: UploadFile = File(...),
    data: str = Form(...),  # ImageData.toString()으로 전달된 문자열
    conf_threshold: Optional[float] = Form(None),
    iou_threshold: Optional[float] = Form(None),
    send_to_cloud: bool = Form(True)
):
    """
    이미지를 분할/회전 후 화재 탐지를 비동기로 수행
    
    1. 이미지를 수평으로 분할하고 하단을 180도 회전
    2. 변환된 이미지로 화재/연기 탐지 수행
    3. 비동기 추적을 위한 task ID 반환
    """
    if not async_inference:
        raise HTTPException(status_code=503, detail="Async service not initialized")
    
    # 이미지 읽기 및 검증
    image_data = await file.read()
    
    if len(image_data) == 0:
        raise HTTPException(status_code=400, detail="Empty image data")
    
    # ImageData JSON 파싱
    try:
        data_dict = json.loads(data)
        inference_data = InferenceLoggingDataObject(**data_dict)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid ImageData JSON: {str(e)}")
    
    camera_uuid = inference_data.camera_uuid if inference_data.camera_uuid else "unknown"
    inference_data.inference_request_end_timestamp = int(time.time() * 1000)
    
    # 이미지 형식 검증
    try:
        from PIL import Image
        import io
        Image.open(io.BytesIO(image_data))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
    
    # ImagePreprocessor를 사용하여 DEWARPED_FISHEYE 처리
    preprocessor = ImagePreprocessor()
    processed_image_data, preprocessing_info = preprocessor.process(image_data, camera_uuid, 'DEWARPED_FISHEYE')
    
    # 분할/회전 실패시 에러 처리
    if preprocessing_info is None:
        raise HTTPException(status_code=400, detail="Split-rotate failed")
    
    # 처리된 이미지로 비동기 추론 제출
    task_id = await async_inference.submit_task(
        inference_logging_data_object=inference_data,
        filename=f"split_rotated_{file.filename}",
        image_data=processed_image_data,
        send_to_cloud=send_to_cloud
    )
    
    # 처리된 카메라 업데이트
    from datetime import datetime
    config = app.state.config
    config.cloud.processed_cameras[camera_uuid] = datetime.now().isoformat()
    
    # 작업 정보 반환
    return JSONResponse(
        content={
            "task_id": task_id,
            "status": "pending",
            "camera_uuid": camera_uuid,
            "filename": f"split_rotated_{file.filename}",
            "preprocessing": preprocessing_info,
            "check_url": f"/process/async/{task_id}"
        },
        status_code=202
    )


@app.get("/process/async/stats")
async def get_async_stats():
    """Get async processing statistics"""
    if not async_inference:
        raise HTTPException(status_code=503, detail="Async service not initialized")
    
    return JSONResponse(content=async_inference.get_stats())


@app.post("/inference")
async def inference_legacy(
    file: UploadFile = File(...),
    output: str = Form("default"),
    timestamp: str = Form(str(int(time.time())))
):
    """
    Legacy inference endpoint - fire/smoke detection only
    Maintained for backward compatibility
    """
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    # Read image
    image_data = await file.read()
    img = cv2.imdecode(numpy.fromstring(image_data, numpy.uint8), cv2.IMREAD_UNCHANGED)
    
    # Run inference (fire/smoke only)
    result = await inference_engine.process_image(
        img=img,
        run_anonymization=False
    )
    
    # Legacy response format
    detections = []
    if result.fire_confidence >= 0.01:
        detections.append({
            "class": "fire",
            "confidence": result.fire_confidence
        })
    if result.smoke_confidence >= 0.01:
        detections.append({
            "class": "smoke", 
            "confidence": result.smoke_confidence
        })
    
    response_data = {
        "success": len(detections) > 0,
        "detections": detections,
        "analysis_time": result.inference_time_ms / 1000.0,
        "output_image": f"{output}_{timestamp}.jpg"
    }
    
    logger.debug(
        f"Legacy inference: {file.filename}, "
        f"fire={result.fire_confidence:.4f}, smoke={result.smoke_confidence:.4f}"
    )
    
    return JSONResponse(content=response_data)


@app.post("/inference-to-threshold")
async def inference_to_threshold_legacy(
    file: UploadFile = File(...),
    output: str = Form("default"),
    timestamp: str = Form(str(int(time.time()))),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    image_size: int = Form(640)
):
    """
    Legacy threshold inference endpoint
    Maintained for backward compatibility
    """
    # Note: Don't reset file pointer - it causes issues with UploadFile
    # Use the new process endpoint internally
    result = await process_unified(
        background_tasks=BackgroundTasks(),
        file=file,
        camera_uuid="legacy",
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        send_to_cloud=False
    )
    
    result_data = result.body.decode()
    parsed = json.loads(result_data)
    
    # Convert to legacy format
    detections = []
    if parsed["fire_confidence"] > 0.5:
        detections.append({
            "class": "fire",
            "confidence": parsed["fire_confidence"]
        })
    if parsed["smoke_confidence"] > 0.5:
        detections.append({
            "class": "smoke",
            "confidence": parsed["smoke_confidence"]
        })
    
    legacy_response = {
        "success": len(detections) > 0,
        "detections": detections,
        "analysis_time": parsed["timing"]["inference_ms"] / 1000.0,
        "output_image": f"{output}_{timestamp}.jpg",
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold
    }
    
    return JSONResponse(content=legacy_response)



@app.post("/dewarp")
async def dewarp_image(
    file: UploadFile = File(...),
    view_width: int = Form(800),
    view_height: int = Form(600),
    horizontal_fov: float = Form(100),
    vertical_fov: float = Form(80),
    add_labels: bool = Form(False),
    return_format: str = Form("quad")  # "quad" or "all"
):
    """
    Dewarp fisheye image to quad view
    
    Args:
        file: Fisheye image file
        view_width: Width of each view (default: 800)
        view_height: Height of each view (default: 600) 
        horizontal_fov: Horizontal field of view in degrees (default: 100)
        vertical_fov: Vertical field of view in degrees (default: 80)
        add_labels: Add directional labels to quad view (default: False)
        return_format: "quad" for quad view only, "all" for all views (default: "quad")
    
    Returns:
        Image file(s) based on return_format
    """
    from fastapi.responses import StreamingResponse
    import zipfile
    import io as io_module
    
    try:
        # Read and decode image
        image_data = await file.read()
        img = cv2.imdecode(numpy.fromstring(image_data, numpy.uint8), cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Process dewarping
        result = process_image_dewarp(
            image=img,
            view_width=view_width,
            view_height=view_height,
            horizontal_fov=horizontal_fov,
            vertical_fov=vertical_fov,
            add_labels_flag=add_labels
        )
        
        # Create output images
        output_images = create_output_images(result)
        
        if return_format == "quad":
            # Return only quad view as single image
            return StreamingResponse(
                io_module.BytesIO(output_images['quad_view']),
                media_type="image/png",
                headers={
                    "Content-Disposition": f"attachment; filename=quad_view_{file.filename}"
                }
            )
        else:
            # Return all views as zip file
            zip_buffer = io_module.BytesIO()
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                for name, image_bytes in output_images.items():
                    zip_file.writestr(f"{name}.png", image_bytes)
            
            zip_buffer.seek(0)
            return StreamingResponse(
                zip_buffer,
                media_type="application/zip",
                headers={
                    "Content-Disposition": f"attachment; filename=dewarped_{file.filename}.zip"
                }
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dewarping failed: {e}")
        raise HTTPException(status_code=500, detail=f"Dewarping failed: {str(e)}")


@app.post("/split-rotate")
async def split_rotate_image(
    file: UploadFile = File(...),
    output_format: str = Form("png"),
    return_comparison: bool = Form(False)
):
    """
    Split image horizontally and rotate bottom half 180 degrees
    
    Args:
        file: Image file to process
        output_format: Output format - "png" or "jpg" (default: "png")
        return_comparison: Return side-by-side comparison (default: False)
    
    Returns:
        Processed image file
    """
    from fastapi.responses import StreamingResponse
    import io as io_module
    
    try:
        # Read and decode image
        image_data = await file.read()
        img = cv2.imdecode(numpy.fromstring(image_data, numpy.uint8), cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Keep original for comparison if needed
        original_img = img.copy() if return_comparison else None
        
        # Process image
        result = process_split_rotate(
            image=img,
            output_format=output_format
        )
        
        # Create output
        if return_comparison and original_img is not None:
            # Create comparison image
            comparison_img = create_comparison_image(
                original=original_img,
                processed=result['processed_image']
            )
            # Encode comparison image
            if output_format.lower() in ['jpg', 'jpeg']:
                _, buffer = cv2.imencode('.jpg', comparison_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                _, buffer = cv2.imencode('.png', comparison_img)
            output_bytes = buffer.tobytes()
            filename = f"comparison_{file.filename}"
        else:
            # Get processed image only
            output_bytes = create_output_image(result, output_format)
            filename = f"split_rotated_{file.filename}"
        
        # Determine media type
        if output_format.lower() in ['jpg', 'jpeg']:
            media_type = "image/jpeg"
        else:
            media_type = "image/png"
        
        # Return image
        return StreamingResponse(
            io_module.BytesIO(output_bytes),
            media_type=media_type,
            headers={
                "Content-Disposition": f"attachment; filename={filename}",
                "X-Processing-Time-Ms": str(result['timing_ms']),
                "X-Original-Size": f"{result['original_size'][0]}x{result['original_size'][1]}",
                "X-Split-Point": str(result['split_point'])
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Split-rotate failed: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/monitoring")
async def send_monitoring_data(request: dict):
    """
    Send monitoring data to backend server
    
    Collects metrics from metrics_manager and sends to backend along with
    the provided monitoring data.
    
    Args:
        request: Dictionary containing:
            - avg_capture_success_rate: Daily average frame capture success rate (%)
            - avg_processing_time_ms: Daily average capture processing time (ms)
            - disconnected_camera_ids: List of disconnected camera UUIDs
    
    Returns:
        JSON response with send status
    """
    # Log the entire request object
    import json
    logger.info(f"[MONITORING API] Full request received: {json.dumps(request, indent=2)}")
    
    if not metrics_manager:
        raise HTTPException(status_code=503, detail="Metrics manager not initialized")
    
    if not cloud_service:
        raise HTTPException(status_code=503, detail="Cloud service not initialized")
    
    # Validate required fields
    required_fields = ['avg_capture_success_rate', 'avg_processing_time_ms', 'disconnected_camera_ids']
    for field in required_fields:
        if field not in request:
            raise HTTPException(status_code=400, detail=f"Missing required field: {field}")
    
    try:
        # Get aggregated metrics from metrics_manager
        metrics_data = metrics_manager.get_aggregated_metrics()
        # metrics_data = metrics_manager.get_current_metrics()
        
        # Add AI Box version from request if provided
        ai_box_version = request.get('ai_box_version', 'unknown')
        
        # Send monitoring data to backend
        result = await cloud_service.send_monitoring_data(
            avg_capture_success_rate=request['avg_capture_success_rate'],
            avg_processing_time_ms=request['avg_processing_time_ms'],
            disconnected_camera_ids=request['disconnected_camera_ids'],
            metrics_data=metrics_data,
            additional_metrics=request.get('additional_metrics', {}),
            ai_box_version=ai_box_version
        )
        
        if result['success']:
            logger.info(f"Monitoring data sent successfully: {result}")
            return JSONResponse(
                status_code=200,
                content={
                    "status": "success",
                    "message": "Monitoring data sent successfully",
                    "metrics_summary": {
                        "fire_avg_ms": metrics_data.get('averages', {}).get('fire_avg_ms', 0.0),
                        "plate_avg_ms": metrics_data.get('averages', {}).get('plate_avg_ms', 0.0),
                        "human_avg_ms": metrics_data.get('averages', {}).get('human_avg_ms', 0.0),
                        "period": metrics_data.get('period_info', {})
                    }
                }
            )
        else:
            logger.error(f"Failed to send monitoring data: {result}")
            return JSONResponse(
                status_code=500,
                content={
                    "status": "error",
                    "message": "Failed to send monitoring data",
                    "error": result.get('error', 'Unknown error')
                }
            )
    
    except Exception as e:
        logger.error(f"Error in monitoring endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/anonymization")
async def anonymization_legacy(
    file: UploadFile = File(...),
    timestamp: str = Form(str(int(time.time())))
):
    """
    Legacy anonymization endpoint
    Maintained for backward compatibility
    """
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    img = cv2.imdecode(numpy.fromstring(await file.read(), numpy.uint8), cv2.IMREAD_UNCHANGED)
    
    # Run anonymization only
    start_time = time.time()
    person_detections, plate_detections = await inference_engine._detect_credentials(img)
    processing_time = time.time() - start_time
    
    # Legacy response format
    response_data = {
        "plates": [
            {
                "x": d.bbox[0],
                "y": d.bbox[1],
                "w": d.bbox[2],
                "h": d.bbox[3],
                "confidence": d.confidence
            }
            for d in plate_detections
        ],
        "persons": [
            {
                "x": d.bbox[0],
                "y": d.bbox[1],
                "w": d.bbox[2],
                "h": d.bbox[3],
                "confidence": d.confidence
            }
            for d in person_detections
        ],
        "filename": file.filename,
        "anonymization_time": processing_time,
        "timestamp": timestamp
    }
    
    return response_data


def main():
    """Main entry point"""
    # Get server config
    config = get_config_manager().config.server

    # Run server (metrics manager will be initialized per-worker via shared_memory)
    uvicorn.run(
        "main:app",
        host=config.host,
        port=config.port,
        workers=config.workers,
        reload=config.reload,
        log_level=config.log_level,
        access_log=config.access_log
    )


if __name__ == "__main__":
    main()