"""
Configuration Management System
Handles platform-specific configurations and runtime settings
"""
import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field, asdict
from src.logger import logger
from src.platform_detector import get_platform_detector, PlatformType, GPUType


@dataclass
class InferenceConfig:
    """Inference-specific configuration"""
    fire_model_path: str = "best.onnx"
    device: str = "auto"  # auto, cuda, mps, cpu
    batch_size: int = 1
    conf_threshold: float = 0.01
    iou_threshold: float = 0.45
    image_size: Union[int, tuple] = (640, 640)
    half_precision: bool = True
    max_det: int = 300
    augment: bool = False
    agnostic_nms: bool = False
    retina_masks: bool = False
    enable: bool = True
    

@dataclass
class CloudConfig:
    """Cloud service configuration"""
    enabled: bool = True
    url: str = ""
    token: str = ""
    fire_threshold: float = 0.1
    smoke_threshold: float = 0.1
    person_threshold: float = 0.1
    plate_threshold: float = 0.1
    bypass_inference: bool = False
    max_image_size_mb: int = 5
    timeout_seconds: int = 30
    image_capture_interval: int = 10
    retry_count: int = 1
    retry_delay: float = 1.0
    connection_pool_size: int = 100
    upload_camera_image: bool = False
    cameras: list = field(default_factory=list)  # 기존 cameras (나중에 제거 예정)
    sync_cameras: dict = field(default_factory=dict)  # Map<uuid, {updatedAt: str, rtspUrl: str}>
    processed_cameras: dict = field(default_factory=dict)  # Map<uuid, processed_at: str>
    

@dataclass
class AnonymizationConfig:
    """Anonymization configuration"""
    enabled: bool = True
    coco_path: str = "coco.onnx"
    plate_path: str = "plate.onnx"
    conf_threshold: float = 0.01
    nms_threshold: float = 0.01
    input_size: tuple = (640, 640)
    blur_strength: int = 21
    blur_method: str = "gaussian"  # gaussian, mosaic, blackout
    detect_persons: bool = True
    detect_plates: bool = True
    

@dataclass
class PerformanceConfig:
    """Performance and optimization settings"""
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    cudnn_benchmark: bool = True
    amp_enabled: bool = True  # Automatic Mixed Precision
    compile_model: bool = False  # PyTorch 2.0 compile
    optimization_level: str = "O1"  # O0, O1, O2, O3
    

@dataclass
class ServerConfig:
    """API server configuration"""
    version: str = "v1.9.0"
    host: str = "0.0.0.0"
    port: int = 9999
    workers: int = 1
    reload: bool = False
    log_level: str = "info"
    access_log: bool = True
    cors_origins: list = field(default_factory=lambda: ["*"])
    max_request_size: int = 100 * 1024 * 1024  # 100MB
    

@dataclass
class AppConfig:
    """Main application configuration"""
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    cloud: CloudConfig = field(default_factory=CloudConfig)
    anonymization: AnonymizationConfig = field(default_factory=AnonymizationConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    platform_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    gpu_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    


class ConfigManager:
    """Manages application configuration with platform-specific overrides"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or self._get_default_config_path()
        self.platform_detector = get_platform_detector()
        self.config = self._load_config()
        self._apply_platform_optimizations()
        self._apply_environment_overrides()
        
    def _get_default_config_path(self) -> str:
        """Get default configuration file path"""
        # Check multiple locations
        config_locations = [
            "configs/config.yaml",
            "configs/config.json",
            "config.yaml",
            "config.json",
            "config/config.yaml",
            "config/config.json",
            ".env.yaml",
            ".env.json"
        ]
        
        for location in config_locations:
            if Path(location).exists():
                return location
        
        # Default to config.yaml
        return "config.yaml"
    
    def _load_config(self) -> AppConfig:
        """Load configuration from file"""
        config_data = {}
        
        if Path(self.config_path).exists():
            with open(self.config_path, 'r') as f:
                if self.config_path.endswith('.yaml') or self.config_path.endswith('.yml'):
                    config_data = yaml.safe_load(f) or {}
                else:
                    config_data = json.load(f)
            logger.info(f"Loaded configuration from {self.config_path}")
        else:
            logger.info(f"Configuration file not found: {self.config_path}, using defaults")
        
        # Create config objects from data
        config = AppConfig()
        
        if 'inference' in config_data:
            config.inference = InferenceConfig(**config_data['inference'])
        if 'cloud' in config_data:
            config.cloud = CloudConfig(**config_data['cloud'])
        if 'anonymization' in config_data:
            config.anonymization = AnonymizationConfig(**config_data['anonymization'])
        if 'performance' in config_data:
            config.performance = PerformanceConfig(**config_data['performance'])
        if 'server' in config_data:
            config.server = ServerConfig(**config_data['server'])
        if 'platform_overrides' in config_data:
            config.platform_overrides = config_data['platform_overrides']
        if 'gpu_overrides' in config_data:
            config.gpu_overrides = config_data['gpu_overrides']
        if 'upload_camera_image' in config_data.get('cloud', {}):
            config.cloud.upload_camera_image = config_data['cloud']['upload_camera_image']
        
        return config
    
    def _apply_platform_optimizations(self):
        """Apply platform-specific optimizations"""
        hw_info = self.platform_detector.hardware_info
        optimization_settings = self.platform_detector.get_optimization_settings()
        
        # Auto-detect device if set to "auto"
        if self.config.inference.device == "auto":
            self.config.inference.device = optimization_settings['device']
            logger.info(f"Auto-detected device: {self.config.inference.device}")
        
        # Apply platform-specific overrides
        platform_key = hw_info.platform.value
        if platform_key in self.config.platform_overrides:
            self._apply_overrides(self.config.platform_overrides[platform_key])
            logger.info(f"Applied platform overrides for {platform_key}")
        
        # Apply GPU-specific overrides
        gpu_key = hw_info.gpu_type.value
        if gpu_key in self.config.gpu_overrides:
            self._apply_overrides(self.config.gpu_overrides[gpu_key])
            logger.info(f"Applied GPU overrides for {gpu_key}")
        
        # Platform-specific optimizations
        if hw_info.platform == PlatformType.MACOS:
            # macOS specific
            if hw_info.gpu_type == GPUType.APPLE_METAL:
                self.config.performance.num_workers = min(8, hw_info.cpu_cores)
                self.config.performance.pin_memory = False  # Not needed for unified memory
                if self.config.inference.device == "mps":
                    self.config.performance.amp_enabled = True
                    logger.info("Enabled Apple Metal optimizations")
            
        elif hw_info.platform == PlatformType.WINDOWS:
            # Windows specific
            self.config.performance.num_workers = 0  # Multiprocessing issues
            if hw_info.gpu_type == GPUType.NVIDIA_CUDA:
                self.config.performance.cudnn_benchmark = True
                
        elif hw_info.platform == PlatformType.LINUX:
            # Linux specific
            if hw_info.gpu_type == GPUType.NVIDIA_CUDA:
                self.config.performance.cudnn_benchmark = True
                self.config.performance.pin_memory = True
                # Check for tensor cores
                if self.platform_detector._supports_tensor_cores():
                    self.config.inference.half_precision = True
                    self.config.performance.optimization_level = "O2"
        
        # Adjust batch size based on hardware
        if self.config.inference.batch_size == 1:  # Only adjust if using default
            model_size = self._estimate_model_size()
            optimal_batch_size = self.platform_detector.get_optimal_batch_size(model_size)
            self.config.inference.batch_size = optimal_batch_size
            logger.info(f"Set batch size to {optimal_batch_size} based on hardware")
    
    def _apply_environment_overrides(self):
        """Apply environment variable overrides"""
        # Inference settings
        if env_device := os.getenv('INFERENCE_DEVICE'):
            self.config.inference.device = env_device
        if env_batch := os.getenv('INFERENCE_BATCH_SIZE'):
            self.config.inference.batch_size = int(env_batch)
        if env_inference_enable := os.getenv('INFERENCE_ENABLE'):
            self.config.inference.enable = env_inference_enable.lower() in ('true', '1', 'yes')
        
        # Cloud settings
        if env_token := os.getenv('CLOUD_API_TOKEN'):
            self.config.cloud.token = env_token
        if env_url := os.getenv('CLOUD_API_URL'):
            self.config.cloud.url = env_url
        if env_enabled := os.getenv('CLOUD_ENABLED'):
            self.config.cloud.enabled = env_enabled.lower() in ('true', '1', 'yes')
        if env_fire_threshold := os.getenv('CLOUD_FIRE_THRESHOLD'):
            self.config.cloud.fire_threshold = float(env_fire_threshold)
        if env_smoke_threshold := os.getenv('CLOUD_SMOKE_THRESHOLD'):
            self.config.cloud.smoke_threshold = float(env_smoke_threshold)
        
        # Server settings
        if env_port := os.getenv('SERVER_PORT'):
            self.config.server.port = int(env_port)
        if env_workers := os.getenv('SERVER_WORKERS'):
            self.config.server.workers = int(env_workers)
        if version := os.getenv('IMAGE_TAG'):
            self.config.server.version = version
        elif version := os.getenv('SERVER_VERSION'):  # Fallback for backward compatibility
            self.config.server.version = version
        
        # Model paths from .env file (compatibility)
        if env_fire_model_path := os.getenv('FIRE_PATH'):
            self.config.inference.fire_model_path = env_fire_model_path
        if env_coco_path := os.getenv('COCO_PATH'):
            self.config.anonymization.coco_path = env_coco_path
        if env_plate_path := os.getenv('PLATE_PATH'):
            self.config.anonymization.model_weights = env_plate_path
        if env_anonymization_enable := os.getenv('ANONYMIZATION_ENABLE'):
            self.config.anonymization.enabled = env_anonymization_enable.lower() in ('true', '1', 'yes')
    
    def _apply_overrides(self, overrides: Dict[str, Any]):
        """Apply configuration overrides"""
        for key, value in overrides.items():
            if '.' in key:
                # Nested key like "inference.batch_size"
                parts = key.split('.')
                obj = self.config
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                setattr(obj, parts[-1], value)
            else:
                # Top-level key
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
    
    def _estimate_model_size(self) -> str:
        """Estimate model size category"""
        fire_model_path = Path(self.config.inference.fire_model_path)
        if fire_model_path.exists():
            size_mb = fire_model_path.stat().st_size / 1024 / 1024
            if size_mb < 50:
                return "small"
            elif size_mb < 200:
                return "medium"
            elif size_mb < 500:
                return "large"
            else:
                return "xlarge"
        return "medium"
    
    def get_inference_config(self) -> Dict[str, Any]:
        """Get inference configuration as dictionary"""
        config_dict = asdict(self.config.inference)
        # Add computed values
        config_dict['actual_device'] = self._get_actual_device()
        return config_dict
    
    def _get_actual_device(self) -> str:
        """Get actual PyTorch device string"""
        device = self.config.inference.device
        if device == "auto":
            device = self.platform_detector.get_optimal_device()
        
        # Validate device availability
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            logger.info("CUDA requested but not available, falling back to CPU")
            return "cpu"
        elif device == "mps" and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
            logger.info("MPS requested but not available, falling back to CPU")
            return "cpu"
        
        return device
    
    def save_config(self, path: Optional[str] = None):
        """Save current configuration to file"""
        save_path = path or self.config_path
        config_dict = asdict(self.config)
        
        with open(save_path, 'w') as f:
            if save_path.endswith('.yaml') or save_path.endswith('.yml'):
                yaml.dump(config_dict, f, default_flow_style=False)
            else:
                json.dump(config_dict, f, indent=2)
        
        logger.info(f"Saved configuration to {save_path}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return asdict(self.config)
    
    def log_config(self):
        """Log current configuration"""
        logger.info("=" * 60)
        logger.info("CONFIGURATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Device: {self.config.inference.device}")
        logger.info(f"Batch Size: {self.config.inference.batch_size}")
        logger.info(f"Image Size: {self.config.inference.image_size}")
        logger.info(f"Half Precision: {self.config.inference.half_precision}")
        logger.info(f"Inference Enable: {self.config.inference.enable}")
        logger.info(f"Cloud Enabled: {self.config.cloud.enabled}")
        logger.info(f"Anonymization Enabled: {self.config.anonymization.enabled}")
        logger.info(f"Server Port: {self.config.server.port}")
        logger.info(f"Workers: {self.config.server.workers}")
        logger.info("=" * 60)


# Singleton instance
_config_instance: Optional[ConfigManager] = None


def get_config_manager(config_path: Optional[str] = None) -> ConfigManager:
    """Get singleton instance of config manager"""
    global _config_instance
    if _config_instance is None:
        _config_instance = ConfigManager(config_path)
    return _config_instance


if __name__ == "__main__":
    # Test configuration
    config = get_config_manager()
    config.log_config()
    
    # Save example configuration
    example_config = {
        "inference": {
            "fire_model_path": "best.onnx",
            "device": "auto",
            "batch_size": 1,
            "image_size": [640, 640]
        },
        "cloud": {
            "enabled": True,
            "url": "https://api.firescout.example.com",
            "fire_threshold": 0.01,
            "smoke_threshold": 0.01
        },
        "platform_overrides": {
            "macos": {
                "performance.num_workers": 8,
                "inference.half_precision": True
            },
            "windows": {
                "performance.num_workers": 0
            }
        },
        "gpu_overrides": {
            "apple_metal": {
                "inference.batch_size": 4,
                "performance.amp_enabled": True
            },
            "nvidia_cuda": {
                "inference.batch_size": 8,
                "performance.cudnn_benchmark": True
            }
        }
    }
    
    with open("config.example.yaml", "w") as f:
        yaml.dump(example_config, f, default_flow_style=False)
    print("Created example configuration file: config.example.yaml")
    