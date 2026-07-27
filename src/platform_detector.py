"""
Platform and Hardware Detection Utility
Detects OS, CPU architecture, and GPU capabilities for optimal configuration
"""
import platform
import subprocess
import os
import json
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum
import torch
from src.logger import logger


class PlatformType(Enum):
    """Supported platform types"""
    WINDOWS = "windows"
    MACOS = "macos"
    LINUX = "linux"
    UNKNOWN = "unknown"


class CPUArchitecture(Enum):
    """CPU architecture types"""
    X86_64 = "x86_64"
    ARM64 = "arm64"
    APPLE_SILICON = "apple_silicon"
    UNKNOWN = "unknown"


class GPUType(Enum):
    """GPU types"""
    NVIDIA_CUDA = "nvidia_cuda"
    APPLE_METAL = "apple_metal"
    AMD_ROCM = "amd_rocm"
    INTEL_IRIS = "intel_iris"
    CPU_ONLY = "cpu_only"


@dataclass
class HardwareInfo:
    """Hardware information container"""
    platform: PlatformType
    cpu_arch: CPUArchitecture
    cpu_model: str
    cpu_cores: int
    gpu_type: GPUType
    gpu_devices: List[Dict[str, Any]]
    cuda_available: bool
    cuda_version: Optional[str]
    mps_available: bool  # Apple Metal Performance Shaders
    memory_gb: float
    

class PlatformDetector:
    """Detects platform and hardware capabilities"""
    
    def __init__(self):
        self.hardware_info = self._detect_hardware()
        
    def _detect_hardware(self) -> HardwareInfo:
        """Detect all hardware information"""
        platform_type = self._detect_platform()
        cpu_arch = self._detect_cpu_architecture()
        cpu_model = self._detect_cpu_model()
        cpu_cores = os.cpu_count() or 1
        gpu_info = self._detect_gpu()
        memory_gb = self._detect_memory()
        
        return HardwareInfo(
            platform=platform_type,
            cpu_arch=cpu_arch,
            cpu_model=cpu_model,
            cpu_cores=cpu_cores,
            gpu_type=gpu_info['type'],
            gpu_devices=gpu_info['devices'],
            cuda_available=gpu_info['cuda_available'],
            cuda_version=gpu_info['cuda_version'],
            mps_available=gpu_info['mps_available'],
            memory_gb=memory_gb
        )
    
    def _detect_platform(self) -> PlatformType:
        """Detect operating system platform"""
        system = platform.system().lower()
        if system == "windows":
            return PlatformType.WINDOWS
        elif system == "darwin":
            return PlatformType.MACOS
        elif system == "linux":
            return PlatformType.LINUX
        else:
            return PlatformType.UNKNOWN
    
    def _detect_cpu_architecture(self) -> CPUArchitecture:
        """Detect CPU architecture"""
        machine = platform.machine().lower()
        
        # Check for Apple Silicon
        if platform.system() == "Darwin":
            try:
                # Check if running on Apple Silicon
                result = subprocess.run(
                    ['sysctl', '-n', 'hw.optional.arm64'],
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0 and result.stdout.strip() == '1':
                    return CPUArchitecture.APPLE_SILICON
            except:
                pass
        
        # Standard architectures
        if machine in ['x86_64', 'amd64']:
            return CPUArchitecture.X86_64
        elif machine in ['arm64', 'aarch64']:
            return CPUArchitecture.ARM64
        else:
            return CPUArchitecture.UNKNOWN
    
    def _detect_cpu_model(self) -> str:
        """Detect CPU model name"""
        if platform.system() == "Darwin":
            try:
                result = subprocess.run(
                    ['sysctl', '-n', 'machdep.cpu.brand_string'],
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    return result.stdout.strip()
            except:
                pass
        elif platform.system() == "Linux":
            try:
                with open('/proc/cpuinfo', 'r') as f:
                    for line in f:
                        if line.startswith('model name'):
                            return line.split(':')[1].strip()
            except:
                pass
        elif platform.system() == "Windows":
            try:
                result = subprocess.run(
                    ['wmic', 'cpu', 'get', 'name'],
                    capture_output=True,
                    text=True,
                    shell=True
                )
                if result.returncode == 0:
                    lines = result.stdout.strip().split('\n')
                    if len(lines) > 1:
                        return lines[1].strip()
            except:
                pass
        
        return platform.processor() or "Unknown"
    
    def _detect_gpu(self) -> Dict[str, Any]:
        """Detect GPU capabilities"""
        gpu_info = {
            'type': GPUType.CPU_ONLY,
            'devices': [],
            'cuda_available': False,
            'cuda_version': None,
            'mps_available': False
        }
        
        # Check for CUDA (NVIDIA)
        if torch.cuda.is_available():
            gpu_info['cuda_available'] = True
            gpu_info['type'] = GPUType.NVIDIA_CUDA
            gpu_info['cuda_version'] = torch.version.cuda
            
            # Get CUDA device information
            for i in range(torch.cuda.device_count()):
                device_props = torch.cuda.get_device_properties(i)
                gpu_info['devices'].append({
                    'index': i,
                    'name': device_props.name,
                    'compute_capability': f"{device_props.major}.{device_props.minor}",
                    'memory_mb': device_props.total_memory / 1024 / 1024,
                    'multi_processor_count': device_props.multi_processor_count
                })
        
        # Check for Apple Metal (MPS)
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            gpu_info['mps_available'] = True
            gpu_info['type'] = GPUType.APPLE_METAL
            gpu_info['devices'].append({
                'index': 0,
                'name': 'Apple Metal Performance Shaders',
                'type': 'MPS'
            })
        
        # Additional GPU detection for non-CUDA devices
        if gpu_info['type'] == GPUType.CPU_ONLY:
            # Try to detect other GPU types
            if platform.system() == "Darwin":
                # Check for Intel Iris on Mac
                try:
                    result = subprocess.run(
                        ['system_profiler', 'SPDisplaysDataType'],
                        capture_output=True,
                        text=True
                    )
                    if result.returncode == 0:
                        output = result.stdout.lower()
                        if 'intel iris' in output or 'intel uhd' in output:
                            gpu_info['type'] = GPUType.INTEL_IRIS
                            gpu_info['devices'].append({
                                'index': 0,
                                'name': 'Intel Integrated Graphics',
                                'type': 'Intel'
                            })
                except:
                    pass
            elif platform.system() == "Linux":
                # Check for AMD ROCm
                try:
                    result = subprocess.run(
                        ['rocm-smi', '--showid'],
                        capture_output=True,
                        text=True
                    )
                    if result.returncode == 0:
                        gpu_info['type'] = GPUType.AMD_ROCM
                        # Parse AMD GPU info
                except:
                    pass
        
        return gpu_info
    
    def _detect_memory(self) -> float:
        """Detect system memory in GB"""
        try:
            if platform.system() == "Darwin":
                result = subprocess.run(
                    ['sysctl', '-n', 'hw.memsize'],
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    return int(result.stdout.strip()) / 1024 / 1024 / 1024
            elif platform.system() == "Linux":
                with open('/proc/meminfo', 'r') as f:
                    for line in f:
                        if line.startswith('MemTotal:'):
                            kb = int(line.split()[1])
                            return kb / 1024 / 1024
            elif platform.system() == "Windows":
                result = subprocess.run(
                    ['wmic', 'computersystem', 'get', 'TotalPhysicalMemory'],
                    capture_output=True,
                    text=True,
                    shell=True
                )
                if result.returncode == 0:
                    lines = result.stdout.strip().split('\n')
                    if len(lines) > 1:
                        bytes_mem = int(lines[1].strip())
                        return bytes_mem / 1024 / 1024 / 1024
        except:
            pass
        
        # Fallback
        import psutil
        return psutil.virtual_memory().total / 1024 / 1024 / 1024
    
    def get_optimal_device(self) -> str:
        """Get optimal PyTorch device string based on hardware"""
        if self.hardware_info.cuda_available:
            return "cuda"
        elif self.hardware_info.mps_available:
            return "mps"
        else:
            return "cpu"
    
    def get_optimal_batch_size(self, model_size: str = "medium") -> int:
        """Get optimal batch size based on hardware and model size"""
        base_batch_size = {
            "small": 32,
            "medium": 16,
            "large": 8,
            "xlarge": 4
        }.get(model_size, 16)
        
        # Adjust based on GPU memory
        if self.hardware_info.gpu_devices:
            if self.hardware_info.gpu_type == GPUType.NVIDIA_CUDA:
                gpu_memory_mb = self.hardware_info.gpu_devices[0].get('memory_mb', 4096)
                if gpu_memory_mb >= 16384:  # 16GB+
                    return base_batch_size * 2
                elif gpu_memory_mb >= 8192:  # 8GB+
                    return base_batch_size
                else:
                    return max(1, base_batch_size // 2)
            elif self.hardware_info.gpu_type == GPUType.APPLE_METAL:
                # Apple Silicon unified memory
                if self.hardware_info.memory_gb >= 32:
                    return base_batch_size * 2
                elif self.hardware_info.memory_gb >= 16:
                    return base_batch_size
                else:
                    return max(1, base_batch_size // 2)
        
        # CPU only - conservative batch size
        return max(1, base_batch_size // 4)
    
    def get_optimization_settings(self) -> Dict[str, Any]:
        """Get platform-specific optimization settings"""
        settings = {
            'device': self.get_optimal_device(),
            'precision': 'fp16',  # Default to half precision
            'num_workers': min(4, self.hardware_info.cpu_cores),
            'pin_memory': False,
            'persistent_workers': True,
            'prefetch_factor': 2
        }
        
        # Platform-specific optimizations
        if self.hardware_info.platform == PlatformType.MACOS:
            if self.hardware_info.cpu_arch == CPUArchitecture.APPLE_SILICON:
                settings.update({
                    'use_metal': True,
                    'metal_device': 0,
                    'precision': 'fp16',  # M1/M2 efficient with fp16
                    'num_workers': min(8, self.hardware_info.cpu_cores),  # Efficient cores
                })
        
        elif self.hardware_info.platform == PlatformType.LINUX:
            if self.hardware_info.cuda_available:
                settings.update({
                    'pin_memory': True,
                    'cudnn_benchmark': True,
                    'precision': 'fp16' if self._supports_tensor_cores() else 'fp32'
                })
        
        elif self.hardware_info.platform == PlatformType.WINDOWS:
            if self.hardware_info.cuda_available:
                settings.update({
                    'pin_memory': True,
                    'num_workers': 0,  # Windows multiprocessing issues
                })
        
        return settings
    
    def _supports_tensor_cores(self) -> bool:
        """Check if GPU supports Tensor Cores (compute capability >= 7.0)"""
        if self.hardware_info.gpu_devices:
            for device in self.hardware_info.gpu_devices:
                cc = device.get('compute_capability', '0.0')
                major, minor = map(int, cc.split('.'))
                if major >= 7:
                    return True
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert hardware info to dictionary"""
        return {
            'platform': self.hardware_info.platform.value,
            'cpu_architecture': self.hardware_info.cpu_arch.value,
            'cpu_model': self.hardware_info.cpu_model,
            'cpu_cores': self.hardware_info.cpu_cores,
            'gpu_type': self.hardware_info.gpu_type.value,
            'gpu_devices': self.hardware_info.gpu_devices,
            'cuda_available': self.hardware_info.cuda_available,
            'cuda_version': self.hardware_info.cuda_version,
            'mps_available': self.hardware_info.mps_available,
            'memory_gb': round(self.hardware_info.memory_gb, 2),
            'optimal_device': self.get_optimal_device(),
            'optimization_settings': self.get_optimization_settings()
        }
    
    def log_info(self):
        """Log detected hardware information"""
        logger.info("=" * 60)
        logger.info("HARDWARE DETECTION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Platform: {self.hardware_info.platform.value}")
        logger.info(f"CPU: {self.hardware_info.cpu_model} ({self.hardware_info.cpu_arch.value})")
        logger.info(f"CPU Cores: {self.hardware_info.cpu_cores}")
        logger.info(f"Memory: {self.hardware_info.memory_gb:.1f} GB")
        logger.info(f"GPU Type: {self.hardware_info.gpu_type.value}")
        
        if self.hardware_info.gpu_devices:
            for i, device in enumerate(self.hardware_info.gpu_devices):
                logger.info(f"GPU {i}: {device.get('name', 'Unknown')}")
                if 'memory_mb' in device:
                    logger.info(f"  - Memory: {device['memory_mb']:.0f} MB")
                if 'compute_capability' in device:
                    logger.info(f"  - Compute Capability: {device['compute_capability']}")
        
        logger.info(f"Optimal Device: {self.get_optimal_device()}")
        logger.info("=" * 60)


# Singleton instance
_detector_instance: Optional[PlatformDetector] = None


def get_platform_detector() -> PlatformDetector:
    """Get singleton instance of platform detector"""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = PlatformDetector()
    return _detector_instance


if __name__ == "__main__":
    # Test the detector
    detector = get_platform_detector()
    detector.log_info()
    print("\nFull info as JSON:")
    print(json.dumps(detector.to_dict(), indent=2))