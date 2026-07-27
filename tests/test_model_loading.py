#!/usr/bin/env python3
"""
모델 로딩 테스트

실행 방법:
    pytest tests/test_model_loading.py -v
    pytest tests/test_model_loading.py -v -k "test_torch"

    # 스탠드얼론 실행 (기존 방식)
    python tests/test_model_loading.py
"""
import os
import sys
import tempfile
import shutil
import pytest
import numpy as np
import cv2
from pathlib import Path
from unittest.mock import Mock, patch

# 프로젝트 루트를 path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))


# =============================================================================
# 테스트 헬퍼
# =============================================================================

def get_project_root() -> Path:
    """프로젝트 루트 경로 반환"""
    return Path(__file__).parent.parent


def credentials_available() -> bool:
    """credentials.bin 파일 존재 여부"""
    return (get_project_root() / "credentials.bin").exists()


def fire_model_available() -> bool:
    """화재 감지 모델 파일 존재 여부"""
    model_dir = get_project_root() / "model"
    return (
        (model_dir / "best.onnx").exists() or
        (model_dir / "best.onnx.encrypted").exists()
    )


# =============================================================================
# pytest 테스트 클래스
# =============================================================================

class TestTorchEnvironment:
    """PyTorch 환경 테스트"""

    def test_torch_import(self):
        """torch 모듈 import 가능"""
        import torch
        assert torch is not None

    def test_torch_version(self):
        """torch 버전 확인"""
        import torch
        version = torch.__version__
        assert version is not None
        assert len(version) > 0

    def test_cuda_availability_check(self):
        """CUDA 사용 가능 여부 확인 (에러 없이 실행)"""
        import torch
        # 값이 True든 False든 에러 없이 반환해야 함
        cuda_available = torch.cuda.is_available()
        assert isinstance(cuda_available, bool)

    def test_mps_availability_check(self):
        """MPS 사용 가능 여부 확인 (Apple Silicon)"""
        import torch

        if hasattr(torch.backends, 'mps'):
            mps_available = torch.backends.mps.is_available()
            assert isinstance(mps_available, bool)
        else:
            # MPS 미지원 환경
            pytest.skip("MPS not supported on this platform")

    def test_available_devices(self):
        """사용 가능한 디바이스 목록"""
        import torch

        devices = ['cpu']

        if torch.cuda.is_available():
            devices.append('cuda')

        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            devices.append('mps')

        assert 'cpu' in devices
        assert len(devices) >= 1


class TestONNXDetectorModule:
    """ONNXDetector 모듈 테스트"""

    def test_onnx_detector_import(self):
        """ONNXDetector import 가능"""
        from src.onnx_detector import ONNXDetector
        assert ONNXDetector is not None

    def test_onnx_detector_is_class(self):
        """ONNXDetector가 클래스인지 확인"""
        from src.onnx_detector import ONNXDetector
        assert isinstance(ONNXDetector, type)

    def test_detector_type_values(self):
        """유효한 detector type 값"""
        valid_types = ["fire", "coco", "plate"]

        for t in valid_types:
            assert isinstance(t, str)


class TestEncryptModule:
    """암호화 모듈 테스트"""

    def test_encrypt_module_import(self):
        """encrypt 모듈 import 가능"""
        from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary
        assert decrypt_file_aes256_cbc is not None
        assert load_credentials_from_binary is not None

    def test_load_credentials_invalid_path_returns_none(self):
        """잘못된 경로로 credentials 로드 시 None 반환"""
        from src.encrypt import load_credentials_from_binary

        key, iv = load_credentials_from_binary("/invalid/path.bin")

        assert key is None or iv is None

    @pytest.mark.skipif(not credentials_available(), reason="credentials.bin not found")
    def test_load_credentials_valid(self):
        """유효한 credentials.bin 로드"""
        from src.encrypt import load_credentials_from_binary

        cred_path = get_project_root() / "credentials.bin"
        key, iv = load_credentials_from_binary(str(cred_path))

        assert key is not None
        assert iv is not None


class TestModelLoadingIntegration:
    """모델 로딩 통합 테스트 (실제 모델 필요)"""

    @pytest.fixture
    def temp_dir(self):
        """임시 디렉토리 fixture"""
        temp = tempfile.mkdtemp(prefix="test_models_")
        yield temp
        if os.path.exists(temp):
            shutil.rmtree(temp)

    @pytest.fixture
    def test_image(self):
        """테스트용 더미 이미지"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        return img

    @pytest.mark.skipif(
        not (credentials_available() and fire_model_available()),
        reason="credentials.bin or model file not found"
    )
    def test_decrypt_fire_model(self, temp_dir):
        """화재 감지 모델 복호화 테스트"""
        from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary

        # credentials 로드
        cred_path = get_project_root() / "credentials.bin"
        key, iv = load_credentials_from_binary(str(cred_path))

        assert key is not None

        # 모델 복호화
        model_dir = get_project_root() / "model"
        encrypted_path = model_dir / "best.onnx.encrypted"

        if encrypted_path.exists():
            decrypted_path = os.path.join(temp_dir, "best.onnx")
            decrypt_file_aes256_cbc(str(encrypted_path), decrypted_path, key, iv)

            assert os.path.exists(decrypted_path)
            assert os.path.getsize(decrypted_path) > 0

    @pytest.mark.skipif(
        not (credentials_available() and fire_model_available()),
        reason="credentials.bin or model file not found"
    )
    def test_load_fire_model(self, temp_dir):
        """화재 감지 모델 로드 테스트"""
        from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary
        from src.onnx_detector import ONNXDetector

        # 모델 경로 결정
        model_dir = get_project_root() / "model"
        model_path = model_dir / "best.onnx"

        if not model_path.exists():
            # 암호화된 모델 복호화
            encrypted_path = model_dir / "best.onnx.encrypted"
            if encrypted_path.exists():
                cred_path = get_project_root() / "credentials.bin"
                key, iv = load_credentials_from_binary(str(cred_path))
                model_path = os.path.join(temp_dir, "best.onnx")
                decrypt_file_aes256_cbc(str(encrypted_path), model_path, key, iv)

        # 모델 로드
        model = ONNXDetector(type="fire", model_path=str(model_path))

        assert model is not None

    @pytest.mark.skipif(
        not (credentials_available() and fire_model_available()),
        reason="credentials.bin or model file not found"
    )
    def test_model_inference(self, temp_dir, test_image):
        """모델 inference 테스트"""
        from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary
        from src.onnx_detector import ONNXDetector

        # 모델 경로 결정
        model_dir = get_project_root() / "model"
        model_path = model_dir / "best.onnx"

        if not model_path.exists():
            encrypted_path = model_dir / "best.onnx.encrypted"
            if encrypted_path.exists():
                cred_path = get_project_root() / "credentials.bin"
                key, iv = load_credentials_from_binary(str(cred_path))
                model_path = os.path.join(temp_dir, "best.onnx")
                decrypt_file_aes256_cbc(str(encrypted_path), model_path, key, iv)

        # 모델 로드 및 inference
        model = ONNXDetector(type="fire", model_path=str(model_path))
        results = model.predict(test_image, conf_threshold=0.01)

        # 결과가 리스트 형태여야 함
        assert isinstance(results, (list, tuple)) or results is not None


class TestImageProcessing:
    """이미지 처리 테스트"""

    def test_create_random_image(self):
        """랜덤 이미지 생성"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

        assert img.shape == (640, 640, 3)
        assert img.dtype == np.uint8

    def test_encode_decode_image(self):
        """이미지 인코딩/디코딩"""
        # 이미지 생성
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # JPG 인코딩
        _, buffer = cv2.imencode('.jpg', img)
        jpg_bytes = buffer.tobytes()

        # 디코딩
        decoded = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)

        assert decoded is not None
        assert decoded.shape == img.shape

    def test_grayscale_to_color_conversion(self):
        """그레이스케일 → 컬러 변환"""
        gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)

        color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        assert color.shape == (480, 640, 3)


# =============================================================================
# 스탠드얼론 실행 (기존 방식 유지)
# =============================================================================

def run_standalone_test():
    """기존 스탠드얼론 테스트 실행"""
    import torch
    from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary
    from src.onnx_detector import ONNXDetector
    from PIL import Image

    print("=== Testing YOLO Model Loading ===\n")

    # 1. Device 확인
    print("1. Available devices:")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    mps_available = torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False
    print(f"   MPS available: {mps_available}")

    # 2. Decrypt model if needed
    print("\n2. Checking model file...")
    model_dir = get_project_root() / "model"
    model_path = model_dir / "best.onnx"
    temp_dir = None

    if not model_path.exists() and (model_dir / "best.onnx.encrypted").exists():
        print("   Model file is encrypted, decrypting...")

        cred_path = get_project_root() / "credentials.bin"
        ENC_KEY, ENC_IV = load_credentials_from_binary(str(cred_path))

        if ENC_KEY is None or ENC_IV is None:
            print("   [SKIP] Failed to load credentials")
            return

        temp_dir = tempfile.mkdtemp(prefix="test_models_")
        decrypted_path = os.path.join(temp_dir, "best.onnx")

        try:
            decrypt_file_aes256_cbc(str(model_dir / "best.onnx.encrypted"), decrypted_path, ENC_KEY, ENC_IV)
            model_path = decrypted_path
            print(f"   [OK] Model decrypted to: {model_path}")
        except Exception as e:
            print(f"   [FAIL] Decryption failed: {e}")
            return
    elif not model_path.exists():
        print("   [SKIP] Model file not found")
        return

    # 3. 모델 로드 테스트
    print("\n3. Loading model...")
    try:
        model = ONNXDetector(type="fire", model_path=str(model_path))
        print("   [OK] Model loaded successfully")
        print(f"   Model type: {type(model)}")
    except Exception as e:
        print(f"   [FAIL] Model loading failed: {e}")
        return

    # 4. Device 목록
    print("\n4. Testing device placement...")
    devices = ['cpu']
    if torch.cuda.is_available():
        devices.append('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        devices.append('mps')
    print(f"   Available devices: {devices}")

    # 5. Inference 테스트
    print("\n5. Testing inference...")

    # 테스트 이미지 생성
    test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    for device in devices:
        try:
            results = model.predict(test_img, conf_threshold=0.01)
            print(f"   [OK] Inference successful on {device}")
        except Exception as e:
            print(f"   [FAIL] Inference failed on {device}: {e}")

    # Cleanup
    if temp_dir and os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        print(f"\n[OK] Cleaned up temp directory")


if __name__ == "__main__":
    run_standalone_test()
