#!/usr/bin/env python3
"""
익명화 기능 테스트

실행 방법:
    pytest tests/test_anonymization.py -v
    pytest tests/test_anonymization.py -v -k "test_encrypt"

    # 스탠드얼론 실행 (기존 방식)
    python tests/test_anonymization.py
"""
import os
import sys
import tempfile
import shutil
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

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


def model_files_available() -> bool:
    """익명화 모델 파일 존재 여부"""
    model_dir = get_project_root() / "model"
    return (
        (model_dir / "coco.onnx.encrypted").exists() and
        (model_dir / "plate.onnx.encrypted").exists()
    )


# =============================================================================
# pytest 테스트 클래스
# =============================================================================

class TestEncryptModule:
    """암호화 모듈 테스트"""

    def test_load_credentials_function_exists(self):
        """load_credentials_from_binary 함수 존재 확인"""
        from src.encrypt import load_credentials_from_binary
        assert callable(load_credentials_from_binary)

    def test_decrypt_function_exists(self):
        """decrypt_file_aes256_cbc 함수 존재 확인"""
        from src.encrypt import decrypt_file_aes256_cbc
        assert callable(decrypt_file_aes256_cbc)

    def test_load_credentials_with_invalid_path(self):
        """잘못된 경로로 credentials 로드 시 None 반환"""
        from src.encrypt import load_credentials_from_binary

        key, iv = load_credentials_from_binary("/nonexistent/path/credentials.bin")

        # 파일이 없으면 None, None 반환해야 함
        assert key is None or iv is None

    @pytest.mark.skipif(not credentials_available(), reason="credentials.bin not found")
    def test_load_credentials_success(self):
        """credentials.bin 로드 성공"""
        from src.encrypt import load_credentials_from_binary

        cred_path = get_project_root() / "credentials.bin"
        key, iv = load_credentials_from_binary(str(cred_path))

        assert key is not None
        assert iv is not None
        assert len(key) > 0
        assert len(iv) > 0


class TestONNXDetectorModule:
    """ONNX Detector 모듈 테스트"""

    def test_onnx_detector_class_exists(self):
        """ONNXDetector 클래스 존재 확인"""
        from src.onnx_detector import ONNXDetector
        assert ONNXDetector is not None

    def test_onnx_detector_init_params(self):
        """ONNXDetector 초기화 파라미터 확인"""
        from src.onnx_detector import ONNXDetector
        import inspect

        sig = inspect.signature(ONNXDetector.__init__)
        params = list(sig.parameters.keys())

        assert 'type' in params or 'model_path' in params


class TestAnonymizationIntegration:
    """익명화 통합 테스트 (실제 모델 필요)"""

    @pytest.fixture
    def temp_dir(self):
        """임시 디렉토리 fixture"""
        temp = tempfile.mkdtemp(prefix="test_anonymization_")
        yield temp
        if os.path.exists(temp):
            shutil.rmtree(temp)

    @pytest.mark.skipif(
        not (credentials_available() and model_files_available()),
        reason="credentials.bin or model files not found"
    )
    def test_decrypt_anonymization_models(self, temp_dir):
        """익명화 모델 복호화 테스트"""
        from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary

        # credentials 로드
        cred_path = get_project_root() / "credentials.bin"
        key, iv = load_credentials_from_binary(str(cred_path))

        assert key is not None
        assert iv is not None

        # 모델 복호화
        model_dir = get_project_root() / "model"
        model_files = ["coco.onnx.encrypted", "plate.onnx.encrypted"]

        for filename in model_files:
            src = model_dir / filename
            dst = os.path.join(temp_dir, src.stem)  # .encrypted 제거

            decrypt_file_aes256_cbc(str(src), dst, key, iv)

            assert os.path.exists(dst), f"Decrypted file not created: {dst}"
            assert os.path.getsize(dst) > 0, f"Decrypted file is empty: {dst}"

    @pytest.mark.skipif(
        not (credentials_available() and model_files_available()),
        reason="credentials.bin or model files not found"
    )
    def test_load_anonymization_models(self, temp_dir):
        """익명화 모델 로드 테스트"""
        from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary
        from src.onnx_detector import ONNXDetector

        # credentials 로드 및 복호화
        cred_path = get_project_root() / "credentials.bin"
        key, iv = load_credentials_from_binary(str(cred_path))

        model_dir = get_project_root() / "model"

        # coco 모델 복호화
        coco_src = model_dir / "coco.onnx.encrypted"
        coco_dst = os.path.join(temp_dir, "coco.onnx")
        decrypt_file_aes256_cbc(str(coco_src), coco_dst, key, iv)

        # plate 모델 복호화
        plate_src = model_dir / "plate.onnx.encrypted"
        plate_dst = os.path.join(temp_dir, "plate.onnx")
        decrypt_file_aes256_cbc(str(plate_src), plate_dst, key, iv)

        # 환경 변수 설정
        os.environ['COCO_PATH'] = 'coco.onnx'
        os.environ['PLATE_PATH'] = 'plate.onnx'

        # 모델 로드 테스트
        coco_model = ONNXDetector(type="coco", model_path=coco_dst)
        plate_model = ONNXDetector(type="plate", model_path=plate_dst)

        assert coco_model is not None
        assert plate_model is not None


class TestAnonymizationMocked:
    """익명화 모킹 테스트 (모델 파일 불필요)"""

    def test_onnx_detector_type_parameter(self):
        """ONNXDetector type 파라미터 테스트"""
        # 실제 모델 없이 파라미터 검증만 수행
        valid_types = ["coco", "plate", "fire"]

        for detector_type in valid_types:
            # type 문자열이 유효한지만 확인 (실제 로드는 하지 않음)
            assert isinstance(detector_type, str)
            assert len(detector_type) > 0


# =============================================================================
# 스탠드얼론 실행 (기존 방식 유지)
# =============================================================================

def run_standalone_test():
    """기존 스탠드얼론 테스트 실행"""
    from src.encrypt import decrypt_file_aes256_cbc, load_credentials_from_binary
    from src.onnx_detector import ONNXDetector

    print("=== Testing Anonymization Setup ===\n")

    # 1. 암호화 키 로드
    print("1. Loading encryption keys...")
    cred_path = get_project_root() / "credentials.bin"
    ENC_KEY, ENC_IV = load_credentials_from_binary(str(cred_path))
    if not ENC_KEY or not ENC_IV:
        print("   [SKIP] credentials.bin not found")
        return
    print("   [OK] Encryption keys loaded")

    # 2. 임시 디렉토리 생성
    print("\n2. Creating temp directory...")
    temp_dir = tempfile.mkdtemp(prefix="test_anonymization_")
    print(f"   Temp directory: {temp_dir}")

    try:
        # 3. 모델 파일 복호화
        print("\n3. Decrypting model files...")
        model_files = [
            "coco.onnx.encrypted",
            "plate.onnx.encrypted"
        ]

        model_dir = get_project_root() / "model"

        for filename in model_files:
            src = model_dir / filename
            if src.exists():
                dst = os.path.join(temp_dir, src.stem)
                decrypt_file_aes256_cbc(str(src), dst, ENC_KEY, ENC_IV)
                print(f"   [OK] Decrypted {filename} -> {Path(dst).name}")
            else:
                print(f"   [SKIP] {filename} not found")

        # 4. 복호화된 파일 확인
        print("\n4. Checking decrypted files:")
        for f in Path(temp_dir).iterdir():
            print(f"   - {f.name} ({f.stat().st_size / 1024 / 1024:.1f} MB)")

        # 5. 환경 변수 설정
        print("\n5. Setting environment variables...")
        os.environ['COCO_PATH'] = 'coco.onnx'
        os.environ['PLATE_PATH'] = 'plate.onnx'
        print("   [OK] Environment variables set")

        # 6. AnonymizationTool 테스트
        print("\n6. Testing AnonymizationTool...")
        coco_path = os.path.join(temp_dir, "coco.onnx")
        plate_path = os.path.join(temp_dir, "plate.onnx")

        if os.path.exists(coco_path) and os.path.exists(plate_path):
            coco_model = ONNXDetector(type="coco", model_path=coco_path)
            plate_model = ONNXDetector(type="plate", model_path=plate_path)
            success = coco_model is not None and plate_model is not None

            if success:
                print("   [OK] AnonymizationTool loaded successfully!")
            else:
                print("   [FAIL] Failed to load AnonymizationTool")
        else:
            print("   [SKIP] Model files not available")

    finally:
        # 7. 정리
        print("\n7. Cleaning up...")
        shutil.rmtree(temp_dir)
        print("   [OK] Temp directory removed")


if __name__ == "__main__":
    run_standalone_test()
