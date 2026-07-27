#!/usr/bin/env python3
"""
이미지 업로드 테스트
"""
import requests
import sys
from pathlib import Path

def test_endpoints(image_path):
    """각 엔드포인트 테스트"""
    
    if not Path(image_path).exists():
        print(f"Error: Image file not found: {image_path}")
        return
    
    # 이미지 파일 정보
    file_size = Path(image_path).stat().st_size
    print(f"Testing with image: {image_path} ({file_size} bytes)")
    
    base_url = "http://localhost:9999"
    
    # 1. /inference 테스트
    print("\n1. Testing /inference endpoint:")
    try:
        with open(image_path, 'rb') as f:
            response = requests.post(
                f"{base_url}/inference",
                files={'file': ('test.jpg', f, 'image/jpeg')}
            )
        print(f"   Status: {response.status_code}")
        if response.ok:
            print(f"   Response: {response.json()}")
        else:
            print(f"   Error: {response.text}")
    except Exception as e:
        print(f"   Exception: {e}")
    
    # 2. /process 테스트
    print("\n2. Testing /process endpoint:")
    try:
        with open(image_path, 'rb') as f:
            response = requests.post(
                f"{base_url}/process",
                files={'file': ('test.jpg', f, 'image/jpeg')},
                data={
                    'camera_uuid': 'test-camera',
                    'send_to_cloud': 'false'
                }
            )
        print(f"   Status: {response.status_code}")
        if response.ok:
            result = response.json()
            print(f"   Fire confidence: {result.get('fire_confidence', 'N/A')}")
            print(f"   Smoke confidence: {result.get('smoke_confidence', 'N/A')}")
            print(f"   Cloud queued: {result.get('cloud_queued', 'N/A')}")
        else:
            print(f"   Error: {response.text}")
    except Exception as e:
        print(f"   Exception: {e}")
    
    # 3. 이미지 검증
    print("\n3. Verifying image locally:")
    try:
        from PIL import Image
        img = Image.open(image_path)
        print(f"   Format: {img.format}")
        print(f"   Size: {img.size}")
        print(f"   Mode: {img.mode}")
        print("   ✅ Image is valid")
    except Exception as e:
        print(f"   ❌ Image validation failed: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_endpoints(sys.argv[1])
    else:
        # 기본 테스트 이미지 찾기
        test_images = list(Path(".").glob("*.jpg")) + list(Path(".").glob("*.png"))
        if test_images:
            test_endpoints(str(test_images[0]))
        else:
            print("Usage: python test_image_upload.py <image_path>")
            print("No test images found in current directory")