#!/usr/bin/env python3
"""
API v2 테스트 스크립트
M1 MacBook Pro에서 실행
"""
import asyncio
import aiohttp
import time
import json
from pathlib import Path

API_URL = "http://localhost:9999"

async def test_health():
    """헬스체크 테스트"""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{API_URL}/health") as resp:
            data = await resp.json()
            print("=== Health Check ===")
            print(json.dumps(data, indent=2))
            assert data["status"] == "healthy"
            assert data["platform"] == "macos"
            assert data["device"] in ["mps", "cpu"]  # M1은 MPS 또는 CPU
            print("✅ Health check passed\n")

async def test_stats():
    """통계 조회 테스트"""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{API_URL}/stats") as resp:
            data = await resp.json()
            print("=== Statistics ===")
            print(f"Platform: {data['platform']['platform']}")
            print(f"CPU: {data['platform']['cpu_model']}")
            print(f"GPU Type: {data['platform']['gpu_type']}")
            print(f"Device: {data['inference']['device']}")
            print("✅ Stats retrieved\n")

async def test_process_endpoint(image_path: str):
    """통합 처리 엔드포인트 테스트"""
    print(f"=== Testing /process endpoint with {image_path} ===")
    
    async with aiohttp.ClientSession() as session:
        with open(image_path, 'rb') as f:
            data = aiohttp.FormData()
            data.add_field('file', f, filename='test.jpg', content_type='image/jpeg')
            data.add_field('camera_uuid', 'test-camera-001')
            data.add_field('send_to_cloud', 'false')  # 테스트시 클라우드 전송 비활성화
            
            start_time = time.time()
            async with session.post(f"{API_URL}/process", data=data) as resp:
                result = await resp.json()
                elapsed = (time.time() - start_time) * 1000
                
                print(json.dumps(result, indent=2))
                print(f"\n📊 Performance Metrics:")
                print(f"- Total request time: {elapsed:.1f}ms")
                print(f"- Inference time: {result['timing']['inference_ms']}ms")
                print(f"- Anonymization time: {result['timing']['anonymization_ms']}ms")
                print(f"- Processing time: {result['timing']['total_ms']}ms")
                print(f"- Device used: {result['device']}")
                
                assert result["success"] == True
                print("✅ Process endpoint test passed\n")

async def test_legacy_inference(image_path: str):
    """레거시 인퍼런스 엔드포인트 테스트"""
    print(f"=== Testing /inference endpoint ===")
    
    async with aiohttp.ClientSession() as session:
        with open(image_path, 'rb') as f:
            data = aiohttp.FormData()
            data.add_field('file', f, filename='test.jpg', content_type='image/jpeg')
            
            async with session.post(f"{API_URL}/inference", data=data) as resp:
                result = await resp.json()
                print(json.dumps(result, indent=2))
                print("✅ Legacy inference test passed\n")

async def main():
    """메인 테스트 함수"""
    print("🚀 Starting API v2 Tests on M1 MacBook Pro\n")
    
    # 테스트 이미지 찾기
    test_images = list(Path(".").glob("*.jpg")) + list(Path(".").glob("*.png"))
    if not test_images:
        print("❌ No test images found. Please add a .jpg or .png file to the directory.")
        return
    
    test_image = str(test_images[0])
    print(f"Using test image: {test_image}\n")
    
    # 테스트 실행
    await test_health()
    await test_stats()
    await test_process_endpoint(test_image)
    await test_legacy_inference(test_image)
    
    print("✅ All tests passed!")

if __name__ == "__main__":
    asyncio.run(main())