#!/bin/bash

# Process 엔드포인트 테스트 스크립트

echo "=== Testing /process endpoint ==="

# 테스트 이미지 찾기
TEST_IMAGE=$(find . -name "*.jpg" -o -name "*.png" | head -1)

if [ -z "$TEST_IMAGE" ]; then
    echo "Error: No test image found"
    echo "Please add a .jpg or .png file to test"
    exit 1
fi

echo "Using test image: $TEST_IMAGE"

# 올바른 엔드포인트 호출
echo -e "\n1. Testing correct endpoint (/process):"
curl -X POST http://localhost:9999/process \
  -F "file=@$TEST_IMAGE" \
  -F "camera_uuid=test-camera-001" \
  -F "send_to_cloud=false" \
  -w "\nHTTP Status: %{http_code}\n"

# 잘못된 엔드포인트 예시 (404 에러)
echo -e "\n\n2. Wrong endpoint example (/inference/process) - This will return 404:"
curl -X POST http://localhost:9999/inference/process \
  -F "file=@$TEST_IMAGE" \
  -w "\nHTTP Status: %{http_code}\n"

# 레거시 엔드포인트 예시
echo -e "\n\n3. Legacy endpoint (/inference):"
curl -X POST http://localhost:9999/inference \
  -F "file=@$TEST_IMAGE" \
  -w "\nHTTP Status: %{http_code}\n"