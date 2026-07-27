#!/bin/bash

# Firescout Detection API v2 실행 스크립트
# M1 MacBook Pro 최적화

echo "Starting Firescout Detection API v2..."
echo "Platform: macOS (Apple Silicon)"
echo "Device: Metal Performance Shaders (MPS)"

# 로깅 설정
export LOG_LEVEL=${LOG_LEVEL:-INFO}  # 기본값: INFO (DEBUG, INFO, WARNING, ERROR, CRITICAL)
export LOG_JSON_CONSOLE=${LOG_JSON_CONSOLE:-false}  # 콘솔에 JSON 포맷 사용 여부
export JSON_AS_ASCII=False

echo "Log Level: $LOG_LEVEL"
echo "JSON Console Logging: $LOG_JSON_CONSOLE"

# Cloud API 토큰 설정 (필요시)
# export CLOUD_API_TOKEN="your-token-here"

# MPS 관련 환경 변수 (선택적)
export PYTORCH_ENABLE_MPS_FALLBACK=1  # MPS에서 지원하지 않는 연산은 CPU로 폴백

# 실행
python main.py