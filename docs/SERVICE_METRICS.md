# Service Metrics System - 설계 문서

## 1. 개요

### 1.1 목적
FastAPI-Uvicorn 멀티워커 환경에서 AI 모델의 처리량과 평균 속도를 측정하고 집계하는 시스템.

### 1.2 요구사항
- Redis 등 외부 의존성 없이 구현
- 멀티워커 환경에서 worker간 데이터 공유
- Worker별 메트릭 분리 관리 (write 충돌 방지)
- 한국시간(KST) 기준 주기적 집계 (프로덕션: 24시간, 테스트: 5분)
- 이전 주기 메트릭 보존 및 조회

---

## 2. 아키텍처

### 2.1 기술 스택
| 구성요소 | 기술 |
|---------|------|
| 프로세스간 데이터 공유 | `multiprocessing.shared_memory` |
| 동시성 제어 | `fcntl.flock` (파일 기반 락) |
| 데이터 직렬화 | `struct` (바이너리 패킹) |

### 2.2 시스템 구조

```
┌─────────────────────────────────────────────────────────────────┐
│                         Shared Memory                            │
│  ┌─────────┬──────────────────────┬──────────────────────┐      │
│  │ HEADER  │   PREVIOUS_SLOTS     │    CURRENT_SLOTS     │      │
│  │ 24bytes │   1792 bytes         │    1792 bytes        │      │
│  │         │   (32 workers)       │    (32 workers)      │      │
│  └─────────┴──────────────────────┴──────────────────────┘      │
│                         Total: 3608 bytes                        │
└─────────────────────────────────────────────────────────────────┘
                              ▲
                              │ read/write
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
   ┌────┴────┐          ┌────┴────┐          ┌────┴────┐
   │ Worker1 │          │ Worker2 │          │ Worker3 │
   │ (slot0) │          │ (slot1) │          │ (slot2) │
   └─────────┘          └─────────┘          └─────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │   Lock File     │
                    │ /tmp/firescout_ │
                    │  metrics.lock   │
                    └─────────────────┘
```

---

## 3. 데이터 구조

### 3.1 Shared Memory Layout

```
Offset 0:     [HEADER - 24 bytes]
              - previous_period_start (8 bytes, double)
              - previous_period_end (8 bytes, double)
              - current_period_start (8 bytes, double)

Offset 24:    [PREVIOUS_SLOTS - 1792 bytes]
              - 32 worker slots × 56 bytes each

Offset 1816:  [CURRENT_SLOTS - 1792 bytes]
              - 32 worker slots × 56 bytes each

Total: 3608 bytes
```

### 3.2 Worker Slot 구조 (56 bytes)

| Field | Type | Size | Description |
|-------|------|------|-------------|
| pid | double | 8 bytes | Worker Process ID |
| fire_processing_time_ms | double | 8 bytes | 화재 감지 총 처리 시간 (ms) |
| fire_call_count | double | 8 bytes | 화재 감지 호출 횟수 |
| plate_processing_time_ms | double | 8 bytes | 번호판 감지 총 처리 시간 (ms) |
| plate_call_count | double | 8 bytes | 번호판 감지 호출 횟수 |
| human_processing_time_ms | double | 8 bytes | 사람 감지 총 처리 시간 (ms) |
| human_call_count | double | 8 bytes | 사람 감지 호출 횟수 |

---

## 4. 주기 관리

### 4.1 테스트 모드 (TEST_MODE = True)
- **주기**: 5분 단위 (매 시 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55분)
- **예시**: 17:00~17:05 수집 → 17:05에 rotate → `/metrics`에서 17:00~17:05 데이터 조회

### 4.2 프로덕션 모드 (TEST_MODE = False)
- **주기**: 24시간 (매일 00:00 KST 기준)
- **예시**: 12월 17일 수집 → 12월 18일 00:00에 rotate → `/metrics`에서 12월 17일 데이터 조회

### 4.3 Rotate 동작

```
시간 흐름 →

Period 1 (17:00-17:05)     Period 2 (17:05-17:10)
[CURRENT에 수집]            [PREVIOUS로 이동] → [CURRENT 초기화] → [CURRENT에 수집]
                                    ↑
                               17:05 rotate
```

---

## 5. API 명세

### 5.1 GET /metrics
**이전 주기(완료된) 메트릭 조회** - 메인 출력용

```json
{
  "per_worker": {
    "worker-12345": {
      "fire_processing_time_ms": 2500.5,
      "fire_call_count": 100,
      "plate_processing_time_ms": 500.2,
      "plate_call_count": 50,
      "human_processing_time_ms": 750.8,
      "human_call_count": 50
    }
  },
  "totals": {
    "fire_processing_time_ms": 5000.0,
    "fire_call_count": 200,
    "plate_processing_time_ms": 1000.0,
    "plate_call_count": 100,
    "human_processing_time_ms": 1500.0,
    "human_call_count": 100
  },
  "averages": {
    "fire_avg_ms": 25.0,
    "plate_avg_ms": 10.0,
    "human_avg_ms": 15.0
  },
  "period_info": {
    "period_start": "2025-12-18 17:00:00 KST",
    "period_end": "2025-12-18 17:05:00 KST",
    "current_time": "2025-12-18 17:08:30 KST",
    "status": "completed",
    "test_mode": true
  },
  "worker_count": 2
}
```

### 5.2 GET /metrics/current
**현재 수집 중인 메트릭 조회** - 실시간 모니터링용

```json
{
  "per_worker": { ... },
  "totals": { ... },
  "averages": { ... },
  "period_info": {
    "period_start": "2025-12-18 17:05:00 KST",
    "period_end": "2025-12-18 17:10:00 KST",
    "current_time": "2025-12-18 17:08:30 KST",
    "elapsed_seconds": 210,
    "remaining_seconds": 90,
    "status": "collecting",
    "test_mode": true
  },
  "worker_count": 2
}
```

### 5.3 POST /metrics/reset
**강제 rotate 실행**

```json
{
  "status": "success",
  "message": "Metrics reset successfully"
}
```

---

## 6. 동시성 제어

### 6.1 Lock 전략

| 작업 | Lock 필요 | 이유 |
|------|----------|------|
| `_rotate_metrics()` | O | current→previous 복사 및 초기화 |
| `record_*()` | O | read-modify-write 패턴 보호 |
| `get_*_metrics()` | X | 읽기 전용, 최신 데이터 보장 불필요 |

### 6.2 Lock 구현

```python
# 파일 기반 락 (fcntl.flock)
LOCK_FILE_PATH = "/tmp/firescout_metrics.lock"

def _acquire_lock(self):
    fcntl.flock(self._lock_fd, fcntl.LOCK_EX)  # Exclusive lock

def _release_lock(self):
    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)  # Unlock
```

### 6.3 Race Condition 방지

```
Without Lock (문제 발생 가능):
Worker A: [rotate 시작] [current→previous] [current 리셋]
Worker B:                    [record: read] [modify] [write]
                                    ↑
                              데이터 손실!

With Lock (안전):
Worker A: [락 획득] [rotate] [락 해제]
Worker B:          [락 대기...] [락 획득] [record] [락 해제]
```

---

## 7. 메트릭 수집 위치

### 7.1 inference_engine.py

```python
# 화재/연기 감지 (process_image 메서드)
if self.inference_config.enable:
    fire_start = time.time()
    fire_detections, smoke_detections = await self._detect_fire_smoke(...)
    fire_time = int((time.time() - fire_start) * 1000)

    # 메트릭 기록
    metrics_mgr = get_metrics_manager()
    if metrics_mgr:
        metrics_mgr.record_fire_detection(float(fire_time))

# 번호판/사람 감지 (_detect_credentials 메서드)
# 주의: fire_detected=True일 때만 실행됨
plate_start = time.time()
plate_result = await loop.run_in_executor(...)
plate_time_ms = (time.time() - plate_start) * 1000

human_start = time.time()
coco_result = await loop.run_in_executor(...)
human_time_ms = (time.time() - human_start) * 1000

# 메트릭 기록
metrics_mgr = get_metrics_manager()
if metrics_mgr:
    metrics_mgr.record_plate_detection(plate_time_ms)
    metrics_mgr.record_human_detection(human_time_ms)
```

---

## 8. 설정

### 8.1 metrics_manager.py 설정값

```python
# 모드 설정
TEST_MODE = True  # False로 변경 시 24시간 주기

# Shared Memory 설정
SHARED_MEMORY_NAME = "firescout_metrics_v2"
MAX_WORKERS = 32  # 최대 지원 worker 수

# Lock 파일 경로
LOCK_FILE_PATH = "/tmp/firescout_metrics.lock"
```

### 8.2 프로덕션 배포 시 체크리스트

- [ ] `TEST_MODE = False` 변경
- [ ] `/tmp/firescout_metrics.lock` 경로 권한 확인
- [ ] Shared memory 정리 스크립트 준비

---

## 9. 운영 가이드

### 9.1 서버 시작

```bash
python main.py
```

### 9.2 Shared Memory 정리

```bash
python3 << 'EOF'
from multiprocessing import shared_memory
for name in ['firescout_metrics_v1', 'firescout_metrics_v2']:
    try:
        shm = shared_memory.SharedMemory(name=name)
        shm.close()
        shm.unlink()
        print(f'Cleaned: {name}')
    except FileNotFoundError:
        pass
EOF
```

### 9.3 메트릭 조회

```bash
# 이전 주기 (완료된) 메트릭
curl -s http://localhost:9999/metrics | python3 -m json.tool

# 현재 수집 중인 메트릭
curl -s http://localhost:9999/metrics/current | python3 -m json.tool

# 강제 rotate
curl -X POST http://localhost:9999/metrics/reset
```

### 9.4 부하 테스트

```bash
for i in {1..20}; do
  curl -s -X POST http://localhost:9999/process \
    -F "file=@./test.jpg" \
    -F "camera_uuid=test-$i" \
    -F "send_to_cloud=false" &
done
wait
curl -s http://localhost:9999/metrics/current | python3 -m json.tool
```

---

## 10. 제한사항

| 항목 | 제한 | 비고 |
|------|------|------|
| 최대 Worker 수 | 32 | `MAX_WORKERS` 변경으로 확장 가능 |
| Shared Memory 크기 | 3608 bytes | Worker 수에 비례 |
| Lock 방식 | 파일 기반 | Unix 계열 OS만 지원 (fcntl) |
| 이전 주기 보존 | 1개 | 가장 최근 완료된 주기만 조회 가능 |

---

## 11. 파일 구조

```
firescout-3.0-detection-api/
├── main.py                      # API 엔드포인트 정의
├── src/
│   ├── metrics_manager.py       # 메트릭 관리 핵심 모듈
│   └── inference_engine.py      # 메트릭 수집 위치
└── docs/
    └── SERVICE_METRICS.md       # 본 문서
```
