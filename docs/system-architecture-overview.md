# Firescout Detection API - 시스템 아키텍처 및 플로우

## 1. 전체 시스템 구성도

```mermaid
graph TB
    subgraph "AI-Box (Java)"
        A[Camera] -->|Image| B[AI-Box Service]
        B -->|HTTP POST| C{Load Balancer}
    end
    
    subgraph "Detection API (Python)"
        C -->|Request| D[FastAPI Server]
        D --> E{Routing}
        
        E -->|Sync| F[/process]
        E -->|Async| G[/process/async]
        E -->|Legacy| H[/inference]
        
        subgraph "Inference Pipeline"
            F --> I[Image Validation]
            G --> I
            H --> I
            
            I --> J[Inference Engine]
            
            subgraph "Models"
                K[YOLO v8<br/>Fire/Smoke]
                L[YOLO v3<br/>Person/Plate]
            end
            
            J --> K
            J --> L
        end
        
        subgraph "Background Services"
            M[Async Task Queue]
            N[Cloud Service]
            O[Circuit Breaker]
        end
        
        F --> N
        G --> M
        M --> J
        N --> O
    end
    
    subgraph "Cloud Platform"
        O -->|HTTPS| P[Firescout Cloud API]
        P --> Q[Event Storage]
        P --> R[Analytics]
    end
```

## 2. 데이터 플로우 다이어그램

### 2.1 동기 처리 플로우 (/process)

```mermaid
sequenceDiagram
    participant AIBox as AI-Box
    participant API as Detection API
    participant Fire as Fire Model
    participant Anon as Anonymization
    participant Cloud as Cloud Service
    
    AIBox->>API: POST /process<br/>(image, camera_uuid)
    
    API->>API: 이미지 검증
    
    par 병렬 처리
        API->>Fire: 화재/연기 감지
        Fire-->>API: detections, confidence
    and
        API->>Anon: 사람/번호판 감지
        Anon-->>API: credential_regions
    end
    
    API-->>AIBox: 200 OK<br/>(results, timing)
    
    opt 임계값 초과 시
        API->>Cloud: Background Task<br/>(event, blurred_image)
        Cloud-->>Cloud: Retry with Circuit Breaker
    end
```

### 2.2 비동기 처리 플로우 (/process/async)

```mermaid
sequenceDiagram
    participant AIBox as AI-Box
    participant API as Detection API
    participant Queue as Task Queue
    participant Worker as Worker Pool
    participant Models as Models
    
    AIBox->>API: POST /process/async<br/>(image, camera_uuid)
    API->>Queue: Task 등록
    API-->>AIBox: 202 Accepted<br/>(task_id)
    
    Note over AIBox,API: 즉시 응답 (수십ms)
    
    Worker->>Queue: Task 가져오기
    Worker->>Models: 인퍼런스 실행
    Models-->>Worker: 결과
    Worker->>Worker: 결과 저장
    
    loop 폴링
        AIBox->>API: GET /process/async/{task_id}
        API-->>AIBox: Task 상태
    end
    
    AIBox->>API: GET /process/async/{task_id}
    API-->>AIBox: 완료된 결과
```

## 3. 컴포넌트 상세 설명

### 3.1 API 엔드포인트

```yaml
/process:
  - 설명: 통합 처리 (화재감지 + 익명화 + 클라우드)
  - 방식: 동기 (완료까지 대기)
  - 응답시간: 300-600ms
  - 용도: 실시간 처리가 필요한 경우

/process/async:
  - 설명: 비동기 처리
  - 방식: 즉시 task_id 반환
  - 응답시간: 20-50ms
  - 용도: 대량 처리, 네트워크 불안정 환경

/inference:
  - 설명: 레거시 화재/연기 감지만
  - 방식: 동기
  - 용도: 하위 호환성

/anonymization:
  - 설명: 레거시 익명화만
  - 방식: 동기
  - 용도: 하위 호환성
```

### 3.2 주요 모듈 구조

```
src/
├── inference_engine.py      # 기본 추론 엔진
├── optimized_inference_engine.py  # 최적화 버전
├── async_inference_service.py     # 비동기 처리 서비스
├── cloud_service.py         # 클라우드 연동
├── platform_detector.py     # 하드웨어 감지
├── config_manager.py        # 설정 관리
├── anonymization.py         # 비식별화 처리
└── logger.py               # 통합 로깅
```

## 4. 처리 단계별 상세 플로우

### 4.1 이미지 처리 파이프라인

```mermaid
graph LR
    A[Raw Image<br/>Bytes] --> B[Image Validation<br/>PIL.Image.open]
    B --> C{Valid?}
    C -->|No| D[400 Error]
    C -->|Yes| E[Preprocessing]
    
    E --> F[Resize<br/>640x640]
    F --> G[RGB Convert]
    G --> H[Numpy Array]
    
    H --> I[YOLO v8<br/>Fire/Smoke]
    H --> J[YOLO v3<br/>Person/Plate]
    
    I --> K[Parse Results]
    J --> L[Parse Results]
    
    K --> M[Confidence<br/>Calculation]
    L --> N[Blur Regions]
    
    M --> O[Final Result]
    N --> O
```

### 4.2 클라우드 전송 플로우

```mermaid
stateDiagram-v2
    [*] --> Check: 감지 확인
    
    Check --> Threshold: 임계값 체크
    Threshold --> Skip: 미달
    Threshold --> Prepare: 초과
    
    Skip --> [*]
    
    Prepare --> Blur: 이미지 블러
    Blur --> Queue: 이벤트 큐
    
    Queue --> Send: 전송 시도
    Send --> Success: 성공
    Send --> Fail: 실패
    
    Fail --> CircuitOpen: 회로차단기
    CircuitOpen --> LocalQueue: 로컬 큐 저장
    LocalQueue --> Retry: 재시도
    
    Success --> [*]
    Retry --> Send
```

## 5. 성능 최적화 전략

### 5.1 블로킹 제거

```python
# 기존 (블로킹)
result = model.predict(image)  # 300ms 대기

# 개선 (논블로킹)
# 1. 모델 풀
model = model_pool.acquire()
result = model.predict(image)
model_pool.release(model)

# 2. 비동기 실행
result = await loop.run_in_executor(None, model.predict, image)

# 3. 배치 처리
results = model.predict([img1, img2, img3])  # 3개 동시
```

### 5.2 병렬 처리

```python
# 순차 처리 (600ms)
fire_result = detect_fire(image)      # 300ms
anon_result = detect_person(image)    # 300ms

# 병렬 처리 (300ms)
fire_task = asyncio.create_task(detect_fire(image))
anon_task = asyncio.create_task(detect_person(image))
fire_result, anon_result = await asyncio.gather(fire_task, anon_task)
```

## 6. 설정 및 환경 변수

### 6.1 플랫폼별 자동 설정

```yaml
# M1 MacBook Pro
device: mps
batch_size: 1
half_precision: false

# NVIDIA GPU Server
device: cuda
batch_size: 8
half_precision: true
```

### 6.2 주요 환경 변수

```bash
# 로깅
LOG_LEVEL=INFO              # DEBUG, INFO, WARNING, ERROR
LOG_JSON_CONSOLE=false      # 콘솔 JSON 출력

# 성능
USE_OPTIMIZED_ENGINE=true   # 최적화 엔진 사용
MODEL_POOL_SIZE=3          # 모델 인스턴스 수
THREAD_POOL_SIZE=4         # 전처리 스레드 수

# 클라우드
CLOUD_API_TOKEN=xxx        # API 토큰
```

## 7. 모니터링 엔드포인트

```yaml
/health:
  - 서비스 상태
  - 플랫폼 정보
  - 클라우드 연결 상태

/stats:
  - 처리 통계
  - 모델 정보
  - 성능 지표

/process/async/stats:
  - 비동기 큐 상태
  - 워커 상태
  - 평균 처리 시간
```

## 8. 에러 처리 및 복구

### 8.1 Circuit Breaker 패턴

```
정상 → 실패 3회 → Open (차단) → 30초 후 → Half-Open (테스트) → 성공 → 정상
                     ↓                           ↓
                  로컬 큐 저장                실패 시 Open 유지
```

### 8.2 재시도 전략

```python
재시도 횟수: 3회
재시도 간격: 1초 → 2초 → 4초 (exponential backoff)
최대 대기: 30초
```

## 9. 보안 및 암호화

```mermaid
graph LR
    A[model.pt.encrypted] --> B[AES-256-CBC<br/>복호화]
    B --> C[/tmp/decrypted/]
    C --> D[YOLO Load]
    D --> E[추론 실행]
    
    F[credentials.bin] --> B
```

## 10. 확장성 고려사항

1. **수평 확장**: 여러 API 인스턴스 실행 가능
2. **로드 밸런싱**: Nginx/HAProxy 사용
3. **캐싱**: Redis로 결과 캐싱 (선택사항)
4. **메시지 큐**: RabbitMQ/Kafka 연동 가능

---

이 문서는 Firescout Detection API의 전체 아키텍처와 처리 플로우를 설명합니다.
추가 질문이나 특정 부분에 대한 상세 설명이 필요하시면 말씀해 주세요.