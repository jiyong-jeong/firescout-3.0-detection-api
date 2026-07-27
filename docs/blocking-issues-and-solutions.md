# YOLO 인퍼런스 블로킹 문제 분석 및 해결 방안

## 현재 시스템의 블로킹 포인트

### 1. **모델 로딩 시점의 블로킹**
```python
# 문제: 동기적 모델 로딩
self.fire_model = YOLO(model_path)  # 블로킹 (수초)
self.fire_model.to(device)          # 블로킹 (GPU 전송)
```

### 2. **인퍼런스 실행 시 블로킹**
```python
# 문제: 단일 모델 인스턴스로 인한 병목
results = model.predict(...)  # 한 번에 하나씩만 처리
```

### 3. **이미지 전처리 블로킹**
```python
# 문제: 동기적 이미지 처리
img = Image.open(io.BytesIO(image_data))  # CPU 블로킹
img = img.resize((640, 640))              # CPU 블로킹
```

### 4. **익명화 처리의 블로킹**
```python
# 문제: 파일 I/O와 동기적 처리
with open(temp_file, 'wb') as f:
    f.write(image_data)  # 디스크 I/O 블로킹
result = anonymizer.process_image(temp_file)  # 블로킹
```

### 5. **결과 파싱의 블로킹**
```python
# 문제: CPU에서 텐서 변환
for box in boxes:
    xyxy = box.xyxy[0].cpu().numpy()  # GPU→CPU 전송 블로킹
```

## 해결 방안

### 1. **모델 풀링 (Model Pooling)**
```python
class ModelPool:
    def __init__(self, model_path: str, pool_size: int = 2):
        # 여러 모델 인스턴스를 미리 로드
        self.models = queue.Queue(maxsize=pool_size)
        for _ in range(pool_size):
            model = YOLO(model_path)
            self.models.put(model)
```
**장점**: 
- 동시에 여러 인퍼런스 처리 가능
- 모델 로딩 대기 시간 제거

### 2. **비동기 이미지 전처리**
```python
async def _preprocess_image_async(self, image_data: bytes):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        self.thread_pool,  # 별도 스레드에서 처리
        self._preprocess_sync,
        image_data
    )
```
**장점**:
- CPU 작업을 별도 스레드로 분리
- 메인 이벤트 루프 블로킹 방지

### 3. **병렬 처리 파이프라인**
```python
# 화재 감지와 익명화를 동시에 실행
tasks = [
    self._detect_fire_smoke_async(img),
    self._detect_credentials_async(image_data)
]
results = await asyncio.gather(*tasks)
```
**장점**:
- 두 모델이 동시에 실행
- 전체 처리 시간 단축

### 4. **메모리 맵 파일 사용**
```python
# 디스크 I/O 최적화
with mmap.mmap(file.fileno(), length=0, access=mmap.ACCESS_READ) as mmapped:
    # 메모리 맵으로 빠른 접근
```
**장점**:
- 디스크 I/O 대기 시간 감소
- 메모리 효율성 향상

### 5. **배치 처리**
```python
class BatchInferenceEngine:
    async def _process_batch(self, images: List[np.ndarray]):
        # 여러 이미지를 한 번에 처리
        batch_tensor = torch.stack([self.transform(img) for img in images])
        results = self.model(batch_tensor)
```
**장점**:
- GPU 활용도 극대화
- 처리량(throughput) 대폭 향상

### 6. **GPU 메모리 최적화**
```python
# TF32 활성화 (Ampere GPU)
torch.backends.cuda.matmul.allow_tf32 = True

# 메모리 프리페치
with torch.cuda.stream(self.inference_stream):
    results = model(input_tensor)
```

## 성능 비교

### 기존 방식
```
요청 → 이미지 전처리 → 화재 감지 → 익명화 → 응답
        (100ms)      (300ms)    (200ms)   = 600ms
```

### 최적화된 방식
```
요청 → 이미지 전처리 ─┬─→ 화재 감지 ─┐
        (100ms)      └─→ 익명화    ─┴→ 응답
                         (병렬 처리)    = 400ms
```

### 모델 풀 + 배치 처리
```
요청1 ─┐
요청2 ─┼→ 배치 전처리 → 배치 인퍼런스 → 응답들
요청3 ─┘   (150ms)       (350ms)      = 500ms/3 = 167ms/요청
```

## 사용 방법

### 1. 환경 변수 설정
```bash
# 최적화 엔진 활성화
export USE_OPTIMIZED_ENGINE=true

# 모델 풀 크기 (동시 처리 가능한 수)
export MODEL_POOL_SIZE=3

# 스레드 풀 크기 (전처리용)
export THREAD_POOL_SIZE=4
```

### 2. 실행
```bash
python main.py
```

### 3. 모니터링
```bash
# 비동기 처리 통계 확인
curl http://localhost:9999/process/async/stats
```

## 주의사항

1. **메모리 사용량**: 모델 풀은 메모리를 더 많이 사용
2. **GPU 메모리**: 여러 모델 인스턴스가 GPU 메모리 점유
3. **첫 요청 지연**: 모델 풀 초기화 시간 필요

## 권장 설정

### 개발 환경 (M1 MacBook)
```bash
USE_OPTIMIZED_ENGINE=true
MODEL_POOL_SIZE=2
THREAD_POOL_SIZE=4
```

### 프로덕션 환경 (NVIDIA GPU)
```bash
USE_OPTIMIZED_ENGINE=true
MODEL_POOL_SIZE=4
THREAD_POOL_SIZE=8
```

## 추가 최적화 아이디어

1. **TensorRT 변환**: NVIDIA GPU에서 추가 가속
2. **ONNX 변환**: 크로스 플랫폼 최적화
3. **양자화**: INT8 양자화로 속도 향상
4. **프루닝**: 모델 경량화
5. **지식 증류**: 작은 모델로 비슷한 성능