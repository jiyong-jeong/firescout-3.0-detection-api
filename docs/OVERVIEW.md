# firescout-3.0-detection-api

FastAPI 기반 화재·연기 탐지 API 서버로, YOLO 계열 모델을 이용해 이미지에서 화재/연기를 탐지하고 사람·차량 번호판을 자동으로 비식별화(모자이크)하는 기능을 제공한다.

## 기술 스택
- Python 3.11, FastAPI, Uvicorn
- ONNX Runtime, PyTorch/TorchVision, OpenCV 기반 추론 파이프라인
- YOLOv8(화재/연기), YOLOv3 계열(사람/번호판) 모델 조합 사용
- 소스 난독화 및 Docker 멀티스테이지 빌드로 배포 (탐지 모델 파일은 이 저장소에 포함되지 않음)

## 주요 기능
- 동기(`/process`, `/inference`)·비동기(`/process/async`) 이미지 추론 API 제공
- 어안 렌즈 왜곡 보정(dewarp) 및 이미지 분할·회전 전처리 지원
- 탐지 결과에 대한 사람/번호판 자동 비식별화(모자이크) 처리
- 외부 클라우드 API로 탐지 이벤트 전송(서킷 브레이커 적용) 및 헬스체크/메트릭 엔드포인트 제공
- 플랫폼(CPU/CUDA/Apple Metal)별 설정 오버라이드를 지원하는 구성 관리자 포함

## 디렉터리 구조
```
├── src/       # 추론·전처리·비식별화·설정 등 핵심 로직
├── tests/     # 단위/통합 테스트 및 부하 테스트
├── scripts/   # 실행·빌드·배포용 유틸리티 스크립트
├── docs/      # 아키텍처 및 연동 문서
└── configs/   # 서비스 설정 예시 파일
```
