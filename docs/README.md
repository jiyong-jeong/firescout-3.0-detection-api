- 실행방법
  - docker 기반 실행방법
      - docker image pulling
        - docker-pull.sh ${IMAGE VERSION}
      - docker image install
        - docker-install.sh
  - venv python 기반 실행방법
      - python -m venv yolo
      - source yolo/bin/activate
      - pip install -r requirements.txt
      - ./run.sh
 
- API 요청 방법
  - POST http://localhost:9999/inference
    - curl --location 'http://localhost:9999/inference' --form 'file=@"이미지파일"'
  - POST http://localhost:9999/inference-to-threshold
    - curl --location 'http://localhost:9999/inference-to-threshold' --form 'file=@"이미지파일"' --form 'conf_threshold="0.1"'  --form 'iou_threshold="0.1"'  --form 'image_size="640"'       
 


- 용어 설명
  - conf (Confidence Threshold)
    - 유형: float ( 기본값: 0.25 )
    - 설명: 탐지된 객체의 최소 신뢰도 임계값을 설정합니다. 이 값보다 낮은 신뢰도로 탐지된 객체는 무시됩니다. 높은 값을 설정하면 오탐지를 줄이는 데 도움이 됩니다.

  - iou (Intersection Over Union Threshold)
    - 유형: float ( 기본값: 0.7 )
    - 설명: 비최대 억제(NMS)에 사용되는 IoU 임계값입니다. 낮은 값은 중복된 바운딩 박스를 제거하여 탐지 결과를 간소화합니다.
   
    IoU(Intersection over Union) 임계값은 객체 탐지 알고리즘에서 중복된 탐지를 제거하는 데 사용되는 중요한 매개변수입니다. NMS(Non-Maximum Suppression)에서 이 값은 다음과 같이 작동합니다:

------ iou 에 대해 chat cpt 물어봤을 때 답변-------

정의: IoU는 두 바운딩 박스의 겹치는 영역을 두 박스의 전체 영역으로 나눈 값입니다.
범위: IoU 값은 0(겹치지 않음)에서 1(완전히 겹침) 사이입니다.
NMS에서의 역할: NMS는 여러 겹치는 탐지 중에서 가장 높은 신뢰도를 가진 탐지를 선택하고 나머지를 제거합니다.
임계값 적용: 설정된 IoU 임계값보다 높은 IoU를 가진 중복 탐지들은 제거됩니다.

조정 효과:
낮은 임계값: 더 많은 중복 박스가 제거되어 탐지 수가 줄어듭니다.
높은 임계값: 더 많은 탐지가 유지되지만 중복 가능성이 높아집니다.
기본값: YOLO 모델에서는 일반적으로 0.7의 IoU 임계값이 사용됩니다.

유연성: 이 값은 사용 사례에 따라 조정할 수 있으며, 탐지의 정확성과 중복 제거 사이의 균형을 조절합니다.

IoU 임계값을 적절히 설정함으로써, 객체 탐지 알고리즘의 성능을 최적화하고 불필요한 중복 탐지를 효과적으로 제거할 수 있습니다.
