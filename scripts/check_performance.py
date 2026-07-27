import os
import PIL.Image as Image
import cv2

import time
import sys
import glob
import numpy
import json

from src.onnx_detector import ONNXDetector

'''
# python script/check_performance.py target_dir
# target_dir 에는 image 파일들을 놓으면 됩니다.
# 실행하면 check_performance_result 디렉토리가 생성되고 거기에 yolo 결과 파일들이 쌓입니다. 
'''


model = ONNXDetector(type="fire" ,model_path="model/best.onnx")
default_conf_threshold = 0.01
default_iou_threshold = 0.01
default_image_size = (640, 640)
result_dir = 'check_performance_result'
result_file = 'check_performance_result.csv'


def save_image(boxes, image, image_path):
    filename = image_path.split('/')[-1] + '_result.' + image.format.lower()
    saved_image_path = os.path.join(result_dir, filename)

    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


    for cls, xmin, ymin, xmax, ymax, conf in boxes:
        color = (0, 0, 255) if cls == "fire" else (0, 255, 0)
        label = f'{"Fire" if cls == "fire" else "Smoke"}: {conf:.2f}'

        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(img, label, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2)

    cv2.imwrite(saved_image_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def predict_image(img, conf_threshold, iou_threshold, image_size):

    results = model.predict(img, conf_threshold)

    fire_max_confidence = 0
    smoke_max_confidence = 0
    boxes = []
    for r in results:
        box = tuple()
        if r['label'].lower() == 'fire':
            fire_max_confidence = max(fire_max_confidence, r['score'])
            xmin, ymin, xmax, ymax = r['box']
            boxes.extend(('fire', xmin, ymin, xmax, ymax, r['score']))
        elif r['label'].lower()  == 'smoke':
            smoke_max_confidence = max(smoke_max_confidence, r['score'])
            xmin, ymin, xmax, ymax = r['box']
            boxes.extend(('smoke', xmin, ymin, xmax, ymax, r['score']))


    return fire_max_confidence, smoke_max_confidence, boxes


def main():
    image_dir = sys.argv[1]
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    with open(os.path.join(result_dir, result_file), 'w') as f:
        for image_path in glob.glob(os.path.join(image_dir, "*.*")):
            start = time.time()
            image = Image.open(image_path)
            img = cv2.imdecode(numpy.fromstring(image, numpy.uint8), cv2.IMREAD_UNCHANGED)

            fire_confidence, smoke_confidence, boxes = predict_image(img, default_conf_threshold, default_iou_threshold, default_image_size)

            end = time.time()

            print(
                f"{image.filename.split('/')[-1]},{end - start},{fire_confidence},{smoke_confidence},{image.width}x{image.height},{os.stat(image_path).st_size},{image.mode},{image.format}")

            save_image(boxes, image, image_path)
            f.write(f"{image.filename.split('/')[-1]},{end - start},{fire_confidence},{smoke_confidence},{image.width}x{image.height},{os.stat(image_path).st_size},{image.mode},{image.format}\n")



if __name__ == '__main__':
    main()

