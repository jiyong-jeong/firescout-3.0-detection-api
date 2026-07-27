from locust import HttpUser, task, between
from src.logger import logger

class YoloLoadTest(HttpUser):
    wait_time = between(1, 3)  # 요청 간 대기 시간 (1~3초)

    @task
    def send_image_to_yolo(self):
        # 테스트용 이미지 경로
        image_path = "locust.jpg"  # 실제 이미지 경로로 변경

        # 이미지 데이터를 읽어 multipart/form-data 형식으로 준비
        with open(image_path, "rb") as img_file:
            image_data = img_file.read()

        files = {
            "file": ("image.jpg", image_data, "image/jpeg")
        }

        # YOLO 서버로 POST 요청 전송
        response = self.client.post(
            # "http://192.168.2.233:9999/inference",  # YOLO 서버 엔드포인트 반영
            "http://localhost:9999/inference",  # YOLO 서버 엔드포인트 반영
            files=files
        )

        # 응답 상태 확인
        if response.status_code != 200:
            logger.error(f"Request Failed: {response.status_code}, {response.text}")
