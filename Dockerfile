# Builder 이미지
FROM python:3.11-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 필요한 시스템 라이브러리 설치 (ONNX Runtime 의존성 포함)
RUN apt-get update && apt-get install -y --no-install-recommends \
  libglib2.0-0 \
  libgomp1 \
  libgl1 \
  libgthread-2.0-0 \
  libsm6 \
  libxext6 \
  libxrender-dev \
  libgomp1 \
  ffmpeg \
  libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/* /var/cache/apt/*

# pyarmor 설치 (난독화용)
RUN pip install --no-cache-dir pyarmor==9.1.7

WORKDIR /app

COPY main.py .
COPY model ./model
COPY requirements.txt .
COPY src ./src
# COPY encrypt.py .
COPY .env .
COPY credentials.bin .

# 난독화 스크립트 복사 및 실행
COPY obfuscate_python.sh .
RUN chmod +x obfuscate_python.sh && \
  yes | ./obfuscate_python.sh

# 런타임 이미지
FROM python:3.11-slim

ARG IMAGE_TAG=unknown
ENV IMAGE_TAG=${IMAGE_TAG}
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV JSON_AS_ASCII=False

# 필요한 시스템 라이브러리 설치 (ONNX Runtime 의존성 포함)
RUN apt-get update && apt-get install -y --no-install-recommends \
  libglib2.0-0 \
  libgomp1 \
  libgl1 \
  libgthread-2.0-0 \
  libsm6 \
  libxext6 \
  libxrender-dev \
  libgomp1 \
  ffmpeg \
  libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/* /var/cache/apt/*

# 제한된 사용자 생성
RUN useradd -m -s /bin/false appuser

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu

COPY --from=builder /app/main.py .
COPY --from=builder /app/model ./model
COPY --from=builder /app/src ./src
# COPY --from=builder /app/encrypt.py .
COPY --from=builder /app/.env .
COPY --from=builder /app/credentials.bin .
# 난독화된 파일 실행을 위한 PyArmor 런타임
COPY --from=builder /app/pyarmor_runtime_000000 ./pyarmor_runtime_000000

# uploads 디렉토리 생성 및 권한 설정 (명령어 제거 전에 수행)
RUN mkdir -p uploads && \
    chown -R appuser:appuser /app

# 보안을 위한 위험한 명령어들 제거 
# 중요: sh와 dash는 NVIDIA entrypoint 실행에 필요하므로 유지
RUN rm -f /bin/bash /usr/bin/bash && \
    rm -f /bin/dash /usr/bin/dash && \
    rm -f /bin/sh /usr/bin/sh && \
    rm -f /bin/cp /bin/cat /bin/ls /bin/mv && \
    rm -f /usr/bin/cp /usr/bin/cat /usr/bin/ls /usr/bin/mv && \
    rm -f /bin/mkdir /usr/bin/mkdir && \
    rm -f /bin/touch /usr/bin/touch && \
    rm -f /bin/curl /usr/bin/curl && \
    rm -f /bin/wget /usr/bin/wget && \
    rm -f /bin/find /usr/bin/find && \
    rm -f /bin/xargs /usr/bin/xargs && \
    rm -f /bin/chmod /bin/chown /usr/bin/chmod /usr/bin/chown && \
    rm -f /usr/bin/gcc /usr/bin/g++ /usr/bin/make && \
    rm -f /usr/bin/perl /usr/bin/awk && \
    rm -f /bin/tar /usr/bin/tar && \
    rm -f /bin/dd /usr/bin/dd && \
    rm -f /bin/rm /usr/bin/rm

EXPOSE 9999

# 제한된 사용자로 실행
USER appuser

CMD ["python", "main.py"]