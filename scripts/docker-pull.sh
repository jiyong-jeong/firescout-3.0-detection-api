IMAGE_TAG=$1

docker pull YOUR_REGISTRY/firescout-3.0-detection-api:$IMAGE_TAG
docker image tag YOUR_REGISTRY/firescout-3.0-detection-api:$IMAGE_TAG firescout-3.0-detection-api:latest