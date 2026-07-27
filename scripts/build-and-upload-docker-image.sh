IMAGE_TAG=$1

docker buildx build --no-cache --platform linux/amd64 -t YOUR_REGISTRY/firescout-3.0-detection-api:$IMAGE_TAG --load .

docker push YOUR_REGISTRY/firescout-3.0-detection-api:$IMAGE_TAG