#!/bin/bash

echo "=== Testing image upload with curl ==="

# Create a test image if it doesn't exist
if [ ! -f "test.jpg" ]; then
    echo "Creating a test image..."
    # Create a simple 100x100 red square using ImageMagick (if available)
    if command -v convert &> /dev/null; then
        convert -size 100x100 xc:red test.jpg
        echo "Created test.jpg using ImageMagick"
    else
        echo "Please provide a test.jpg file"
        exit 1
    fi
fi

echo -e "\n1. Testing /inference endpoint:"
curl -X POST http://localhost:9999/inference \
  -F "file=@test.jpg" \
  -s | jq .

echo -e "\n2. Testing /process endpoint:"
curl -X POST http://localhost:9999/process \
  -F "file=@test.jpg" \
  -F "camera_uuid=test-camera" \
  -F "send_to_cloud=false" \
  -s | jq .

echo -e "\n3. Checking file info:"
file test.jpg
ls -la test.jpg

echo -e "\n4. Checking file header:"
xxd -l 16 test.jpg