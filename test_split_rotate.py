#!/usr/bin/env python3
"""
Test script for split-rotate API endpoint
"""

import requests
import sys
from pathlib import Path


def test_split_rotate_api(image_path: str, api_url: str = "http://localhost:8000"):
    """Test the split-rotate API endpoint"""
    
    # Check if image exists
    if not Path(image_path).exists():
        print(f"Error: Image file not found: {image_path}")
        return 1
    
    print(f"Testing with image: {image_path}")
    print(f"API URL: {api_url}")
    print("-" * 50)
    
    # Test 1: Basic split and rotate (PNG)
    print("\nTest 1: Basic split and rotate (PNG format)")
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        data = {
            'output_format': 'png',
            'return_comparison': False
        }
        
        response = requests.post(f"{api_url}/split-rotate", files=files, data=data)
        
        if response.status_code == 200:
            # Save the result
            output_path = "test_split_rotated.png"
            with open(output_path, 'wb') as out_file:
                out_file.write(response.content)
            
            # Print headers
            print(f"✓ Success! Image saved to: {output_path}")
            print(f"  Processing time: {response.headers.get('X-Processing-Time-Ms', 'N/A')} ms")
            print(f"  Original size: {response.headers.get('X-Original-Size', 'N/A')}")
            print(f"  Split point: {response.headers.get('X-Split-Point', 'N/A')} px")
        else:
            print(f"✗ Failed with status {response.status_code}: {response.text}")
            return 1
    
    # Test 2: JPEG format output
    print("\nTest 2: Split and rotate with JPEG output")
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        data = {
            'output_format': 'jpg',
            'return_comparison': False
        }
        
        response = requests.post(f"{api_url}/split-rotate", files=files, data=data)
        
        if response.status_code == 200:
            output_path = "test_split_rotated.jpg"
            with open(output_path, 'wb') as out_file:
                out_file.write(response.content)
            print(f"✓ Success! JPEG saved to: {output_path}")
            print(f"  File size: {len(response.content) / 1024:.1f} KB")
        else:
            print(f"✗ Failed with status {response.status_code}: {response.text}")
            return 1
    
    # Test 3: With comparison image
    print("\nTest 3: Split and rotate with comparison view")
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        data = {
            'output_format': 'png',
            'return_comparison': True
        }
        
        response = requests.post(f"{api_url}/split-rotate", files=files, data=data)
        
        if response.status_code == 200:
            output_path = "test_comparison.png"
            with open(output_path, 'wb') as out_file:
                out_file.write(response.content)
            print(f"✓ Success! Comparison saved to: {output_path}")
            print(f"  File size: {len(response.content) / 1024:.1f} KB")
        else:
            print(f"✗ Failed with status {response.status_code}: {response.text}")
            return 1
    
    print("\n" + "=" * 50)
    print("✅ All tests passed!")
    print("Generated files:")
    print("  - test_split_rotated.png : Basic split & rotate result")
    print("  - test_split_rotated.jpg : JPEG format result")
    print("  - test_comparison.png    : Side-by-side comparison")
    print("=" * 50)
    
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_split_rotate.py <image_path> [api_url]")
        print("Example: python test_split_rotate.py indoor-fire.jpg")
        print("         python test_split_rotate.py indoor-fire.jpg http://localhost:9999")
        sys.exit(1)
    
    image_path = sys.argv[1]
    api_url = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:9999"
    
    sys.exit(test_split_rotate_api(image_path, api_url))