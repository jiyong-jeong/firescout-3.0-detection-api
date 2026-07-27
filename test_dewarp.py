#!/usr/bin/env python3
"""
Test script for fisheye dewarping API endpoint
"""

import requests
import sys
from pathlib import Path


def test_dewarp_api(image_path: str, api_url: str = "http://localhost:8000"):
    """Test the dewarping API endpoint"""
    
    # Check if image exists
    if not Path(image_path).exists():
        print(f"Error: Image file not found: {image_path}")
        return 1
    
    # Test 1: Get quad view only
    print("Test 1: Getting quad view...")
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        data = {
            'view_width': 800,
            'view_height': 600,
            'horizontal_fov': 100,
            'vertical_fov': 80,
            'add_labels': True,
            'return_format': 'quad'
        }
        
        response = requests.post(f"{api_url}/dewarp", files=files, data=data)
        
        if response.status_code == 200:
            # Save the quad view image
            output_path = "test_quad_view.png"
            with open(output_path, 'wb') as out_file:
                out_file.write(response.content)
            print(f"✓ Quad view saved to: {output_path}")
        else:
            print(f"✗ Failed with status {response.status_code}: {response.text}")
            return 1
    
    # Test 2: Get all views as zip
    print("\nTest 2: Getting all views as zip...")
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        data = {
            'view_width': 800,
            'view_height': 600,
            'horizontal_fov': 100,
            'vertical_fov': 80,
            'add_labels': False,
            'return_format': 'all'
        }
        
        response = requests.post(f"{api_url}/dewarp", files=files, data=data)
        
        if response.status_code == 200:
            # Save the zip file
            output_path = "test_all_views.zip"
            with open(output_path, 'wb') as out_file:
                out_file.write(response.content)
            print(f"✓ All views saved to: {output_path}")
            
            # Extract and list contents
            import zipfile
            with zipfile.ZipFile(output_path, 'r') as zip_ref:
                print("  Zip contents:")
                for name in zip_ref.namelist():
                    info = zip_ref.getinfo(name)
                    print(f"    - {name} ({info.file_size / 1024:.1f} KB)")
        else:
            print(f"✗ Failed with status {response.status_code}: {response.text}")
            return 1
    
    print("\n✅ All tests passed!")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_dewarp.py <image_path> [api_url]")
        print("Example: python test_dewarp.py indoor-fire.jpg")
        print("         python test_dewarp.py indoor-fire.jpg http://localhost:8000")
        sys.exit(1)
    
    image_path = sys.argv[1]
    api_url = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000"
    
    sys.exit(test_dewarp_api(image_path, api_url))