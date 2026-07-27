#!/usr/bin/env python3
"""
모델 파일 확인 스크립트
"""
import os
from pathlib import Path

def check_model_files():
    print("=== Model Files Check ===\n")
    
    # 1. 암호화된 파일 확인
    print("1. Encrypted files in ./model/:")
    model_dir = Path("../model")
    if model_dir.exists():
        encrypted_files = list(model_dir.glob("*.encrypted"))
        for f in encrypted_files:
            print(f"   {f.name} ({f.stat().st_size / 1024 / 1024:.1f} MB)")
            # 복호화 후 예상되는 파일명
            decrypted_name = f.stem
            print(f"     -> Will decrypt to: {decrypted_name}")
    else:
        print("   ERROR: ./model directory not found!")
    
    # 2. .env 파일 확인
    print("\n2. Environment file (.env):")
    env_file = Path("../.env")
    if env_file.exists():
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    if 'PATH' in line:
                        print(f"   {line}")
    else:
        print(".env file not found")
    
    # 3. 필요한 파일 확인
    print("\n3. Required files for anonymization:")
    required_files = {
        'coco.onnx.encrypted': 'Person Detection Model',
        'plate.onnx.encrypted': 'Car Plate Detection Model'
    }
    
    for filename, description in required_files.items():
        filepath = model_dir / filename
        if filepath.exists():
            print(f"   ✅ {filename} - {description}")
        else:
            print(f"   ❌ {filename} - {description} (MISSING!)")
    
    # 4. 추가 모델 파일
    print("\n4. Additional model files:")
    additional_files = {
        'best.onnx.encrypted': 'Fire/Smoke detection model',
    }
    
    for filename, description in additional_files.items():
        filepath = model_dir / filename
        if filepath.exists():
            print(f"   ✅ {filename} - {description}")
        else:
            print(f"   ⚠️  {filename} - {description} (optional)")

if __name__ == "__main__":
    check_model_files()