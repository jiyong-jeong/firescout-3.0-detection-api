#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"
cd "$PROJECT_ROOT"

PROJECT_NAME=$(basename "$PROJECT_ROOT")

if ! command -v pyarmor &> /dev/null; then
    exit 1
fi

PY_FILES=$(find . -name "*.py" -not -path "./dist/*" -not -path "./.venv/*" -not -path "./venv/*" -not -path "./__pycache__/*" -not -path "*/__pycache__/*")

if [ -z "$PY_FILES" ]; then
    exit 0
fi

BACKUP_DIR="../${PROJECT_NAME}_backup_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR"

find . -name "*.py" -not -path "./dist/*" -not -path "./.venv/*" -not -path "./venv/*" -not -path "./__pycache__/*" -not -path "*/__pycache__/*" | while read -r pyfile; do
    target_dir="$BACKUP_DIR/$(dirname "$pyfile")"
    mkdir -p "$target_dir"
    cp "$pyfile" "$BACKUP_DIR/$pyfile"
done

OBFUSCATED_DIR="dist_obfuscated"

if [ -d "$OBFUSCATED_DIR" ]; then
    rm -rf "$OBFUSCATED_DIR"
fi

for pyfile in $PY_FILES; do
    file_dir=$(dirname "$pyfile")
    output_dir="$OBFUSCATED_DIR/$file_dir"
    mkdir -p "$output_dir"

    if ! pyarmor gen -O "$output_dir" "$pyfile" > /dev/null 2>&1; then
        exit 1
    fi
done

for pyfile in $PY_FILES; do
    obfuscated_file="$OBFUSCATED_DIR/$pyfile"

    if [ -f "$obfuscated_file" ]; then
        rm "$pyfile"
        cp "$obfuscated_file" "$pyfile"
    fi
done

if [ -d "$OBFUSCATED_DIR/pyarmor_runtime_000000" ]; then
    cp -r "$OBFUSCATED_DIR/pyarmor_runtime_000000" ./
fi

rm -rf "$OBFUSCATED_DIR"
