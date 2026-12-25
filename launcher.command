#!/bin/bash
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "========================================="
echo " License Plate Detection System"
echo "========================================="
echo ""
echo "Starting application..."

export DYLD_LIBRARY_PATH="/opt/homebrew/opt/expat/lib:$DYLD_LIBRARY_PATH"
/opt/homebrew/bin/python3.13 license_plate_app.py

echo ""
echo "Application closed."