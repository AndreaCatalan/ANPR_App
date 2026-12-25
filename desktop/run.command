#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/python desktop/app_gui.py
