#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python=.venv311/bin/python
if [ ! -x "$python" ]; then python=.venv/bin/python; fi
exec "$python" desktop/app_gui.py
