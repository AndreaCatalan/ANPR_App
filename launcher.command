#!/bin/bash
set -e
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
    if ! command -v python3.13 >/dev/null; then
        export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
    fi
    if ! python3.13 -c 'import tkinter' 2>/dev/null; then
        echo "Install Python and Tk in Terminal with brew install python@3.13 python-tk@3.13"
        exit 1
    fi
    python3.13 -m venv .venv
fi

if ! cmp -s requirements.txt .venv/installed-requirements.txt; then
    echo "Installing ANPR dependencies. Keep this window open."
    .venv/bin/python -m pip install -r requirements.txt
    cp requirements.txt .venv/installed-requirements.txt
fi
exec .venv/bin/python license_plate_app.py
