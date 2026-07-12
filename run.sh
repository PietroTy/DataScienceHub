#!/bin/bash
cd "$(dirname "$0")"

# Remove existing broken venvs just in case or use a fresh one
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

source .venv/bin/activate
pip install -r requirements.txt > /dev/null 2>&1

python3 -m streamlit run app.py
