@echo off
cd /d "%~dp0service"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
pip install -q -r requirements.txt
if not exist sample.mp4 python make_sample.py
if "%SOURCE%"=="" set SOURCE=sample.mp4
uvicorn main:app --host 0.0.0.0 --port 8000
