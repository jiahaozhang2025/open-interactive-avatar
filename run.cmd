@echo off
if not exist config.json copy /Y config.example.json config.json >nul 2>&1
python -m pip install -r requirements.txt
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
