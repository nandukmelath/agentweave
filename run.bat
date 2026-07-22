@echo off
REM AgentWeave launcher (Windows). Starts the server and opens the studio.
cd /d "%~dp0"
echo Starting AgentWeave on http://localhost:8017 ...
start "" http://localhost:8017
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8017
pause
