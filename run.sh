#!/usr/bin/env bash
# AgentWeave launcher. Opens the studio at http://localhost:8017
cd "$(dirname "$0")"
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8017
