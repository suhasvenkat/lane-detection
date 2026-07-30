#!/bin/bash
# Starts backend + frontend in parallel. Run from project root.

echo "[1/2] Starting FastAPI backend on http://localhost:8000"
(cd backend && conda run -n mask uvicorn app.main:app --reload --host 0.0.0.0 --port 8000) &
BACKEND_PID=$!

echo "[2/2] Starting React frontend on http://localhost:5173"
(cd frontend && npm run dev) &
FRONTEND_PID=$!

echo ""
echo "Backend PID: $BACKEND_PID | Frontend PID: $FRONTEND_PID"
echo "Press Ctrl+C to stop both"

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" SIGINT SIGTERM
wait
