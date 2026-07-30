from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import inference, metrics, health

app = FastAPI(title="Lane Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api")
app.include_router(inference.router, prefix="/api")
app.include_router(metrics.router, prefix="/api")
