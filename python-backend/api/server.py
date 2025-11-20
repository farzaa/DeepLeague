"""FastAPI server for DeepLeague 2025"""

import os
import sys
import asyncio
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from pathlib import Path
import yaml
import torch
import platform
from datetime import datetime
import json

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.yolov11 import YOLOv11Model
from training.trainer import DeepLeagueTrainer
from inference.detector import LeagueDetector

# Initialize FastAPI app
app = FastAPI(
    title="DeepLeague 2025 API",
    description="Next-generation League of Legends AI powered by YOLOv11",
    version="2.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins in development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
active_jobs: Dict[str, Dict[str, Any]] = {}
websocket_connections: List[WebSocket] = []
config = {}


# Pydantic models
class TrainingRequest(BaseModel):
    model_type: str = "yolov11x"
    dataset_path: str
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.001
    image_size: int = 1280
    use_wandb: bool = False


class InferenceRequest(BaseModel):
    model_path: str
    source_path: str
    source_type: str = "video"  # video, image, youtube
    conf_threshold: float = 0.45
    iou_threshold: float = 0.45
    save_frames: bool = False
    save_json: bool = True


class SystemInfoResponse(BaseModel):
    platform: str
    arch: str
    cpu_count: int
    memory_total: int
    memory_available: int
    gpu_available: bool
    gpu_name: Optional[str] = None
    gpu_memory: Optional[int] = None
    cuda_version: Optional[str] = None
    pytorch_version: str
    backend_status: str = "online"


# Load configuration
def load_config():
    global config
    config_path = Path(__file__).parent.parent.parent / "shared" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}


# Startup event
@app.on_event("startup")
async def startup_event():
    print("\n" + "=" * 60)
    print("DeepLeague 2025 Backend Starting...")
    print("=" * 60)
    load_config()
    print("✓ Configuration loaded")
    print(f"✓ PyTorch version: {torch.__version__}")
    print(f"✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"✓ CUDA version: {torch.version.cuda}")
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60 + "\n")


# Root endpoint
@app.get("/")
async def root():
    return {
        "name": "DeepLeague 2025 API",
        "version": "2.0.0",
        "status": "online",
        "timestamp": datetime.now().isoformat(),
    }


# System info endpoint
@app.get("/api/v1/system/info", response_model=SystemInfoResponse)
async def get_system_info():
    """Get system information including GPU status"""
    import psutil

    # Get GPU info
    gpu_available = torch.cuda.is_available()
    gpu_name = None
    gpu_memory = None
    cuda_version = None

    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory // (1024**3)  # GB
        cuda_version = torch.version.cuda

    return SystemInfoResponse(
        platform=platform.system(),
        arch=platform.machine(),
        cpu_count=psutil.cpu_count(),
        memory_total=psutil.virtual_memory().total // (1024**3),  # GB
        memory_available=psutil.virtual_memory().available // (1024**3),  # GB
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_memory=gpu_memory,
        cuda_version=cuda_version,
        pytorch_version=torch.__version__,
        backend_status="online",
    )


# Model endpoints
@app.get("/api/v1/models")
async def list_models():
    """List all available models"""
    models_dir = Path(config.get("paths", {}).get("models", "./models"))
    models = []

    if models_dir.exists():
        for model_file in models_dir.glob("*.pt"):
            models.append(
                {
                    "id": model_file.stem,
                    "name": model_file.stem,
                    "path": str(model_file),
                    "size": model_file.stat().st_size,
                    "modified": datetime.fromtimestamp(
                        model_file.stat().st_mtime
                    ).isoformat(),
                }
            )

    return {"models": models, "count": len(models)}


@app.get("/api/v1/models/{model_id}")
async def get_model_info(model_id: str):
    """Get information about a specific model"""
    models_dir = Path(config.get("paths", {}).get("models", "./models"))
    model_path = models_dir / f"{model_id}.pt"

    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    return {
        "id": model_id,
        "name": model_id,
        "path": str(model_path),
        "size": model_path.stat().st_size,
        "modified": datetime.fromtimestamp(model_path.stat().st_mtime).isoformat(),
    }


# Training endpoints
@app.post("/api/v1/train")
async def start_training(request: TrainingRequest):
    """Start a new training job"""
    job_id = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Create trainer
    trainer = DeepLeagueTrainer(
        model_type=request.model_type,
        config_path="../shared/config.yaml",
    )

    # Store job info
    active_jobs[job_id] = {
        "id": job_id,
        "type": "training",
        "status": "pending",
        "progress": 0,
        "trainer": trainer,
        "request": request.dict(),
        "created_at": datetime.now().isoformat(),
    }

    # Start training in background
    # In production, this would use a task queue like Celery
    # For now, we'll just return the job ID
    return {
        "job_id": job_id,
        "status": "pending",
        "message": "Training job created. Use WebSocket to monitor progress.",
    }


@app.get("/api/v1/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Get status of a training/inference job"""
    if job_id not in active_jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    job = active_jobs[job_id]
    return {
        "id": job["id"],
        "type": job["type"],
        "status": job["status"],
        "progress": job["progress"],
        "created_at": job["created_at"],
    }


# Inference endpoints
@app.post("/api/v1/inference")
async def start_inference(request: InferenceRequest):
    """Start an inference job"""
    job_id = f"infer_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Validate model exists
    if not Path(request.model_path).exists():
        raise HTTPException(status_code=404, detail="Model not found")

    # Validate source exists
    if not Path(request.source_path).exists():
        raise HTTPException(status_code=404, detail="Source file not found")

    # Create detector
    detector = LeagueDetector(
        model_path=request.model_path,
        conf_threshold=request.conf_threshold,
        iou_threshold=request.iou_threshold,
    )

    # Store job info
    active_jobs[job_id] = {
        "id": job_id,
        "type": "inference",
        "status": "pending",
        "progress": 0,
        "detector": detector,
        "request": request.dict(),
        "created_at": datetime.now().isoformat(),
    }

    return {
        "job_id": job_id,
        "status": "pending",
        "message": "Inference job created. Use WebSocket to monitor progress.",
    }


# Dataset endpoints
@app.get("/api/v1/datasets")
async def list_datasets():
    """List all available datasets"""
    datasets_dir = Path(config.get("paths", {}).get("datasets", "./datasets"))
    datasets = []

    if datasets_dir.exists():
        for dataset_dir in datasets_dir.iterdir():
            if dataset_dir.is_dir():
                datasets.append(
                    {
                        "id": dataset_dir.name,
                        "name": dataset_dir.name,
                        "path": str(dataset_dir),
                    }
                )

    return {"datasets": datasets, "count": len(datasets)}


# WebSocket for real-time updates
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time job updates"""
    await websocket.accept()
    websocket_connections.append(websocket)

    try:
        while True:
            # Keep connection alive and send periodic updates
            data = await websocket.receive_text()

            # Echo back for now
            await websocket.send_json(
                {
                    "type": "ping",
                    "timestamp": datetime.now().isoformat(),
                }
            )
    except WebSocketDisconnect:
        websocket_connections.remove(websocket)


# WebSocket for training progress
@app.websocket("/ws/training/{job_id}")
async def training_websocket(websocket: WebSocket, job_id: str):
    """WebSocket endpoint for training progress updates"""
    await websocket.accept()

    if job_id not in active_jobs:
        await websocket.send_json({"error": "Job not found"})
        await websocket.close()
        return

    try:
        while True:
            job = active_jobs[job_id]

            # Send progress update
            await websocket.send_json(
                {
                    "job_id": job_id,
                    "status": job["status"],
                    "progress": job["progress"],
                    "timestamp": datetime.now().isoformat(),
                }
            )

            # Check if job is complete
            if job["status"] in ["completed", "failed"]:
                break

            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass


# Health check
@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


# Run server
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
