# API Documentation - DeepLeague 2025

FastAPI REST API documentation for the Python backend.

## Base URL

```
http://localhost:8000
```

## Endpoints

### System

#### GET /api/v1/system/info

Get system information including GPU status.

**Response:**
```json
{
  "platform": "Linux",
  "arch": "x86_64",
  "cpu_count": 16,
  "memory_total": 64,
  "memory_available": 32,
  "gpu_available": true,
  "gpu_name": "NVIDIA RTX 4090",
  "gpu_memory": 24,
  "cuda_version": "12.4",
  "pytorch_version": "2.5.0",
  "backend_status": "online"
}
```

### Models

#### GET /api/v1/models

List all available models.

**Response:**
```json
{
  "models": [
    {
      "id": "yolov11x_league",
      "name": "yolov11x_league",
      "path": "/path/to/model.pt",
      "size": 114857472,
      "modified": "2025-01-15T10:30:00"
    }
  ],
  "count": 1
}
```

#### GET /api/v1/models/{model_id}

Get information about a specific model.

**Parameters:**
- `model_id` (path): Model identifier

**Response:**
```json
{
  "id": "yolov11x_league",
  "name": "yolov11x_league",
  "path": "/path/to/model.pt",
  "size": 114857472,
  "modified": "2025-01-15T10:30:00"
}
```

### Training

#### POST /api/v1/train

Start a new training job.

**Request Body:**
```json
{
  "model_type": "yolov11x",
  "dataset_path": "/path/to/dataset",
  "epochs": 100,
  "batch_size": 16,
  "learning_rate": 0.001,
  "image_size": 1280,
  "use_wandb": false
}
```

**Response:**
```json
{
  "job_id": "train_20250115_103000",
  "status": "pending",
  "message": "Training job created. Use WebSocket to monitor progress."
}
```

### Inference

#### POST /api/v1/inference

Start an inference job.

**Request Body:**
```json
{
  "model_path": "/path/to/model.pt",
  "source_path": "/path/to/video.mp4",
  "source_type": "video",
  "conf_threshold": 0.45,
  "iou_threshold": 0.45,
  "save_frames": false,
  "save_json": true
}
```

**Response:**
```json
{
  "job_id": "infer_20250115_103000",
  "status": "pending",
  "message": "Inference job created."
}
```

### Jobs

#### GET /api/v1/jobs/{job_id}

Get status of a training or inference job.

**Parameters:**
- `job_id` (path): Job identifier

**Response:**
```json
{
  "id": "train_20250115_103000",
  "type": "training",
  "status": "running",
  "progress": 47,
  "created_at": "2025-01-15T10:30:00"
}
```

### Datasets

#### GET /api/v1/datasets

List all available datasets.

**Response:**
```json
{
  "datasets": [
    {
      "id": "league_100k",
      "name": "league_100k",
      "path": "/path/to/dataset"
    }
  ],
  "count": 1
}
```

## WebSocket

### ws://localhost:8000/ws

General WebSocket endpoint for real-time updates.

**Client -> Server:**
```json
{
  "type": "ping"
}
```

**Server -> Client:**
```json
{
  "type": "ping",
  "timestamp": "2025-01-15T10:30:00"
}
```

### ws://localhost:8000/ws/training/{job_id}

WebSocket endpoint for training progress updates.

**Server -> Client:**
```json
{
  "job_id": "train_20250115_103000",
  "status": "running",
  "progress": 47,
  "epoch": 47,
  "total_epochs": 100,
  "train_loss": 0.0234,
  "val_loss": 0.0312,
  "map50": 0.847,
  "timestamp": "2025-01-15T10:30:00"
}
```

## Python Client Example

```python
import requests
import json

# Base URL
BASE_URL = "http://localhost:8000"

# Get system info
response = requests.get(f"{BASE_URL}/api/v1/system/info")
system_info = response.json()
print(f"GPU: {system_info['gpu_name']}")

# List models
response = requests.get(f"{BASE_URL}/api/v1/models")
models = response.json()
print(f"Available models: {len(models['models'])}")

# Start training
training_request = {
    "model_type": "yolov11x",
    "dataset_path": "./datasets/processed",
    "epochs": 100,
    "batch_size": 16,
}

response = requests.post(
    f"{BASE_URL}/api/v1/train",
    json=training_request
)
job = response.json()
print(f"Training job started: {job['job_id']}")

# Check job status
response = requests.get(f"{BASE_URL}/api/v1/jobs/{job['job_id']}")
status = response.json()
print(f"Status: {status['status']}")
```

## WebSocket Client Example

```python
import asyncio
import websockets
import json

async def monitor_training(job_id):
    uri = f"ws://localhost:8000/ws/training/{job_id}"

    async with websockets.connect(uri) as websocket:
        while True:
            message = await websocket.recv()
            data = json.loads(message)

            print(f"Epoch {data['epoch']}/{data['total_epochs']}")
            print(f"Loss: {data['train_loss']:.4f}")
            print(f"mAP: {data['map50']:.4f}")

            if data['status'] in ['completed', 'failed']:
                break

# Run
asyncio.run(monitor_training("train_20250115_103000"))
```

## Error Responses

All endpoints return standard error responses:

```json
{
  "detail": "Error message here"
}
```

Common HTTP status codes:
- `200`: Success
- `404`: Resource not found
- `422`: Validation error
- `500`: Internal server error
