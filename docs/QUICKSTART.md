# Quick Start Guide - DeepLeague 2025

Get up and running with DeepLeague 2025 in 5 minutes!

## Prerequisites

- Python 3.11+
- Node.js 20+
- NVIDIA GPU with 6GB+ VRAM (recommended)
- 16GB+ RAM
- Git

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/DeepLeague-2025.git
cd DeepLeague-2025
```

### 2. Run Setup Script

```bash
chmod +x scripts/setup.sh
./scripts/setup.sh
```

This will:
- Create Python virtual environment
- Install all dependencies
- Download YOLOv11 pretrained weights
- Setup Electron app
- Create necessary directories

## Running the Application

### Option 1: Using the Desktop App (Recommended)

**Terminal 1 - Start Python Backend:**
```bash
cd python-backend
source venv/bin/activate  # On Windows: venv\Scripts\activate
python -m api.server
```

**Terminal 2 - Start Electron App:**
```bash
cd electron-app
npm run dev
```

The app will open automatically at `http://localhost:5173`

### Option 2: Command Line Only

**Training a Model:**
```bash
cd python-backend
source venv/bin/activate

python << EOF
from training.trainer import DeepLeagueTrainer

trainer = DeepLeagueTrainer(model_type="yolov11x")
data_yaml = trainer.prepare_data_yaml(
    train_path="./datasets/processed/train",
    val_path="./datasets/processed/val",
)
results = trainer.train(data_yaml=data_yaml, epochs=100)
EOF
```

**Running Inference:**
```bash
python << EOF
from inference.detector import LeagueDetector

detector = LeagueDetector(
    model_path="./models/yolov11_best.pt",
    conf_threshold=0.45,
)
results = detector.detect_video(
    video_path="./your_video.mp4",
    output_path="./output",
    save_json=True,
)
EOF
```

## First Training Run

1. Open the app and go to **Dataset Manager**
2. Import your League of Legends VODs or use the sample dataset
3. Go to **Training** tab
4. Configure settings:
   - Model: YOLOv11m (good balance)
   - Epochs: 50 (for quick test)
   - Batch Size: 16 (auto-adjusts)
5. Click **Start Training**
6. Monitor progress in real-time

## First Inference Run

1. Go to **Inference** tab
2. Select your trained model
3. Upload a League VOD or enter YouTube URL
4. Configure detection threshold (0.45 recommended)
5. Click **Start Inference**
6. View results in the output directory

## What's Next?

- Read [TRAINING.md](./TRAINING.md) for detailed training guide
- Check [API.md](./API.md) for API documentation
- Explore the codebase and customize!

## Troubleshooting

**Python backend won't start:**
- Check Python version: `python3 --version`
- Verify virtual environment: `which python`
- Check dependencies: `pip list`

**Electron app won't start:**
- Check Node version: `node --version`
- Reinstall dependencies: `rm -rf node_modules && npm install`
- Check for port conflicts on 5173

**GPU not detected:**
- Verify NVIDIA drivers: `nvidia-smi`
- Check CUDA installation: `nvcc --version`
- Reinstall PyTorch with CUDA support

**Out of memory:**
- Reduce batch size
- Use smaller model (YOLOv11s or YOLOv11n)
- Close other GPU applications

## Getting Help

- GitHub Issues: [Report bugs](https://github.com/yourusername/DeepLeague-2025/issues)
- Discord: Join our community
- Documentation: Check the `docs/` folder

Happy detecting! 🎮🤖
