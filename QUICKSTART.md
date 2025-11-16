# DeepLeague Quick Start Guide

## 🚀 5-Minute Setup

### Step 1: Install Python 3.10+

**Check your Python version:**
```bash
python --version
```

If you need to install Python 3.10+:
- **Windows**: Download from [python.org](https://www.python.org/downloads/)
- **macOS**: `brew install python@3.11`
- **Linux**: `sudo apt install python3.11 python3.11-venv`

### Step 2: Clone Repository

```bash
git clone https://github.com/farzaa/DeepLeague.git
cd DeepLeague
```

### Step 3: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
# Install PyTorch (choose your platform)

# For NVIDIA GPU (CUDA 11.8):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For NVIDIA GPU (CUDA 12.1):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# For CPU only (slower):
pip install torch torchvision

# Install other dependencies
pip install -r requirements.txt
```

### Step 5: Launch the GUI

```bash
python app.py
```

Open your browser to: **http://localhost:7860**

---

## 🎯 First Detection

### Option 1: Test with Sample Image

1. Go to **📸 Image Detection** tab
2. Upload a League of Legends screenshot (1080p)
3. Click **🔍 Detect Champions**
4. See the results!

### Option 2: Analyze YouTube VOD

1. Go to **🌐 YouTube Analysis** tab
2. Paste a YouTube URL (e.g., LCS game VOD)
3. Set start/end times (e.g., 5:00 to 10:00)
4. Click **📥 Download & Analyze**
5. Watch the annotated video!

### Option 3: Command Line

```bash
# Download a sample VOD and analyze it
python detect_league.py youtube \
  -yt "https://youtube.com/watch?v=EXAMPLE" \
  -o output/ \
  -start 0:05:00 \
  -end 0:10:00
```

---

## 🎓 Training Your First Model

### Quick Training (Small Dataset)

```bash
# 1. Prepare your dataset in YOLO format
# dataset/
#   ├── train/images/ and train/labels/
#   └── val/images/ and val/labels/

# 2. Create data.yaml
python train_league.py --create-yaml \
  --data-dir ./dataset \
  --output data.yaml \
  --classes Ahri Yasuo Zed Lee_Sin

# 3. Train (quick test with 10 epochs)
python train_league.py \
  --data data.yaml \
  --model yolov8n.pt \
  --epochs 10 \
  --batch 8
```

Results will be in `runs/train/league_detector/`

---

## 🔧 Troubleshooting

### "No module named 'torch'"
```bash
pip install torch torchvision
```

### "CUDA out of memory"
```bash
# Use smaller batch size
python train_league.py --batch 4

# Or use CPU
python detect_league.py mp4 -i video.mp4 -d cpu
```

### "ffmpeg not found"
```bash
# Windows: Download from https://ffmpeg.org/download.html
# macOS:
brew install ffmpeg
# Linux:
sudo apt install ffmpeg
```

### GUI won't start
```bash
# Make sure port 7860 is free
# Or specify different port:
python app.py --server-port 8080
```

---

## 📚 Next Steps

1. **Read the full README** - [README.md](README.md)
2. **Understand safe usage** - [SAFE_USAGE.md](SAFE_USAGE.md)
3. **Prepare your dataset** - See [Dataset Guide](README.md#-training-your-own-model)
4. **Join the community** - [GitHub Discussions](https://github.com/farzaa/DeepLeague/discussions)

---

## 💡 Tips

- Start with **YOLOv8n** (fastest) for testing
- Use **YOLOv8s** for balanced performance
- Use **1080p videos** for best minimap extraction
- Lower confidence threshold (0.2-0.3) if missing detections
- Use GPU if available (10-20x faster)

---

## 🎮 Example Workflows

### Workflow 1: Analyze Pro Games
```bash
# Download LCS VOD
python detect_league.py youtube \
  -yt "https://youtube.com/watch?v=LCS_GAME" \
  -o lcs_analysis/ \
  -m yolov8s.pt

# Review the JSON data
cat lcs_analysis/game_data.json
```

### Workflow 2: Train Custom Model
```bash
# Convert old NPZ dataset
python utils/dataset_converter.py convert \
  --npz old_dataset.npz \
  --output dataset/ \
  --classes classes.txt

# Augment dataset
python utils/dataset_converter.py augment \
  --dataset dataset/ \
  --output dataset_augmented/ \
  --factor 3

# Train
python train_league.py \
  --data data.yaml \
  --epochs 100 \
  --batch 16
```

### Workflow 3: Batch Process VODs
```bash
#!/bin/bash
for vod in vods/*.mp4; do
    python detect_league.py mp4 \
        -i "$vod" \
        -o "output/$(basename $vod .mp4)/" \
        -m yolov8s.pt
done
```

---

## ❓ Need Help?

- **Documentation**: [Full README](README.md)
- **Issues**: [GitHub Issues](https://github.com/farzaa/DeepLeague/issues)
- **Discussions**: [GitHub Discussions](https://github.com/farzaa/DeepLeague/discussions)

**Happy Detecting! 🎮**
