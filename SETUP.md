# DeepLeague Setup Guide

Updated setup instructions for DeepLeague with modern dependencies and fixed issues.

## Prerequisites

- Python 3.7-3.10 (recommended: Python 3.8 or 3.9)
- Git
- 8GB+ RAM recommended
- GPU with CUDA support (optional but recommended for training)

## Quick Start Installation

### 1. Clone the Repository

```bash
git clone https://github.com/farzaa/DeepLeague.git
cd DeepLeague
```

### 2. Create Virtual Environment

**Using venv (recommended):**
```bash
python -m venv deepleague_env
source deepleague_env/bin/activate  # On Windows: deepleague_env\Scripts\activate
```

**Using conda:**
```bash
conda create -n DeepLeague python=3.9
conda activate DeepLeague
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Model Weights

Navigate to the YAD2K directory and download the required model files:

```bash
cd YAD2K

# Download YOLO base weights
wget https://s3-us-west-2.amazonaws.com/mood1995/deep_league/yolo.weights

# Download YOLO config
wget https://s3-us-west-2.amazonaws.com/mood1995/deep_league/yolo.cfg

# Download trained DeepLeague weights
wget https://s3-us-west-2.amazonaws.com/mood1995/deep_league/trained_stage_3_best.h5

# Convert YOLO weights to Keras format
python yad2k.py yolo.cfg yolo.weights model_data/yolo.h5
```

## Testing the Bot

### Using the Launcher (Easiest)

We've created a simple launcher script for easy testing:

```bash
cd YAD2K

# Interactive mode - follow the prompts
python launcher.py

# Or use command-line mode:

# Test with YouTube video (1080p required!)
python launcher.py youtube "https://www.youtube.com/watch?v=VIDEO_ID" -s 0:00:30 -e 0:01:00

# Test with local MP4 file
python launcher.py mp4 /path/to/video.mp4

# Test with folder of images
python launcher.py images /path/to/images/

# Check if all required files are present
python launcher.py check
```

### Manual Testing

#### Test with YouTube VOD

```bash
python test_deep_league.py -out output youtube \
  -yt "https://www.youtube.com/watch?v=VIDEO_ID" \
  -yt_path ./output \
  -start 0:00:30 \
  -end 0:01:00
```

#### Test with Local MP4

```bash
python test_deep_league.py -out output mp4 \
  -mp4 /path/to/your/video.mp4
```

#### Test with Images Folder

```bash
python test_deep_league.py -out output images \
  -images /path/to/images/
```

## Training the Model

### 1. Download the Dataset

Download the DeepLeague dataset from [Archive.org](https://archive.org/compress/DeepLeague100K):

```bash
# Using wget (recommended for resumable downloads)
wget https://archive.org/compress/DeepLeague100K -O DeepLeague100K.zip

# Extract the dataset
unzip DeepLeague100K.zip -d ~/DeepLeague_data/
```

### 2. Set Data Path

You can set the data path using an environment variable:

```bash
export DEEPLEAGUE_DATA_PATH=~/DeepLeague_data
```

Or edit the `config.py` file to set your custom path.

### 3. Run Training

```bash
cd YAD2K
python retrain_yolo.py
```

**Training Parameters (in `config.py`):**
- `BATCH_SIZE_1`: Initial batch size (default: 32)
- `BATCH_SIZE_2`: Fine-tuning batch size (default: 8)
- `EPOCHS_1`: Initial training epochs (default: 5)
- `EPOCHS_2`: Stage 2 epochs (default: 30)
- `EPOCHS_3`: Stage 3 epochs (default: 30)

**Debug Mode:** For quick testing, set the `DEBUG` environment variable:
```bash
export DEEPLEAGUE_DEBUG=true
python retrain_yolo.py
```

## Configuration

All configuration is centralized in `YAD2K/config.py`. Key settings:

```python
# Data paths
DATA_ROOT = os.environ.get('DEEPLEAGUE_DATA_PATH', '~/DeepLeague_data')

# Detection thresholds
SCORE_THRESHOLD = 0.3
IOU_THRESHOLD = 0.5

# Video processing
VIDEO_FPS_SAMPLE_RATE = 1  # Sample 1 frame per second
```

## Troubleshooting

### ImportError: No module named 'keras'

**Solution:** This has been fixed. Make sure you've pulled the latest changes and reinstalled dependencies:
```bash
git pull origin main
pip install -r requirements.txt
```

### YouTube Download Fails

**Solution:** We've updated to use `yt-dlp` instead of the deprecated `youtube-dl`:
```bash
pip install yt-dlp
```

### Model Files Not Found

**Solution:** Download the model weights as described in step 4 of Quick Start.

### CUDA Out of Memory

**Solution:** Reduce batch sizes in `config.py` or use CPU mode by setting:
```bash
export CUDA_VISIBLE_DEVICES=""
```

### Video Not 1080p

**Solution:** DeepLeague is trained on 1080p videos. Make sure your input video is 1920x1080 resolution.

## What's New

### Recent Fixes

1. ✅ **Updated Keras imports** - Now using `tensorflow.keras` for compatibility with TensorFlow 2.x
2. ✅ **Fixed hardcoded paths** - Data paths now configurable via environment variables
3. ✅ **Replaced youtube-dl** - Now using modern `yt-dlp` library
4. ✅ **Added launcher script** - Easy-to-use interface for testing
5. ✅ **Created config.py** - Centralized configuration management
6. ✅ **Added yolo_anchors.txt** - No longer missing
7. ✅ **Updated requirements.txt** - Modern dependency versions

## Project Structure

```
DeepLeague/
├── YAD2K/
│   ├── launcher.py           # Easy testing interface (NEW!)
│   ├── config.py             # Configuration file (NEW!)
│   ├── test_deep_league.py   # Main testing script
│   ├── retrain_yolo.py       # Training script
│   ├── model_data/
│   │   ├── yolo_anchors.txt  # YOLO anchor boxes
│   │   ├── league_classes.txt # Champion classes
│   │   └── yolo.h5           # Base YOLO weights
│   ├── output/               # Output predictions
│   └── font/                 # Fonts for visualization
├── Data Scripts/             # Dataset creation utilities
└── requirements.txt          # Python dependencies (UPDATED!)
```

## Advanced Usage

### Custom Champion Detection

To detect only specific champions in a game:

```bash
python test_deep_league.py -out output \
  -champs "Ahri Ezreal LeeSin Thresh Caitlyn" \
  youtube -yt "URL" -start 0:00:30 -end 0:01:00
```

### Adjusting Detection Thresholds

Modify the score and IOU thresholds in your command:

```bash
python test_deep_league.py \
  -s 0.5 \            # Score threshold (default: 0.3)
  -iou 0.6 \          # IOU threshold (default: 0.5)
  -out output youtube -yt "URL" ...
```

## Security

DeepLeague includes comprehensive security measures:

- All dependencies updated to versions without known CVEs
- Input validation for all user-provided data
- Secure subprocess usage (no shell injection vulnerabilities)
- Path sanitization to prevent directory traversal
- Proper error handling throughout

For detailed security information, see [SECURITY.md](SECURITY.md).

### Security Best Practices

1. **Always use a virtual environment**:
   ```bash
   python -m venv deepleague_env
   source deepleague_env/bin/activate
   ```

2. **Keep dependencies updated**:
   ```bash
   pip install --upgrade -r requirements.txt
   ```

3. **Scan for vulnerabilities regularly**:
   ```bash
   pip install pip-audit
   pip-audit
   ```

4. **Set custom data paths via environment variables**:
   ```bash
   export DEEPLEAGUE_DATA_PATH=/secure/path/to/data
   ```

5. **Don't run as root/administrator**

## Support

- Original blog post: [Medium article](https://medium.com/p/d275fd17c4e0/)
- Issues: Report on [GitHub Issues](https://github.com/farzaa/DeepLeague/issues)
- Security: See [SECURITY.md](SECURITY.md) for reporting vulnerabilities
- Twitter: [@FarzaTV](https://twitter.com/FarzaTV)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

DeepLeague builds upon [YAD2K](https://github.com/allanzelener/YAD2K) which is also MIT licensed.

For third-party licenses and acknowledgments, see:
- [LICENSE](LICENSE) - Main project license
- [NOTICE](NOTICE) - Third-party notices and attributions
- [CONTRIBUTORS.md](CONTRIBUTORS.md) - Project contributors

## Acknowledgments

- Built upon [YAD2K](https://github.com/allanzelener/YAD2K)
- Uses YOLO_v2 architecture
- Dataset available on [Archive.org](https://archive.org/compress/DeepLeague100K)
