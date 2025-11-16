# DeepLeague - League of Legends Minimap Computer Vision

**Deep learning and computer vision for League of Legends minimap analysis + 100,000+ labeled images dataset for esports AI research.**

![DeepLeague in Action](https://media.giphy.com/media/3ohc0PVVsgt578uBkA/giphy.gif)

---

## ⚠️ IMPORTANT DISCLAIMERS

### Educational & Research Use Only

**This project is provided strictly for educational and research purposes.**

- This software is intended for learning about computer vision, deep learning, and AI in esports
- Users are responsible for ensuring their use complies with all applicable laws and terms of service
- The authors make no warranties regarding the software's accuracy, reliability, or suitability for any purpose

### Not Affiliated with Riot Games

**League of Legends™ and all associated properties are trademarks of Riot Games, Inc.**

- This project is NOT endorsed by, affiliated with, maintained, authorized, or sponsored by Riot Games, Inc.
- This is an independent research project for educational purposes
- All game content, images, and trademarks remain property of Riot Games, Inc.

### Legal Protection & Licensing

This project is licensed under the **MIT License** for maximum educational and research freedom.

**📄 Legal Documentation:**
- **[LICENSE](LICENSE)** - MIT License with full legal terms
- **[SECURITY.md](SECURITY.md)** - Security policy and vulnerability reporting
- **[NOTICE](NOTICE)** - Third-party notices and attributions
- **[CONTRIBUTORS.md](CONTRIBUTORS.md)** - Project contributors and acknowledgments
- **[SETUP.md](SETUP.md)** - Detailed setup and usage instructions

**By using this software, you agree to:**
- Use it only for educational and research purposes
- Comply with all applicable laws and terms of service
- Not use it for commercial purposes without proper licensing
- Acknowledge this is an independent research project

---

## 🎯 What is DeepLeague?

DeepLeague uses **YOLO (You Only Look Once)** deep learning to detect and track League of Legends champions on the minimap in real-time from video footage. Perfect for:

- **AI/ML Research**: Learn about object detection and computer vision
- **Esports Analytics**: Analyze professional gameplay and strategies
- **Educational Projects**: Understand deep learning applications in gaming
- **Academic Research**: Study AI applications in competitive gaming

**Read the full story**: [Medium Article](https://medium.com/p/d275fd17c4e0/)

### Built With

- **[YAD2K](https://github.com/allanzelener/YAD2K)** by Allan Zelener - YOLO to Keras conversion framework
- **TensorFlow/Keras** - Deep learning framework
- **YOLO v2** - Object detection algorithm
- **100K+ Dataset** - Labeled minimap images

---

## 🚀 Quick Start (Updated 2024)

### Modern Installation (Recommended)

**Prerequisites:**
- Python 3.8-3.11
- 8GB+ RAM
- GPU with CUDA (optional, recommended for training)

**Step 1: Clone and Setup**

```bash
# Clone the repository
git clone https://github.com/farzaa/DeepLeague.git
cd DeepLeague

# Create virtual environment
python -m venv deepleague_env
source deepleague_env/bin/activate  # On Windows: deepleague_env\Scripts\activate

# Install modern, secure dependencies
pip install -r requirements.txt

# Verify installation
python verify_setup.py
```

**Step 2: Download Model Weights**

```bash
cd YAD2K

# Download required model files
wget https://s3-us-west-2.amazonaws.com/mood1995/deep_league/yolo.weights
wget https://s3-us-west-2.amazonaws.com/mood1995/deep_league/yolo.cfg
wget https://s3-us-west-2.amazonaws.com/mood1995/deep_league/trained_stage_3_best.h5

# Convert YOLO weights to Keras format
python yad2k.py yolo.cfg yolo.weights model_data/yolo.h5
```

**Step 3: Test with the Launcher (New!)**

```bash
# Interactive mode - easiest way to get started
python launcher.py

# Or use command-line mode:

# Test with YouTube video (must be 1080p!)
python launcher.py youtube "https://www.youtube.com/watch?v=VIDEO_ID" -s 0:00:30 -e 0:01:00

# Test with local MP4 file
python launcher.py mp4 /path/to/video.mp4

# Test with folder of images
python launcher.py images /path/to/images/

# Check if setup is complete
python launcher.py check
```

---

## ✨ What's New in 2024

### 🔧 Bug Fixes & Improvements

✅ **Fixed Keras Import Issues** - Now uses `tensorflow.keras` for TensorFlow 2.x compatibility
✅ **New Launcher Script** - Easy-to-use CLI interface (`launcher.py`)
✅ **Configuration Management** - Centralized settings in `config.py`
✅ **Setup Verification** - Automated dependency checker (`verify_setup.py`)
✅ **Modern Dependencies** - Updated to secure, maintained packages
✅ **Comprehensive Documentation** - Complete setup and security guides

### 🔒 Security Hardening

✅ **Updated TensorFlow** ≥2.13.0 - Fixes CVE-2023-25659, CVE-2023-25660, and others
✅ **Updated Pillow** ≥10.0.1 - Fixes CVE-2023-44271, CVE-2023-50447, and others
✅ **Replaced youtube-dl** - Now uses actively maintained `yt-dlp`
✅ **Input Validation** - Secure handling of user inputs and file paths
✅ **No Shell Injection** - Safe subprocess usage throughout
✅ **Path Sanitization** - Prevents directory traversal attacks

**See [SECURITY.md](SECURITY.md) for complete security information.**

### 📚 Legal Documentation

✅ **MIT License** - Clear, permissive open-source license
✅ **Third-Party Attributions** - Proper credit to all dependencies
✅ **Security Policy** - Responsible disclosure guidelines
✅ **Educational Use Terms** - Clear usage limitations

---

## 📖 Usage

### Using the Launcher (Easiest)

The new `launcher.py` script provides the simplest way to test DeepLeague:

```bash
cd YAD2K

# Interactive mode with prompts
python launcher.py

# Test YouTube VOD (1080p required!)
python launcher.py youtube "https://www.youtube.com/watch?v=VIDEO_ID" \
  -s 0:00:30 -e 0:01:00 -o output

# Test local MP4 file
python launcher.py mp4 /path/to/video.mp4 -o output

# Test folder of images
python launcher.py images /path/to/images/ -o output
```

### Manual Testing (Advanced)

```bash
# YouTube VOD analysis
python test_deep_league.py -out output youtube \
  -yt "https://www.youtube.com/watch?v=VIDEO_ID" \
  -yt_path ./output \
  -start 0:00:30 \
  -end 0:01:00

# Local MP4 analysis
python test_deep_league.py -out output mp4 \
  -mp4 /path/to/video.mp4

# Images folder analysis
python test_deep_league.py -out output images \
  -images /path/to/images/
```

**Download Process:**

![Download Progress](https://media.giphy.com/media/l49JQHcc04ZyYX3t6/giphy.gif)

**Detection in Action:**

![Detection Results](https://media.giphy.com/media/3oFzlYZnMiO1wSsc0g/giphy.gif)

---

## 📊 Dataset

**DeepLeague Dataset: 100,000+ Labeled Minimap Images**

- Download: **[Archive.org - DeepLeague100K](https://archive.org/compress/DeepLeague100K)**
- Size: ~30GB compressed
- Format: Multiple `.npz` files for batch training
- Split: 80% training, 17.5% testing, 2.5% validation
- Content: 1080p minimap crops with bounding box annotations

**Using the Dataset:**

```bash
# Download with wget (supports resume)
wget https://archive.org/compress/DeepLeague100K -O DeepLeague100K.zip

# Extract
unzip DeepLeague100K.zip -d ~/DeepLeague_data/

# Set data path
export DEEPLEAGUE_DATA_PATH=~/DeepLeague_data
```

**Dataset Structure:**

Each `.npz` file contains:
- Cropped minimap frames (1080p)
- Champion bounding box coordinates
- Frame metadata

See [`def visualize_npz_data`](https://github.com/farzaa/DeepLeague/blob/master/Data%20Scripts/vis_data.py) for reading examples.

---

## 🎓 Training Your Own Model

### Prerequisites

1. Download the DeepLeague dataset (see above)
2. Set up your data path in `config.py` or via environment variable
3. GPU with CUDA recommended (CPU training is very slow)

### Training Steps

```bash
cd YAD2K

# Set data path
export DEEPLEAGUE_DATA_PATH=~/DeepLeague_data

# Run training
python retrain_yolo.py

# Debug mode (quick test with small batches)
export DEEPLEAGUE_DEBUG=true
python retrain_yolo.py
```

**Training Parameters** (configurable in `config.py`):
- `BATCH_SIZE_1`: Initial batch size (default: 32)
- `BATCH_SIZE_2`: Fine-tuning batch size (default: 8)
- `EPOCHS_1/2/3`: Training epochs per stage
- `SCORE_THRESHOLD`: Detection confidence threshold (default: 0.3)
- `IOU_THRESHOLD`: Overlap threshold (default: 0.5)

---

## 📁 Project Structure

```
DeepLeague/
├── LICENSE                  # MIT License with legal terms
├── SECURITY.md             # Security policy and CVE information
├── SETUP.md                # Detailed setup guide
├── NOTICE                  # Third-party legal notices
├── CONTRIBUTORS.md         # Project contributors
├── requirements.txt        # Modern Python dependencies
├── verify_setup.py         # Setup verification script
├── YAD2K/
│   ├── launcher.py         # Easy-to-use CLI launcher (NEW!)
│   ├── config.py           # Centralized configuration (NEW!)
│   ├── test_deep_league.py # Main testing script
│   ├── retrain_yolo.py     # Training script
│   ├── model_data/
│   │   ├── yolo_anchors.txt      # YOLO anchor boxes
│   │   ├── league_classes.txt    # Champion classes
│   │   └── yolo.h5               # Converted YOLO weights
│   ├── output/             # Prediction results
│   └── font/               # Visualization fonts
├── Data Scripts/           # Dataset creation utilities
└── Paths/                  # Path configurations
```

---

## 🔒 Security & Best Practices

### Dependency Security

All dependencies are updated to versions without known CVEs:

```bash
# Check for vulnerabilities (recommended)
pip install pip-audit
pip-audit

# Keep dependencies updated
pip install --upgrade -r requirements.txt
```

### Safe Usage

1. **Use Virtual Environments** - Isolate dependencies
2. **Set Custom Paths** - Use environment variables for data paths
3. **Don't Run as Root** - Use normal user permissions
4. **Validate Inputs** - Only process trusted video sources
5. **Monitor Resources** - Large videos can consume significant memory

See **[SECURITY.md](SECURITY.md)** for comprehensive security information.

---

## 🐛 Troubleshooting

### Common Issues

**ImportError: No module named 'keras'**
```bash
# Fixed in latest version - update to TensorFlow 2.x
pip install tensorflow>=2.13.0
```

**YouTube Download Fails**
```bash
# Use modern yt-dlp instead of youtube-dl
pip install yt-dlp
```

**CUDA Out of Memory**
```bash
# Use CPU mode or reduce batch size
export CUDA_VISIBLE_DEVICES=""
# Or edit config.py to reduce BATCH_SIZE
```

**Video Not 1080p**
- DeepLeague is trained exclusively on 1920x1080 resolution
- Use videos at exactly 1080p or results will be incorrect

For detailed troubleshooting, see **[SETUP.md](SETUP.md)**.

---

## 📜 License & Legal

### License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) for full details.

**Key Points:**
- ✅ Free to use for educational and research purposes
- ✅ Can modify and distribute with attribution
- ✅ No warranty or liability from authors
- ⚠️ Must include license and copyright notices

### Third-Party Licenses

- **YAD2K** - MIT License (Allan Zelener)
- **YOLO** - Used for research/educational purposes
- **Fira Mono Font** - SIL Open Font License 1.1
- **TensorFlow** - Apache License 2.0
- **Other Dependencies** - See [NOTICE](NOTICE) for complete list

### Disclaimer

**This software is provided "AS IS" without warranty of any kind.**

Users assume all responsibility for:
- Compliance with applicable laws and regulations
- Compliance with game publisher terms of service
- Ensuring use is appropriate and lawful
- Any consequences of using this software

**Not for Commercial Use:** This project is intended for educational and research purposes only.

---

## 🤝 Contributing

We welcome contributions! See **[CONTRIBUTORS.md](CONTRIBUTORS.md)** for guidelines.

**How to Contribute:**

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes with clear commit messages
4. Add tests and documentation
5. Submit a pull request

**Security Issues:** See **[SECURITY.md](SECURITY.md)** for reporting vulnerabilities.

---

## 📞 Support & Contact

- **Original Author**: Farza Majeed - [@FarzaTV](https://twitter.com/FarzaTV)
- **Blog Post**: [Medium Article](https://medium.com/p/d275fd17c4e0/)
- **Issues**: [GitHub Issues](https://github.com/farzaa/DeepLeague/issues)
- **Security**: See [SECURITY.md](SECURITY.md) for vulnerability reporting

---

## 🙏 Acknowledgments

### Special Thanks

- **[Allan Zelener](https://github.com/allanzelener)** - YAD2K framework author
- **[YAD2K Project](https://github.com/allanzelener/YAD2K)** - Foundation for this work
- **Joseph Redmon & Ali Farhadi** - YOLO algorithm creators
- **Community Contributors** - Bug reports and improvements

### Built Upon

This project would not be possible without:
- **YAD2K** (MIT License) - YOLO to Keras conversion
- **YOLO v2** - Object detection algorithm
- **TensorFlow/Keras** - Deep learning framework
- **League of Legends** - Game content (Riot Games, Inc.)

---

## 📚 Documentation

- **[SETUP.md](SETUP.md)** - Complete installation and usage guide
- **[SECURITY.md](SECURITY.md)** - Security policy and best practices
- **[LICENSE](LICENSE)** - Full license text and terms
- **[NOTICE](NOTICE)** - Third-party legal notices
- **[CONTRIBUTORS.md](CONTRIBUTORS.md)** - Project contributors and acknowledgments

---

## ⚖️ Final Legal Notice

**Educational & Research Use Only**

This project is an independent research initiative for educational purposes. It is not affiliated with, endorsed by, or sponsored by Riot Games, Inc. League of Legends and all associated properties are trademarks or registered trademarks of Riot Games, Inc.

Users are solely responsible for ensuring their use of this software complies with all applicable laws, regulations, and terms of service. The authors and contributors provide this software "as is" without any warranties or guarantees.

**By using this software, you acknowledge and agree to these terms.**

---

**Version**: 2024 Update
**Last Updated**: November 2024
**License**: MIT License
**Status**: Educational & Research Project

**⭐ If this project helps your research or learning, please give it a star!**
