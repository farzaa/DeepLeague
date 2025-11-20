#!/bin/bash

# DeepLeague 2025 - Setup Script
# This script sets up the complete development environment

set -e  # Exit on error

echo "=========================================="
echo "DeepLeague 2025 Setup"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if running on supported OS
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="linux"
    echo "✓ Detected OS: Linux"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macos"
    echo "✓ Detected OS: macOS"
else
    echo "❌ Unsupported OS: $OSTYPE"
    echo "This script supports Linux and macOS only."
    exit 1
fi

echo ""

# Check Python version
echo "Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.11 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo "✓ Found Python $PYTHON_VERSION"

# Check Node.js version
echo "Checking Node.js installation..."
if ! command -v node &> /dev/null; then
    echo "❌ Node.js not found. Please install Node.js 20 or higher."
    exit 1
fi

NODE_VERSION=$(node --version)
echo "✓ Found Node.js $NODE_VERSION"

echo ""
echo "=========================================="
echo "Setting up Python Backend"
echo "=========================================="
echo ""

# Create Python virtual environment
cd python-backend

if [ ! -d "venv" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip > /dev/null
echo "✓ pip upgraded"

# Install Python dependencies
echo "Installing Python dependencies..."
echo "This may take several minutes..."
pip install -r requirements.txt > /dev/null 2>&1 &
PID=$!

# Show spinner while installing
spinner() {
    local pid=$1
    local delay=0.1
    local spinstr='|/-\'
    while [ "$(ps a | awk '{print $1}' | grep $pid)" ]; do
        local temp=${spinstr#?}
        printf " [%c]  " "$spinstr"
        local spinstr=$temp${spinstr%"$temp"}
        sleep $delay
        printf "\b\b\b\b\b\b"
    done
    printf "    \b\b\b\b"
}

spinner $PID
wait $PID

if [ $? -eq 0 ]; then
    echo "✓ Python dependencies installed"
else
    echo "❌ Failed to install Python dependencies"
    exit 1
fi

# Install PyTorch with CUDA support (if NVIDIA GPU detected)
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "NVIDIA GPU detected. Installing PyTorch with CUDA support..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 > /dev/null 2>&1
    echo "✓ PyTorch with CUDA installed"
else
    echo ""
    echo "No NVIDIA GPU detected. PyTorch will use CPU only."
fi

# Download YOLOv11 pretrained weights
echo ""
echo "Downloading YOLOv11 pretrained weights..."
python3 << EOF
from ultralytics import YOLO
import os
os.makedirs("../models", exist_ok=True)
# Download weights (they'll be cached)
model = YOLO('yolov11x.pt')
print("✓ YOLOv11 weights downloaded")
EOF

cd ..

echo ""
echo "=========================================="
echo "Setting up Electron App"
echo "=========================================="
echo ""

cd electron-app

# Install Node.js dependencies
echo "Installing Node.js dependencies..."
if command -v yarn &> /dev/null; then
    yarn install > /dev/null 2>&1
    echo "✓ Node.js dependencies installed (yarn)"
else
    npm install > /dev/null 2>&1
    echo "✓ Node.js dependencies installed (npm)"
fi

cd ..

echo ""
echo "=========================================="
echo "Creating Directories"
echo "=========================================="
echo ""

# Create necessary directories
mkdir -p datasets/raw
mkdir -p datasets/processed
mkdir -p datasets/splits
mkdir -p models/checkpoints
mkdir -p logs
mkdir -p .cache

echo "✓ Created directory structure"

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Start the Python backend:"
echo "   cd python-backend"
echo "   source venv/bin/activate"
echo "   python -m api.server"
echo ""
echo "2. Start the Electron app (in a new terminal):"
echo "   cd electron-app"
echo "   npm run dev"
echo ""
echo "For more information, see:"
echo "  - README.md for general documentation"
echo "  - docs/TRAINING.md for training instructions"
echo "  - docs/API.md for API documentation"
echo ""
echo "Happy training! 🎮🤖"
echo ""
