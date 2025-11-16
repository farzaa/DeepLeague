"""
Configuration file for DeepLeague
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
MODEL_DATA_DIR = BASE_DIR / 'model_data'
OUTPUT_DIR = BASE_DIR / 'output'
FONT_DIR = BASE_DIR / 'font'

# Data paths - can be overridden with environment variable
DATA_ROOT = os.environ.get('DEEPLEAGUE_DATA_PATH',
                           os.path.expanduser('~/DeepLeague_data'))
TRAIN_DATA_PATH = os.path.join(DATA_ROOT, 'clusters_cleaned', 'train')
VAL_DATA_PATH = os.path.join(DATA_ROOT, 'clusters_cleaned', 'val')

# Model files
MODEL_WEIGHTS = 'trained_stage_3_best.h5'
YOLO_WEIGHTS = 'yolo.weights'
YOLO_CFG = 'yolo.cfg'
YOLO_H5 = MODEL_DATA_DIR / 'yolo.h5'
YOLO_TOPLESS_H5 = MODEL_DATA_DIR / 'yolo_topless.h5'

# Model configuration files
ANCHORS_PATH = MODEL_DATA_DIR / 'yolo_anchors.txt'
CLASSES_PATH = MODEL_DATA_DIR / 'league_classes.txt'

# Training parameters
BATCH_SIZE_1 = 32
BATCH_SIZE_2 = 8
EPOCHS_1 = 5
EPOCHS_2 = 30
EPOCHS_3 = 30

# Detection parameters
SCORE_THRESHOLD = 0.3
IOU_THRESHOLD = 0.5

# Video processing parameters
VIDEO_FPS_SAMPLE_RATE = 1  # Sample 1 frame per second
MINIMAP_CROP_COORDS = {
    '1080p': (1625, 785, 1920, 1080),  # For processing MP4
    '1080p_images': (1645, 805, 1920, 1080)  # For processing images
}

# Model input size
MODEL_INPUT_SIZE = (416, 416)

# Font settings
FONT_PATH = FONT_DIR / 'FiraMono-Medium.otf'

# Debug mode
DEBUG = os.environ.get('DEEPLEAGUE_DEBUG', 'false').lower() == 'true'

if DEBUG:
    BATCH_SIZE_1 = 2
    BATCH_SIZE_2 = 2
    EPOCHS_1 = 1
    EPOCHS_2 = 1
    EPOCHS_3 = 1

# YOLO anchors (as numpy array format)
YOLO_ANCHORS_ARRAY = [
    (0.57273, 0.677385),
    (1.87446, 2.06253),
    (3.33843, 5.47434),
    (7.88282, 3.52778),
    (9.77052, 9.16828)
]

# Download URLs
DOWNLOAD_URLS = {
    'yolo_weights': 'https://s3-us-west-2.amazonaws.com/mood1995/deep_league/yolo.weights',
    'trained_weights': 'https://s3-us-west-2.amazonaws.com/mood1995/deep_league/trained_stage_3_best.h5',
    'yolo_cfg': 'https://s3-us-west-2.amazonaws.com/mood1995/deep_league/yolo.cfg',
    'dataset': 'https://archive.org/compress/DeepLeague100K'
}

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        OUTPUT_DIR,
        DATA_ROOT,
        TRAIN_DATA_PATH,
        VAL_DATA_PATH
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def print_config():
    """Print current configuration"""
    print("=" * 60)
    print("DeepLeague Configuration")
    print("=" * 60)
    print(f"Base Directory: {BASE_DIR}")
    print(f"Model Data Directory: {MODEL_DATA_DIR}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"Data Root: {DATA_ROOT}")
    print(f"Training Data Path: {TRAIN_DATA_PATH}")
    print(f"Validation Data Path: {VAL_DATA_PATH}")
    print(f"Model Weights: {MODEL_WEIGHTS}")
    print(f"Anchors Path: {ANCHORS_PATH}")
    print(f"Classes Path: {CLASSES_PATH}")
    print(f"Debug Mode: {DEBUG}")
    print("=" * 60)

if __name__ == '__main__':
    create_directories()
    print_config()
