#!/usr/bin/env python
"""
Verify DeepLeague setup and dependencies
"""
import sys
import os

def check_python_version():
    """Check if Python version is compatible"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 7:
        print(f"  ✅ Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    else:
        print(f"  ❌ Python {version.major}.{version.minor}.{version.micro} - Need Python 3.7+")
        return False

def check_dependencies():
    """Check if required packages are installed"""
    print("\nChecking dependencies...")

    dependencies = {
        'tensorflow': 'TensorFlow',
        'numpy': 'NumPy',
        'cv2': 'OpenCV',
        'PIL': 'Pillow',
        'h5py': 'h5py',
        'matplotlib': 'Matplotlib'
    }

    all_ok = True
    for module_name, display_name in dependencies.items():
        try:
            if module_name == 'cv2':
                import cv2
            elif module_name == 'PIL':
                from PIL import Image
            else:
                __import__(module_name)
            print(f"  ✅ {display_name} - installed")
        except ImportError:
            print(f"  ❌ {display_name} - NOT installed")
            all_ok = False

    # Check for yt-dlp or youtube-dl
    try:
        import yt_dlp
        print(f"  ✅ yt-dlp - installed (recommended)")
    except ImportError:
        try:
            import youtube_dl
            print(f"  ⚠️  youtube-dl - installed (deprecated, recommend upgrading to yt-dlp)")
        except ImportError:
            print(f"  ❌ yt-dlp/youtube-dl - NOT installed")
            all_ok = False

    return all_ok

def check_tensorflow_keras():
    """Verify TensorFlow/Keras integration"""
    print("\nChecking TensorFlow/Keras...")
    try:
        import tensorflow as tf
        from tensorflow import keras
        print(f"  ✅ TensorFlow version: {tf.__version__}")
        print(f"  ✅ Keras integrated with TensorFlow")

        # Check for GPU
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"  ✅ GPU detected: {len(gpus)} device(s)")
            for gpu in gpus:
                print(f"     - {gpu.name}")
        else:
            print(f"  ⚠️  No GPU detected - will use CPU (slower)")

        return True
    except Exception as e:
        print(f"  ❌ TensorFlow/Keras check failed: {e}")
        return False

def check_model_files():
    """Check if model files exist"""
    print("\nChecking model files...")

    os.chdir('YAD2K')

    files = {
        'model_data/yolo_anchors.txt': 'YOLO anchors',
        'model_data/league_classes.txt': 'Champion classes',
        'font/FiraMono-Medium.otf': 'Font file'
    }

    optional_files = {
        'trained_stage_3_best.h5': 'Trained weights (required for testing)',
        'yolo.weights': 'Base YOLO weights (required for training)',
        'yolo.cfg': 'YOLO config (required for training)',
        'model_data/yolo.h5': 'Converted YOLO weights (required for training)'
    }

    all_ok = True
    for file_path, description in files.items():
        if os.path.exists(file_path):
            print(f"  ✅ {description} - found")
        else:
            print(f"  ❌ {description} - MISSING: {file_path}")
            all_ok = False

    print("\nOptional files (needed for specific operations):")
    for file_path, description in optional_files.items():
        if os.path.exists(file_path):
            print(f"  ✅ {description} - found")
        else:
            print(f"  ⚠️  {description} - not found: {file_path}")

    os.chdir('..')
    return all_ok

def check_scripts():
    """Check if main scripts are present"""
    print("\nChecking scripts...")

    scripts = {
        'YAD2K/test_deep_league.py': 'Testing script',
        'YAD2K/retrain_yolo.py': 'Training script',
        'YAD2K/launcher.py': 'Launcher script',
        'YAD2K/config.py': 'Configuration file'
    }

    all_ok = True
    for script_path, description in scripts.items():
        if os.path.exists(script_path):
            print(f"  ✅ {description} - found")
        else:
            print(f"  ❌ {description} - MISSING: {script_path}")
            all_ok = False

    return all_ok

def print_next_steps():
    """Print suggested next steps"""
    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print("\n1. If any dependencies are missing, install them:")
    print("   pip install -r requirements.txt")
    print("\n2. Download model weights (if testing):")
    print("   cd YAD2K")
    print("   wget https://s3-us-west-2.amazonaws.com/mood1995/deep_league/trained_stage_3_best.h5")
    print("\n3. Test the bot using the launcher:")
    print("   cd YAD2K")
    print("   python launcher.py")
    print("\n4. For detailed setup instructions, see SETUP.md")
    print("=" * 60)

def main():
    print("=" * 60)
    print("DeepLeague Setup Verification")
    print("=" * 60)

    checks = {
        'Python version': check_python_version(),
        'Dependencies': check_dependencies(),
        'TensorFlow/Keras': check_tensorflow_keras(),
        'Model files': check_model_files(),
        'Scripts': check_scripts()
    }

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for check_name, result in checks.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{check_name}: {status}")

    all_passed = all(checks.values())

    if all_passed:
        print("\n🎉 All critical checks passed! You're ready to use DeepLeague.")
        print("\nTo get started, run:")
        print("  cd YAD2K")
        print("  python launcher.py")
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")
        print_next_steps()
        sys.exit(1)

if __name__ == '__main__':
    main()
