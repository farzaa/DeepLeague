# Training Guide - DeepLeague 2025

This guide explains how to train YOLOv11 models for League of Legends detection.

## Quick Start

### Using the GUI

1. Launch the Electron app
2. Navigate to the **Training** tab
3. Select your dataset
4. Configure training parameters
5. Click "Start Training"

### Using Python API

```python
from training.trainer import DeepLeagueTrainer

# Initialize trainer
trainer = DeepLeagueTrainer(
    model_type="yolov11x",
    config_path="../shared/config.yaml"
)

# Prepare dataset configuration
data_yaml = trainer.prepare_data_yaml(
    train_path="./datasets/processed/train",
    val_path="./datasets/processed/val",
)

# Start training
results = trainer.train(
    data_yaml=data_yaml,
    epochs=100,
    batch_size=16,
    learning_rate=0.001,
)

# Export model
trainer.export_model(format="onnx", half=True)
```

## Dataset Preparation

### Dataset Format

DeepLeague supports YOLO format datasets:

```
dataset/
├── train/
│   ├── images/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── labels/
│       ├── img001.txt
│       ├── img002.txt
│       └── ...
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### Label Format

Each label file contains one line per object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All values are normalized to [0, 1].

Example:
```
0 0.5 0.5 0.1 0.1  # ally_champion at center
1 0.3 0.7 0.08 0.08  # enemy_champion
```

### Class Names

Default classes for League of Legends:
- 0: ally_champion
- 1: enemy_champion
- 2: ally_tower
- 3: enemy_tower
- 4: ally_ward
- 5: enemy_ward
- 6: neutral_monster
- 7: minion_wave
- 8: jungle_camp
- 9: objective

## Training Configuration

### Model Variants

- **YOLOv11n** (Nano): Fastest, smallest, lower accuracy
- **YOLOv11s** (Small): Good balance for real-time
- **YOLOv11m** (Medium): Recommended for most users
- **YOLOv11l** (Large): Higher accuracy, slower
- **YOLOv11x** (Extra Large): Best accuracy, slowest

### Hyperparameters

```yaml
epochs: 100           # Number of training epochs
batch_size: 16        # Batch size (auto-adjusted for GPU)
learning_rate: 0.001  # Initial learning rate
image_size: 1280      # Input image size
optimizer: AdamW      # Optimizer (Adam, AdamW, SGD)
```

### Data Augmentation

```yaml
augmentation:
  enabled: true
  hsv_h: 0.015       # Hue augmentation
  hsv_s: 0.7         # Saturation
  hsv_v: 0.4         # Value
  degrees: 0.0       # Rotation
  translate: 0.1     # Translation
  scale: 0.5         # Scale
  mosaic: 1.0        # Mosaic augmentation
  mixup: 0.0         # MixUp augmentation
```

## Training Tips

### GPU Memory

If you encounter out-of-memory errors:
- Reduce `batch_size`
- Use a smaller model variant
- Reduce `image_size`
- Enable `mixed_precision: true`

### Improving Accuracy

1. **More data**: Collect more diverse training examples
2. **Better augmentation**: Tune augmentation parameters
3. **Longer training**: Increase epochs
4. **Larger model**: Use YOLOv11l or YOLOv11x
5. **Transfer learning**: Start from pretrained weights

### Training Time Estimates

With RTX 4090 GPU, 10K images:

| Model | Batch Size | Epochs | Time |
|-------|-----------|--------|------|
| YOLOv11n | 32 | 100 | ~1 hour |
| YOLOv11s | 32 | 100 | ~1.5 hours |
| YOLOv11m | 16 | 100 | ~3 hours |
| YOLOv11l | 16 | 100 | ~4 hours |
| YOLOv11x | 8 | 100 | ~6 hours |

## Monitoring Training

### Weights & Biases

Enable W&B logging in config:

```yaml
logging:
  wandb:
    enabled: true
    project: "deeplague-2025"
    entity: "your-username"
```

Then view training metrics at https://wandb.ai

### TensorBoard

```bash
tensorboard --logdir ./logs/tensorboard
```

## Validation

After training, validate your model:

```python
results = trainer.validate(data_yaml="./data.yaml")
print(f"mAP@0.5: {results['map50']:.4f}")
```

## Export Models

Export for different deployment scenarios:

```python
# ONNX (universal)
trainer.export_model(format="onnx")

# TensorRT (NVIDIA GPUs)
trainer.export_model(format="tensorrt", half=True)

# TorchScript (PyTorch deployment)
trainer.export_model(format="torchscript")
```

## Troubleshooting

### Common Issues

**Training loss not decreasing:**
- Check your learning rate (try 0.01 or 0.001)
- Verify dataset labels are correct
- Ensure enough training data

**Validation mAP is low:**
- Train for more epochs
- Use stronger augmentation
- Check if validation set is representative

**GPU out of memory:**
- Reduce batch size
- Use smaller model
- Enable mixed precision

## Advanced

### Multi-GPU Training

```python
trainer.train(
    data_yaml=data_yaml,
    device=[0, 1, 2, 3],  # Use 4 GPUs
)
```

### Custom Callbacks

```python
def on_epoch_end(epoch, metrics):
    print(f"Epoch {epoch}: mAP = {metrics['map']}")

trainer.train(
    data_yaml=data_yaml,
    callbacks={"on_epoch_end": on_epoch_end}
)
```

### Resume Training

```python
trainer = DeepLeagueTrainer(
    model_type="yolov11x",
    resume="./runs/train_20250115/weights/last.pt"
)
```
