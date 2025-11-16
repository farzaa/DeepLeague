#!/usr/bin/env python3
"""
Modern training script for League of Legends minimap detection using YOLOv8/v11.
Supports training from scratch or fine-tuning on custom datasets.
"""
import argparse
from pathlib import Path
from typing import Optional

import yaml
from ultralytics import YOLO


def create_dataset_yaml(
    data_dir: str,
    output_path: str,
    class_names: list,
    train_split: str = "train",
    val_split: str = "val",
    test_split: Optional[str] = None
) -> str:
    """
    Create YOLO dataset configuration file.

    Args:
        data_dir: Root directory containing the dataset
        output_path: Path to save the YAML file
        class_names: List of class names
        train_split: Name of training split directory
        val_split: Name of validation split directory
        test_split: Optional name of test split directory

    Returns:
        Path to created YAML file
    """
    data_dir = Path(data_dir)

    config = {
        'path': str(data_dir.absolute()),
        'train': train_split,
        'val': val_split,
        'names': {i: name for i, name in enumerate(class_names)}
    }

    if test_split:
        config['test'] = test_split

    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"✓ Created dataset config: {output_path}")
    print(f"  Classes: {len(class_names)}")
    print(f"  Train: {train_split}")
    print(f"  Val: {val_split}")

    return output_path


def train_league_detector(
    data_yaml: str,
    model: str = "yolov8n.pt",
    epochs: int = 100,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",
    project: str = "runs/train",
    name: str = "league_detector",
    resume: bool = False,
    pretrained: bool = True,
    optimizer: str = "auto",
    lr0: float = 0.01,
    lrf: float = 0.01,
    momentum: float = 0.937,
    weight_decay: float = 0.0005,
    warmup_epochs: float = 3.0,
    augment: bool = True,
    cache: bool = False,
    workers: int = 8,
    patience: int = 50,
    **kwargs
):
    """
    Train a League of Legends minimap detector using YOLO.

    Args:
        data_yaml: Path to dataset YAML configuration
        model: Model architecture or path to weights
        epochs: Number of training epochs
        batch: Batch size
        imgsz: Input image size
        device: Device to train on (0, 1, cpu, etc.)
        project: Project directory for saving runs
        name: Name for this training run
        resume: Resume training from last checkpoint
        pretrained: Use pretrained weights
        optimizer: Optimizer to use (auto, SGD, Adam, AdamW)
        lr0: Initial learning rate
        lrf: Final learning rate (lr0 * lrf)
        momentum: SGD momentum/Adam beta1
        weight_decay: Optimizer weight decay
        warmup_epochs: Warmup epochs
        augment: Use data augmentation
        cache: Cache images for faster training
        workers: Number of dataloader workers
        patience: Early stopping patience (epochs)
        **kwargs: Additional training arguments
    """
    # Load model
    model = YOLO(model)

    print("\n" + "="*60)
    print("🎮 Training League of Legends Minimap Detector")
    print("="*60)
    print(f"Model: {model.model_name}")
    print(f"Dataset: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch}")
    print(f"Image Size: {imgsz}")
    print(f"Device: {device}")
    print("="*60 + "\n")

    # Train model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        resume=resume,
        pretrained=pretrained,
        optimizer=optimizer,
        lr0=lr0,
        lrf=lrf,
        momentum=momentum,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        augment=augment,
        cache=cache,
        workers=workers,
        patience=patience,
        **kwargs
    )

    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"Best weights: {Path(project) / name / 'weights' / 'best.pt'}")
    print(f"Last weights: {Path(project) / name / 'weights' / 'last.pt'}")
    print("="*60 + "\n")

    return results


def validate_model(
    model_path: str,
    data_yaml: str,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",
    **kwargs
):
    """
    Validate a trained model on the validation set.

    Args:
        model_path: Path to model weights
        data_yaml: Path to dataset YAML configuration
        batch: Batch size for validation
        imgsz: Input image size
        device: Device to use
        **kwargs: Additional validation arguments
    """
    model = YOLO(model_path)

    print("\n" + "="*60)
    print("📊 Validating Model")
    print("="*60)
    print(f"Model: {model_path}")
    print(f"Dataset: {data_yaml}")
    print("="*60 + "\n")

    metrics = model.val(
        data=data_yaml,
        batch=batch,
        imgsz=imgsz,
        device=device,
        **kwargs
    )

    print("\n" + "="*60)
    print("📈 Validation Metrics")
    print("="*60)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print("="*60 + "\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description='Train League of Legends minimap detector using YOLOv8/v11',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train YOLOv8 nano model from scratch
  python train_league.py --data data.yaml --model yolov8n.pt --epochs 100

  # Fine-tune YOLOv8 small model with custom hyperparameters
  python train_league.py --data data.yaml --model yolov8s.pt --epochs 50 --batch 32 --lr0 0.001

  # Resume training from checkpoint
  python train_league.py --data data.yaml --resume runs/train/league_detector/weights/last.pt

  # Validate a trained model
  python train_league.py --validate --model runs/train/league_detector/weights/best.pt --data data.yaml

  # Create dataset YAML configuration
  python train_league.py --create-yaml --data-dir ./dataset --output data.yaml --classes Ahri Yasuo Zed
        """
    )

    # Mode selection
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--train', action='store_true', default=True, help='Train mode (default)')
    mode_group.add_argument('--validate', action='store_true', help='Validation mode')
    mode_group.add_argument('--create-yaml', action='store_true', help='Create dataset YAML config')

    # Common arguments
    parser.add_argument('--data', type=str, help='Path to dataset YAML configuration')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='Model architecture or weights path')
    parser.add_argument('--device', type=str, default='0', help='Device (0, 1, cpu, 0,1, etc.)')

    # Training arguments
    train_group = parser.add_argument_group('training arguments')
    train_group.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    train_group.add_argument('--batch', type=int, default=16, help='Batch size')
    train_group.add_argument('--imgsz', type=int, default=640, help='Input image size')
    train_group.add_argument('--project', type=str, default='runs/train', help='Project directory')
    train_group.add_argument('--name', type=str, default='league_detector', help='Run name')
    train_group.add_argument('--resume', type=str, help='Resume from checkpoint')
    train_group.add_argument('--no-pretrained', action='store_true', help='Train from scratch')
    train_group.add_argument('--optimizer', type=str, default='auto', choices=['auto', 'SGD', 'Adam', 'AdamW'])
    train_group.add_argument('--lr0', type=float, default=0.01, help='Initial learning rate')
    train_group.add_argument('--lrf', type=float, default=0.01, help='Final learning rate factor')
    train_group.add_argument('--momentum', type=float, default=0.937, help='SGD momentum/Adam beta1')
    train_group.add_argument('--weight-decay', type=float, default=0.0005, help='Optimizer weight decay')
    train_group.add_argument('--warmup-epochs', type=float, default=3.0, help='Warmup epochs')
    train_group.add_argument('--no-augment', action='store_true', help='Disable data augmentation')
    train_group.add_argument('--cache', action='store_true', help='Cache images for faster training')
    train_group.add_argument('--workers', type=int, default=8, help='Dataloader workers')
    train_group.add_argument('--patience', type=int, default=50, help='Early stopping patience')

    # Dataset YAML creation arguments
    yaml_group = parser.add_argument_group('dataset yaml creation arguments')
    yaml_group.add_argument('--data-dir', type=str, help='Dataset root directory')
    yaml_group.add_argument('--output', type=str, help='Output YAML path')
    yaml_group.add_argument('--classes', type=str, nargs='+', help='List of class names')
    yaml_group.add_argument('--train-split', type=str, default='train', help='Train split directory name')
    yaml_group.add_argument('--val-split', type=str, default='val', help='Validation split directory name')
    yaml_group.add_argument('--test-split', type=str, help='Test split directory name')

    # Advanced arguments
    advanced_group = parser.add_argument_group('advanced arguments')
    advanced_group.add_argument('--close-mosaic', type=int, default=10, help='Disable mosaic last N epochs')
    advanced_group.add_argument('--hsv-h', type=float, default=0.015, help='HSV-Hue augmentation')
    advanced_group.add_argument('--hsv-s', type=float, default=0.7, help='HSV-Saturation augmentation')
    advanced_group.add_argument('--hsv-v', type=float, default=0.4, help='HSV-Value augmentation')
    advanced_group.add_argument('--degrees', type=float, default=0.0, help='Rotation degrees')
    advanced_group.add_argument('--translate', type=float, default=0.1, help='Translation')
    advanced_group.add_argument('--scale', type=float, default=0.5, help='Scaling')
    advanced_group.add_argument('--shear', type=float, default=0.0, help='Shear degrees')
    advanced_group.add_argument('--perspective', type=float, default=0.0, help='Perspective')
    advanced_group.add_argument('--flipud', type=float, default=0.0, help='Vertical flip probability')
    advanced_group.add_argument('--fliplr', type=float, default=0.5, help='Horizontal flip probability')
    advanced_group.add_argument('--mosaic', type=float, default=1.0, help='Mosaic augmentation probability')
    advanced_group.add_argument('--mixup', type=float, default=0.0, help='Mixup augmentation probability')

    args = parser.parse_args()

    # Create dataset YAML
    if args.create_yaml:
        if not all([args.data_dir, args.output, args.classes]):
            parser.error("--create-yaml requires --data-dir, --output, and --classes")

        create_dataset_yaml(
            data_dir=args.data_dir,
            output_path=args.output,
            class_names=args.classes,
            train_split=args.train_split,
            val_split=args.val_split,
            test_split=args.test_split
        )

    # Validate model
    elif args.validate:
        if not args.data:
            parser.error("--validate requires --data")

        validate_model(
            model_path=args.model,
            data_yaml=args.data,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device
        )

    # Train model
    else:
        if not args.data:
            parser.error("Training requires --data")

        # Prepare kwargs for advanced arguments
        advanced_kwargs = {
            'close_mosaic': args.close_mosaic,
            'hsv_h': args.hsv_h,
            'hsv_s': args.hsv_s,
            'hsv_v': args.hsv_v,
            'degrees': args.degrees,
            'translate': args.translate,
            'scale': args.scale,
            'shear': args.shear,
            'perspective': args.perspective,
            'flipud': args.flipud,
            'fliplr': args.fliplr,
            'mosaic': args.mosaic,
            'mixup': args.mixup,
        }

        train_league_detector(
            data_yaml=args.data,
            model=args.model,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            project=args.project,
            name=args.name,
            resume=bool(args.resume),
            pretrained=not args.no_pretrained,
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            augment=not args.no_augment,
            cache=args.cache,
            workers=args.workers,
            patience=args.patience,
            **advanced_kwargs
        )


if __name__ == '__main__':
    main()
