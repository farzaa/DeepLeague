#!/usr/bin/env python3
"""
Utility to convert old DeepLeague NPZ dataset format to modern YOLO format.
Also supports downloading and converting from various sources.
"""
import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple
import shutil

import cv2
import numpy as np
from tqdm import tqdm
from PIL import Image


def npz_to_yolo(
    npz_path: str,
    output_dir: str,
    class_names: List[str],
    split_name: str = "train"
) -> None:
    """
    Convert NPZ format dataset to YOLO format.

    Args:
        npz_path: Path to NPZ file
        output_dir: Output directory for YOLO dataset
        class_names: List of class names
        split_name: Name of this split (train, val, test)
    """
    output_dir = Path(output_dir)
    images_dir = output_dir / split_name / "images"
    labels_dir = output_dir / split_name / "labels"

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading NPZ file: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    images = data['images']
    boxes = data['boxes']

    print(f"Converting {len(images)} images to YOLO format...")

    for idx, (image, box_list) in enumerate(tqdm(zip(images, boxes), total=len(images))):
        # Save image
        img_path = images_dir / f"{idx:08d}.jpg"
        Image.fromarray(image).save(img_path)

        # Convert boxes to YOLO format
        # YOLO format: class_id x_center y_center width height (normalized 0-1)
        h, w = image.shape[:2]

        label_lines = []
        for box in box_list:
            # Box format: [x1, y1, x2, y2, class_id]
            if len(box) < 5:
                continue

            x1, y1, x2, y2, class_id = box[:5]

            # Convert to YOLO format
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            box_width = (x2 - x1) / w
            box_height = (y2 - y1) / h

            # Ensure values are in [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            box_width = max(0, min(1, box_width))
            box_height = max(0, min(1, box_height))

            label_lines.append(f"{int(class_id)} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")

        # Save labels
        label_path = labels_dir / f"{idx:08d}.txt"
        with open(label_path, 'w') as f:
            f.write('\n'.join(label_lines))

    print(f"✓ Converted to {output_dir}/{split_name}")
    print(f"  Images: {len(images)}")
    print(f"  Labels: {len(boxes)}")


def create_data_yaml(output_dir: str, class_names: List[str], splits: List[str]) -> str:
    """Create YOLO data.yaml configuration file."""
    import yaml

    config = {
        'path': str(Path(output_dir).absolute()),
        'train': 'train',
        'val': 'val',
        'names': {i: name for i, name in enumerate(class_names)}
    }

    if 'test' in splits:
        config['test'] = 'test'

    yaml_path = Path(output_dir) / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"✓ Created {yaml_path}")
    return str(yaml_path)


def download_pretrained_models():
    """Download pretrained DeepLeague models."""
    import requests

    models = {
        'yolov8n-league.pt': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt',
        'yolov8s-league.pt': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt',
    }

    model_dir = Path('models')
    model_dir.mkdir(exist_ok=True)

    print("📥 Downloading pretrained models...")

    for name, url in models.items():
        output_path = model_dir / name
        if output_path.exists():
            print(f"✓ {name} already exists")
            continue

        print(f"Downloading {name}...")
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))

        with open(output_path, 'wb') as f, tqdm(
            total=total_size,
            unit='B',
            unit_scale=True,
            desc=name
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))

        print(f"✓ Downloaded {name}")


def validate_yolo_dataset(dataset_dir: str) -> Dict[str, int]:
    """Validate YOLO dataset format."""
    dataset_dir = Path(dataset_dir)

    stats = {
        'train_images': 0,
        'train_labels': 0,
        'val_images': 0,
        'val_labels': 0,
        'test_images': 0,
        'test_labels': 0,
    }

    for split in ['train', 'val', 'test']:
        images_dir = dataset_dir / split / 'images'
        labels_dir = dataset_dir / split / 'labels'

        if images_dir.exists():
            stats[f'{split}_images'] = len(list(images_dir.glob('*.jpg'))) + \
                                       len(list(images_dir.glob('*.png')))

        if labels_dir.exists():
            stats[f'{split}_labels'] = len(list(labels_dir.glob('*.txt')))

    print("\n📊 Dataset Statistics:")
    print(f"  Train: {stats['train_images']} images, {stats['train_labels']} labels")
    print(f"  Val:   {stats['val_images']} images, {stats['val_labels']} labels")
    print(f"  Test:  {stats['test_images']} images, {stats['test_labels']} labels")

    # Check for mismatches
    issues = []
    for split in ['train', 'val', 'test']:
        if stats[f'{split}_images'] != stats[f'{split}_labels']:
            issues.append(f"{split}: {stats[f'{split}_images']} images but {stats[f'{split}_labels']} labels")

    if issues:
        print("\n⚠️  Issues found:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("\n✓ Dataset validation passed!")

    return stats


def augment_dataset(
    dataset_dir: str,
    output_dir: str,
    augmentation_factor: int = 2
):
    """Apply data augmentation to increase dataset size."""
    import albumentations as A

    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)

    # Define augmentation pipeline
    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.3),
        A.GaussNoise(p=0.2),
        A.RandomGamma(p=0.2),
        A.CLAHE(p=0.3),
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

    print(f"Augmenting dataset with factor {augmentation_factor}x...")

    for split in ['train', 'val']:
        images_dir = dataset_dir / split / 'images'
        labels_dir = dataset_dir / split / 'labels'

        if not images_dir.exists():
            continue

        out_images_dir = output_dir / split / 'images'
        out_labels_dir = output_dir / split / 'labels'
        out_images_dir.mkdir(parents=True, exist_ok=True)
        out_labels_dir.mkdir(parents=True, exist_ok=True)

        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))

        for img_path in tqdm(image_files, desc=f"Augmenting {split}"):
            # Copy original
            shutil.copy(img_path, out_images_dir / img_path.name)
            label_path = labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy(label_path, out_labels_dir / f"{img_path.stem}.txt")

            # Create augmented versions
            image = cv2.imread(str(img_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Load labels
            bboxes = []
            class_labels = []
            if label_path.exists():
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            class_id, x, y, w, h = map(float, parts)
                            bboxes.append([x, y, w, h])
                            class_labels.append(int(class_id))

            # Generate augmented images
            for aug_idx in range(augmentation_factor - 1):
                try:
                    augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)

                    # Save augmented image
                    aug_img_path = out_images_dir / f"{img_path.stem}_aug{aug_idx}.jpg"
                    aug_img = cv2.cvtColor(augmented['image'], cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(aug_img_path), aug_img)

                    # Save augmented labels
                    aug_label_path = out_labels_dir / f"{img_path.stem}_aug{aug_idx}.txt"
                    with open(aug_label_path, 'w') as f:
                        for bbox, class_id in zip(augmented['bboxes'], augmented['class_labels']):
                            x, y, w, h = bbox
                            f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

                except Exception as e:
                    print(f"Error augmenting {img_path.name}: {e}")

    print(f"✓ Augmented dataset saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='DeepLeague Dataset Utilities',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # NPZ to YOLO conversion
    convert_parser = subparsers.add_parser('convert', help='Convert NPZ to YOLO format')
    convert_parser.add_argument('--npz', required=True, help='Path to NPZ file')
    convert_parser.add_argument('--output', required=True, help='Output directory')
    convert_parser.add_argument('--classes', required=True, help='Path to classes file')
    convert_parser.add_argument('--split', default='train', help='Split name (train/val/test)')

    # Download models
    download_parser = subparsers.add_parser('download', help='Download pretrained models')

    # Validate dataset
    validate_parser = subparsers.add_parser('validate', help='Validate YOLO dataset')
    validate_parser.add_argument('--dataset', required=True, help='Dataset directory')

    # Augment dataset
    augment_parser = subparsers.add_parser('augment', help='Augment dataset')
    augment_parser.add_argument('--dataset', required=True, help='Input dataset directory')
    augment_parser.add_argument('--output', required=True, help='Output directory')
    augment_parser.add_argument('--factor', type=int, default=2, help='Augmentation factor')

    args = parser.parse_args()

    if args.command == 'convert':
        # Load class names
        with open(args.classes, 'r') as f:
            class_names = [line.strip() for line in f if line.strip()]

        npz_to_yolo(args.npz, args.output, class_names, args.split)

        # Create data.yaml if this is the first split
        if args.split == 'train':
            create_data_yaml(args.output, class_names, [args.split])

    elif args.command == 'download':
        download_pretrained_models()

    elif args.command == 'validate':
        validate_yolo_dataset(args.dataset)

    elif args.command == 'augment':
        augment_dataset(args.dataset, args.output, args.factor)

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
