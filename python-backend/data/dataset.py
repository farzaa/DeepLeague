"""PyTorch Dataset for League of Legends minimap detection"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import cv2
import numpy as np
from PIL import Image
import json


class LeagueDataset(Dataset):
    """
    PyTorch Dataset for League of Legends minimap detection.
    Supports YOLO format annotations.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: Optional[Any] = None,
        image_size: int = 1280,
    ):
        """
        Initialize dataset.

        Args:
            data_dir: Root directory of dataset
            split: Dataset split ('train', 'val', 'test')
            transform: Optional transforms to apply
            image_size: Target image size
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.image_size = image_size

        # Paths
        self.images_dir = self.data_dir / split / "images"
        self.labels_dir = self.data_dir / split / "labels"

        # Get all images
        self.image_files = sorted(list(self.images_dir.glob("*.jpg")) +
                                  list(self.images_dir.glob("*.png")))

        print(f"Loaded {len(self.image_files)} images for {split} split")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Get dataset item"""
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load labels (YOLO format)
        label_path = self.labels_dir / f"{img_path.stem}.txt"
        boxes = []
        labels = []

        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center, y_center, width, height = map(float, parts[1:5])
                        boxes.append([x_center, y_center, width, height])
                        labels.append(class_id)

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, bboxes=boxes, labels=labels)
            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]

        # Convert to tensor
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "image_id": idx,
        }

        return image, target

    @staticmethod
    def collate_fn(batch: List[Tuple[torch.Tensor, Dict]]) -> Tuple[torch.Tensor, List[Dict]]:
        """Custom collate function for DataLoader"""
        images, targets = zip(*batch)
        images = torch.stack(images, 0)
        return images, list(targets)


class LeagueNPZDataset(Dataset):
    """
    Dataset loader for legacy NPZ format from original DeepLeague.
    """

    def __init__(
        self,
        npz_path: str,
        transform: Optional[Any] = None,
        image_size: int = 1280,
    ):
        """
        Initialize NPZ dataset.

        Args:
            npz_path: Path to NPZ file
            transform: Optional transforms
            image_size: Target image size
        """
        self.npz_path = Path(npz_path)
        self.transform = transform
        self.image_size = image_size

        # Load NPZ file
        data = np.load(self.npz_path, allow_pickle=True)
        self.images = data["images"]
        self.bboxes = data["bboxes"]

        print(f"Loaded {len(self.images)} images from NPZ file")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Get dataset item"""
        # Get image and boxes
        image = self.images[idx]
        boxes = self.bboxes[idx]

        # Normalize image if needed
        if image.max() > 1.0:
            image = image / 255.0

        # Convert boxes to YOLO format
        # Assuming boxes are in [x, y, w, h] format
        # Need to convert to [x_center, y_center, w, h] normalized

        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, bboxes=boxes)
            image = transformed["image"]
            boxes = transformed["bboxes"]

        # Convert to tensor
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).permute(2, 0, 1).float()

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if len(boxes) > 0 else torch.zeros((0, 4)),
            "labels": torch.zeros(len(boxes), dtype=torch.int64),  # All same class for now
            "image_id": idx,
        }

        return image, target
