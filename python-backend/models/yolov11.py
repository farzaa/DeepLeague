"""YOLOv11 Model Wrapper for DeepLeague"""

import torch
from pathlib import Path
from typing import Optional, Dict, Any, List
from ultralytics import YOLO
import yaml


class YOLOv11Model:
    """
    Wrapper for YOLOv11 models with DeepLeague-specific configurations.
    Supports training, inference, and export functionality.
    """

    VARIANTS = {
        "yolov11n": "yolov11n.pt",
        "yolov11s": "yolov11s.pt",
        "yolov11m": "yolov11m.pt",
        "yolov11l": "yolov11l.pt",
        "yolov11x": "yolov11x.pt",
    }

    def __init__(
        self,
        model_type: str = "yolov11x",
        weights_path: Optional[str] = None,
        num_classes: int = 10,
        device: str = "cuda:0",
        config_path: Optional[str] = None,
    ):
        """
        Initialize YOLOv11 model.

        Args:
            model_type: Model variant (yolov11n, yolov11s, yolov11m, yolov11l, yolov11x)
            weights_path: Path to pretrained weights (None for official pretrained)
            num_classes: Number of detection classes
            device: Device to run model on (cuda:0, cuda:1, cpu)
            config_path: Path to model configuration file
        """
        self.model_type = model_type
        self.num_classes = num_classes
        self.device = device
        self.config = self._load_config(config_path)

        # Initialize model
        if weights_path and Path(weights_path).exists():
            # Load custom weights
            self.model = YOLO(weights_path)
        else:
            # Load official pretrained weights
            if model_type in self.VARIANTS:
                self.model = YOLO(self.VARIANTS[model_type])
            else:
                raise ValueError(
                    f"Invalid model_type: {model_type}. "
                    f"Choose from {list(self.VARIANTS.keys())}"
                )

        # Move to device
        self.model.to(device)

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load model configuration from YAML file"""
        if config_path and Path(config_path).exists():
            with open(config_path, "r") as f:
                return yaml.safe_load(f)
        return {}

    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        imgsz: int = 1280,
        batch: int = 16,
        lr0: float = 0.01,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Train the YOLOv11 model.

        Args:
            data_yaml: Path to dataset YAML file
            epochs: Number of training epochs
            imgsz: Image size for training
            batch: Batch size
            lr0: Initial learning rate
            **kwargs: Additional training arguments

        Returns:
            Training results dictionary
        """
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            lr0=lr0,
            device=self.device,
            **kwargs,
        )
        return results

    def predict(
        self,
        source: str,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 1280,
        save: bool = False,
        **kwargs,
    ) -> List[Any]:
        """
        Run inference on images/videos.

        Args:
            source: Path to image, video, or directory
            conf: Confidence threshold
            iou: IoU threshold for NMS
            imgsz: Inference image size
            save: Save results to disk
            **kwargs: Additional inference arguments

        Returns:
            List of detection results
        """
        results = self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            save=save,
            device=self.device,
            **kwargs,
        )
        return results

    def val(
        self,
        data_yaml: str,
        imgsz: int = 1280,
        batch: int = 16,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Validate the model.

        Args:
            data_yaml: Path to dataset YAML file
            imgsz: Image size for validation
            batch: Batch size
            **kwargs: Additional validation arguments

        Returns:
            Validation metrics dictionary
        """
        metrics = self.model.val(
            data=data_yaml,
            imgsz=imgsz,
            batch=batch,
            device=self.device,
            **kwargs,
        )
        return metrics

    def export(
        self,
        format: str = "onnx",
        imgsz: int = 1280,
        half: bool = False,
        **kwargs,
    ) -> str:
        """
        Export model to different formats.

        Args:
            format: Export format (onnx, torchscript, tensorrt, etc.)
            imgsz: Image size for export
            half: Export with FP16 precision
            **kwargs: Additional export arguments

        Returns:
            Path to exported model
        """
        path = self.model.export(
            format=format,
            imgsz=imgsz,
            half=half,
            **kwargs,
        )
        return path

    def save(self, path: str):
        """Save model weights to file"""
        self.model.save(path)

    def load(self, path: str):
        """Load model weights from file"""
        self.model = YOLO(path)
        self.model.to(self.device)

    @property
    def info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            "model_type": self.model_type,
            "num_classes": self.num_classes,
            "device": self.device,
            "parameters": sum(p.numel() for p in self.model.model.parameters()),
        }

    def __repr__(self) -> str:
        return f"YOLOv11Model(type={self.model_type}, device={self.device})"
