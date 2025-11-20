"""Main training orchestrator for DeepLeague models"""

import os
import yaml
import torch
from pathlib import Path
from typing import Optional, Dict, Any, Callable
from datetime import datetime
import json

from models.yolov11 import YOLOv11Model


class DeepLeagueTrainer:
    """
    Main trainer class for DeepLeague models.
    Handles training orchestration, checkpointing, and logging.
    """

    def __init__(
        self,
        model_type: str = "yolov11x",
        config_path: str = "../shared/config.yaml",
        output_dir: str = "./runs",
        resume: Optional[str] = None,
    ):
        """
        Initialize trainer.

        Args:
            model_type: Type of YOLO model to train
            config_path: Path to configuration file
            output_dir: Directory to save training outputs
            resume: Path to checkpoint to resume from
        """
        self.model_type = model_type
        self.config = self._load_config(config_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create run directory
        run_name = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.run_dir = self.output_dir / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Initialize model
        self.model = YOLOv11Model(
            model_type=model_type,
            weights_path=resume,
            num_classes=self.config.get("training", {}).get("num_classes", 10),
            device=self.config.get("gpu", {}).get("device", "cuda:0"),
        )

        # Training state
        self.current_epoch = 0
        self.best_map = 0.0
        self.training_history = []

        print(f"✓ Trainer initialized")
        print(f"  Model: {model_type}")
        print(f"  Device: {self.model.device}")
        print(f"  Output: {self.run_dir}")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if Path(config_path).exists():
            with open(config_path, "r") as f:
                return yaml.safe_load(f)
        return {}

    def prepare_data_yaml(
        self,
        train_path: str,
        val_path: str,
        test_path: Optional[str] = None,
        class_names: Optional[list] = None,
    ) -> str:
        """
        Create YAML file for dataset configuration.

        Args:
            train_path: Path to training images
            val_path: Path to validation images
            test_path: Path to test images (optional)
            class_names: List of class names

        Returns:
            Path to created YAML file
        """
        if class_names is None:
            class_names = self.config.get("dataset", {}).get(
                "classes",
                [
                    "ally_champion",
                    "enemy_champion",
                    "ally_tower",
                    "enemy_tower",
                    "ally_ward",
                    "enemy_ward",
                    "neutral_monster",
                    "minion_wave",
                    "jungle_camp",
                    "objective",
                ],
            )

        data_config = {
            "path": str(Path(train_path).parent.absolute()),
            "train": str(Path(train_path).name),
            "val": str(Path(val_path).name),
            "names": {i: name for i, name in enumerate(class_names)},
            "nc": len(class_names),
        }

        if test_path:
            data_config["test"] = str(Path(test_path).name)

        # Save YAML
        yaml_path = self.run_dir / "data.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(data_config, f, default_flow_style=False)

        print(f"✓ Dataset config saved to {yaml_path}")
        return str(yaml_path)

    def train(
        self,
        data_yaml: str,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        image_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        patience: Optional[int] = None,
        use_wandb: bool = False,
        callbacks: Optional[Dict[str, Callable]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Start training.

        Args:
            data_yaml: Path to dataset YAML configuration
            epochs: Number of epochs (from config if None)
            batch_size: Batch size (from config if None)
            image_size: Image size (from config if None)
            learning_rate: Learning rate (from config if None)
            patience: Early stopping patience (from config if None)
            use_wandb: Enable Weights & Biases logging
            callbacks: Dictionary of callback functions
            **kwargs: Additional training arguments

        Returns:
            Training results dictionary
        """
        # Get training config
        train_cfg = self.config.get("training", {})

        # Use provided values or fall back to config
        epochs = epochs or train_cfg.get("epochs", 100)
        batch_size = batch_size or train_cfg.get("batch_size", 16)
        image_size = image_size or train_cfg.get("image_size", 1280)
        learning_rate = learning_rate or train_cfg.get("learning_rate", 0.001)
        patience = patience or train_cfg.get("patience", 15)

        print(f"\n{'='*60}")
        print(f"Starting Training")
        print(f"{'='*60}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch Size: {batch_size}")
        print(f"  Image Size: {image_size}")
        print(f"  Learning Rate: {learning_rate}")
        print(f"  Patience: {patience}")
        print(f"{'='*60}\n")

        # Training arguments
        train_args = {
            "data": data_yaml,
            "epochs": epochs,
            "batch": batch_size,
            "imgsz": image_size,
            "lr0": learning_rate,
            "patience": patience,
            "project": str(self.output_dir),
            "name": self.run_dir.name,
            "exist_ok": True,
            "pretrained": True,
            "optimizer": train_cfg.get("optimizer", "AdamW"),
            "verbose": True,
            "save": True,
            "save_period": train_cfg.get("save_period", 10),
            **kwargs,
        }

        # Add augmentation settings
        if train_cfg.get("augmentation", {}).get("enabled", True):
            aug_cfg = train_cfg.get("augmentation", {})
            train_args.update(
                {
                    "hsv_h": aug_cfg.get("hsv_h", 0.015),
                    "hsv_s": aug_cfg.get("hsv_s", 0.7),
                    "hsv_v": aug_cfg.get("hsv_v", 0.4),
                    "degrees": aug_cfg.get("degrees", 0.0),
                    "translate": aug_cfg.get("translate", 0.1),
                    "scale": aug_cfg.get("scale", 0.5),
                    "mosaic": aug_cfg.get("mosaic", 1.0),
                    "mixup": aug_cfg.get("mixup", 0.0),
                }
            )

        # Enable W&B if requested
        if use_wandb:
            wandb_cfg = self.config.get("logging", {}).get("wandb", {})
            if wandb_cfg.get("enabled"):
                train_args["project"] = wandb_cfg.get("project", "deeplague-2025")

        # Start training
        try:
            results = self.model.train(**train_args)

            # Save final model
            self.save_checkpoint("final")

            # Save training summary
            self._save_training_summary(results)

            print(f"\n{'='*60}")
            print(f"Training Complete!")
            print(f"  Best mAP@0.5: {self.best_map:.4f}")
            print(f"  Model saved to: {self.run_dir}")
            print(f"{'='*60}\n")

            return {"success": True, "results": results, "run_dir": str(self.run_dir)}

        except Exception as e:
            print(f"\n❌ Training failed: {str(e)}")
            return {"success": False, "error": str(e)}

    def validate(self, data_yaml: str, **kwargs) -> Dict[str, Any]:
        """
        Validate the model.

        Args:
            data_yaml: Path to dataset YAML
            **kwargs: Additional validation arguments

        Returns:
            Validation metrics
        """
        print(f"Running validation...")
        metrics = self.model.val(data=data_yaml, **kwargs)

        # Extract key metrics
        results = {
            "map50": float(metrics.box.map50),
            "map": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        }

        print(f"Validation Results:")
        print(f"  mAP@0.5: {results['map50']:.4f}")
        print(f"  mAP@0.5:0.95: {results['map']:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall: {results['recall']:.4f}")

        return results

    def save_checkpoint(self, name: str = "checkpoint"):
        """Save model checkpoint"""
        checkpoint_path = self.run_dir / f"{name}.pt"
        self.model.save(str(checkpoint_path))
        print(f"✓ Checkpoint saved: {checkpoint_path}")

    def _save_training_summary(self, results: Any):
        """Save training summary as JSON"""
        summary = {
            "model_type": self.model_type,
            "run_dir": str(self.run_dir),
            "timestamp": datetime.now().isoformat(),
            "best_map": self.best_map,
            "config": self.config.get("training", {}),
        }

        summary_path = self.run_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"✓ Summary saved: {summary_path}")

    def export_model(
        self, format: str = "onnx", half: bool = False, **kwargs
    ) -> str:
        """
        Export model to different format.

        Args:
            format: Export format (onnx, torchscript, tensorrt)
            half: Use FP16 precision
            **kwargs: Additional export arguments

        Returns:
            Path to exported model
        """
        print(f"Exporting model to {format}...")
        export_path = self.model.export(format=format, half=half, **kwargs)
        print(f"✓ Model exported: {export_path}")
        return export_path
