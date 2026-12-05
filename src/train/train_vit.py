"""
Phase 4: Train the Vision Transformer classifier on the Nickparvar 4-class dataset.

Usage:
    python -m src.train.train_vit --config configs/vit_classifier.yaml

See src/train/classifier_trainer.py for the training protocol (layer-wise LR decay,
Mixup and random erasing come from configs/vit_classifier.yaml).
"""
from src.train.classifier_trainer import main

if __name__ == "__main__":
    main("vit", "configs/vit_classifier.yaml")
