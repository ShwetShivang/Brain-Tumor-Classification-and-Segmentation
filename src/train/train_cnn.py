"""
Phase 1: Train the CNN classifier (EfficientNet-B0) on the Nickparvar 4-class dataset.

Usage:
    python -m src.train.train_cnn --config configs/cnn_classifier.yaml
    python -m src.train.train_cnn --name cnn_candidate --checkpoint-dir checkpoints/candidates

See src/train/classifier_trainer.py for the training protocol.
"""
from src.train.classifier_trainer import main

if __name__ == "__main__":
    main("cnn", "configs/cnn_classifier.yaml")
