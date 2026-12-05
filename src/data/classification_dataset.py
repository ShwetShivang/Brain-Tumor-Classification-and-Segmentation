import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Callable, Optional, Tuple, Dict, List
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.data.dedup import DEFAULT_RADIUS, fingerprints, group_duplicates, nearest_distance

DEFAULT_TRAIN_AUGMENTATION = {
    "horizontal_flip": 0.5, "vertical_flip": 0.0, "rotation_limit": 15, "scale_limit": 0.1,
    "translate_limit": 0.05, "brightness_limit": 0.2, "contrast_limit": 0.2, "random_erasing": 0.0,
}


def train_transform(image_size: int, augmentation: Optional[dict] = None):
    """Training augmentation built from the ``augmentation.train`` block of a config.

    Keys: horizontal_flip / vertical_flip (probabilities), rotation_limit (degrees),
    scale_limit and translate_limit (fractions), brightness_limit / contrast_limit,
    random_erasing (probability of cutting out patches). Missing keys use
    DEFAULT_TRAIN_AUGMENTATION. ImageNet normalization always follows, matching
    ``evaluation_transform``.
    """
    aug = {**DEFAULT_TRAIN_AUGMENTATION, **(augmentation or {})}
    steps = [A.Resize(image_size, image_size)]
    if aug["horizontal_flip"]:
        steps.append(A.HorizontalFlip(p=aug["horizontal_flip"]))
    if aug["vertical_flip"]:
        steps.append(A.VerticalFlip(p=aug["vertical_flip"]))
    if aug["rotation_limit"] or aug["scale_limit"] or aug["translate_limit"]:
        steps.append(A.Affine(rotate=(-aug["rotation_limit"], aug["rotation_limit"]),
                              scale=(1 - aug["scale_limit"], 1 + aug["scale_limit"]),
                              translate_percent=(-aug["translate_limit"], aug["translate_limit"]),
                              border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.7))
    if aug["brightness_limit"] or aug["contrast_limit"]:
        steps.append(A.RandomBrightnessContrast(brightness_limit=aug["brightness_limit"],
                                                contrast_limit=aug["contrast_limit"], p=0.5))
    if aug["random_erasing"]:
        steps.append(A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.05, 0.15),
                                     hole_width_range=(0.05, 0.15), fill=0, p=aug["random_erasing"]))
    steps += [A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()]
    return A.Compose(steps)


def evaluation_transform(image_size: int):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


class BrainTumorClassificationDataset(Dataset):
    """
    PyTorch Dataset for the Nickparvar 4-class brain tumor classification dataset.
    Classes: glioma (0), meningioma (1), notumor (2), pituitary (3).
    """

    class_to_idx = {
        'glioma': 0,
        'meningioma': 1,
        'notumor': 2,
        'pituitary': 3
    }
    
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    def __init__(
        self,
        root_dir: str | Path,
        split: str = 'train',
        transform: Optional[Callable] = None,
        image_size: int = 224,
        val_ratio: float = 0.15,
        seed: int = 42,
        group_split: bool = True,
        dedup_radius: int = DEFAULT_RADIUS,
        exclude_train_near_duplicates: bool = False,
    ):
        """
        Args:
            root_dir: Root directory of the dataset containing 'Training' and 'Testing' folders.
            split: 'train', 'val', or 'test'.
            transform: Albumentations transforms to apply. If None, default transforms are applied.
            image_size: Target image size.
            val_ratio: Ratio of training data to use for validation.
            seed: Random seed for splitting.
            group_split: Keep exact and near-duplicate Training images on the same side of the
                train/val split (see ``src.data.dedup``). False restores the old per-image split.
            dedup_radius: dHash Hamming radius for near-duplicates.
            exclude_train_near_duplicates: For split='test', drop Testing images that have an
                exact or near-duplicate in Training.
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.image_size = image_size
        self.group_split = group_split
        self.dedup_radius = dedup_radius
        self.excluded_near_duplicates = 0

        if split not in ['train', 'val', 'test']:
            raise ValueError("Split must be one of 'train', 'val', or 'test'")

        self.samples = self._load_samples(val_ratio, seed)
        if split == 'test' and exclude_train_near_duplicates:
            flags = self.train_near_duplicate_flags()
            self.excluded_near_duplicates = int(flags.sum())
            self.samples = [s for s, dup in zip(self.samples, flags) if not dup]

        if self.transform is None:
            self.transform = self._get_default_transform(split)

    def _folder_samples(self, folder: str) -> List[Tuple[Path, int]]:
        samples = []
        base_dir = self.root_dir / folder
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = base_dir / class_name
            # Some dataset copies capitalize the class folders.
            if not class_dir.exists():
                class_dir = base_dir / class_name.capitalize()
            if class_dir.exists():
                for img_path in sorted(class_dir.glob('*.*')):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        samples.append((img_path, class_idx))
        return samples

    def _load_samples(self, val_ratio: float, seed: int) -> List[Tuple[Path, int]]:
        if self.split == 'test':
            return self._folder_samples('Testing')

        all_train_samples = self._folder_samples('Training')
        rng = np.random.RandomState(seed)  # local RNG: does not reseed NumPy globally
        val_size = int(len(all_train_samples) * val_ratio)

        if not self.group_split:
            order = rng.permutation(len(all_train_samples))
            shuffled = [all_train_samples[i] for i in order]
            return shuffled[val_size:] if self.split == 'train' else shuffled[:val_size]

        # Duplicate-grouped split: whole groups go to validation until it holds val_size images,
        # so no validation image has an exact or near-duplicate in the training split.
        shas, hashes = fingerprints([p for p, _ in all_train_samples])
        groups = group_duplicates(shas, hashes, self.dedup_radius)
        val_idx = set()
        for g in rng.permutation(len(groups)):
            if len(val_idx) >= val_size:
                break
            val_idx.update(groups[g])
        wanted = (lambda i: i in val_idx) if self.split == 'val' else (lambda i: i not in val_idx)
        return [s for i, s in enumerate(all_train_samples) if wanted(i)]

    def train_near_duplicate_flags(self) -> np.ndarray:
        """For each sample, True if an exact or near-duplicate exists in the Training folder."""
        train_paths = [p for p, _ in self._folder_samples('Training')]
        train_shas, train_hashes = fingerprints(train_paths)
        shas, hashes = fingerprints([p for p, _ in self.samples])
        exact = set(train_shas)
        distance = nearest_distance(hashes, train_hashes)
        return np.array([sha in exact or d <= self.dedup_radius for sha, d in zip(shas, distance)], dtype=bool)

    def _get_default_transform(self, split: str) -> Callable:
        if split == 'train':
            return train_transform(self.image_size)
        return evaluation_transform(self.image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Read image using OpenCV
        image = cv2.imread(str(img_path))
        if image is None:
            raise RuntimeError(f"Could not read image: {img_path}")
            
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        return image, label

    def get_sample_count_per_class(self) -> Dict[str, int]:
        """Returns the number of samples for each class in the current split."""
        counts = {k: 0 for k in self.class_to_idx.keys()}
        for _, label_idx in self.samples:
            class_name = self.idx_to_class[label_idx]
            counts[class_name] += 1
        return counts

    def get_class_weights(self) -> torch.Tensor:
        """Computes class weights for handling class imbalance using inverse frequency."""
        counts = self.get_sample_count_per_class()
        total_samples = len(self.samples)
        
        weights = []
        for i in range(len(self.class_to_idx)):
            class_name = self.idx_to_class[i]
            count = counts[class_name]
            # Add small epsilon to prevent division by zero
            weight = total_samples / (len(self.class_to_idx) * max(count, 1))
            weights.append(weight)
            
        return torch.tensor(weights, dtype=torch.float32)
