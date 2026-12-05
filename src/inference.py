"""CNN inference shared by upload and paired-image evaluation."""
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.data.classification_dataset import BrainTumorClassificationDataset, evaluation_transform
from src.models.cnn import BrainTumorCNN

CLASSES = tuple(BrainTumorClassificationDataset.class_to_idx)
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "cnn_best.pth"
MAX_BYTES = 10 * 1024 * 1024


def decode_upload(data):
    if len(data) > MAX_BYTES or not data:
        raise ValueError("Choose a nonempty JPEG or PNG up to 10 MiB.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"} or image.width * image.height > 16000000:
                raise ValueError("Choose a JPEG or PNG of at most 16 megapixels.")
            image.verify()
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, SyntaxError, Image.DecompressionBombError, cv2.error) as exc:
        raise ValueError("Could not decode this image.") from exc
    if pixels is None:
        raise ValueError("Could not decode this image.")
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)


class Classifier:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT):
        self.checkpoint = Path(checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = saved["config"]
        self.architecture = config["model"]["name"]
        self.metadata = {"epoch": saved.get("epoch"), "best_val_f1": saved.get("best_val_f1")}
        self.model = BrainTumorCNN(model_name=config["model"]["name"], num_classes=len(CLASSES), pretrained=False)
        self.model.load_state_dict(saved["model_state_dict"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        size = config.get("datasets", {}).get("nickparvar", {}).get("image_size", 224)
        self.image_size = size
        self.transform = evaluation_transform(size)

    @torch.inference_mode()
    def _logits(self, images):
        batch = torch.stack([self.transform(image=image)["image"] for image in images])
        return self.model(batch.to(self.device))

    def predict(self, images):
        return self._logits(images).argmax(1).cpu().tolist()

    def scores(self, image):
        return self._logits([image]).softmax(1)[0].cpu().tolist()

    def scores_batch(self, images):
        return self._logits(images).softmax(1).cpu().numpy()

    def logits_batch(self, images):
        return self._logits(images).cpu().numpy()

    @torch.inference_mode()
    def noisy_logits(self, image, sigma=2.0, samples=16, seed=0):
        """Logits for copies of the resized image with Gaussian noise (sigma in 8-bit units)."""
        x = self.transform(image=image)["image"].unsqueeze(0)
        mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        noise = torch.randn((samples, *x.shape[1:]), generator=torch.Generator().manual_seed(seed))
        noisy = ((x * std + mean) + sigma / 255 * noise).clamp(0, 1)
        return self.model(((noisy - mean) / std).to(self.device)).cpu().numpy()
