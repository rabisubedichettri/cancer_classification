# =============================================================================
# data/preprocessing.py
# Dataset-specific and general image preprocessing functions
# =============================================================================

import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms
from config.config import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD


# ─── General transforms ───────────────────────────────────────────────────────

def get_train_transform() -> transforms.Compose:
    """Augmentation-heavy transform for training split."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_test_transform() -> transforms.Compose:
    """Minimal transform for validation and test splits."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ─── Dataset-specific preprocessing ──────────────────────────────────────────

def remove_hair(img_pil: Image.Image) -> Image.Image:
    """
    Black-hat morphological operation to remove hair artefacts
    from dermoscopy images (skin lesion dataset).
    """
    img = np.array(img_pil.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, thresh = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    result = cv2.inpaint(img, thresh, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return Image.fromarray(result)


def apply_clahe(img_pil: Image.Image) -> Image.Image:
    """CLAHE contrast-limited adaptive histogram equalisation for skin images."""
    img = np.array(img_pil.convert("RGB"))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(result)


def preprocess_skin(img_pil: Image.Image) -> Image.Image:
    """Combined skin lesion preprocessing: hair removal + CLAHE."""
    try:
        img_pil = remove_hair(img_pil)
        img_pil = apply_clahe(img_pil)
    except Exception:
        pass  # Fall back to original image on failure
    return img_pil


def preprocess_lung(img_pil: Image.Image) -> Image.Image:
    """
    Lung CT preprocessing: intensity windowing (1–99 percentile)
    + Gaussian denoising.
    """
    try:
        img = np.array(img_pil.convert("L"), dtype=np.float32)
        lo, hi = np.percentile(img, 1), np.percentile(img, 99)
        img = np.clip(img, lo, hi)
        img = ((img - lo) / (hi - lo + 1e-6) * 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img_pil = Image.fromarray(img).convert("RGB")
    except Exception:
        pass
    return img_pil


def preprocess_breast(img_pil: Image.Image) -> Image.Image:
    """
    Breast histopathology preprocessing: simple colour normalisation
    (Macenko method stub — extend with staintools for full implementation).
    """
    try:
        img = np.array(img_pil.convert("RGB"), dtype=np.float32)
        for c in range(3):
            channel = img[:, :, c]
            lo, hi = np.percentile(channel, 1), np.percentile(channel, 99)
            img[:, :, c] = np.clip((channel - lo) / (hi - lo + 1e-6) * 255, 0, 255)
        img_pil = Image.fromarray(img.astype(np.uint8))
    except Exception:
        pass
    return img_pil


# ─── Preprocessing function registry ─────────────────────────────────────────

PREPROCESS_FNS = {
    "breast": preprocess_breast,
    "skin":   preprocess_skin,
    "lung":   preprocess_lung,
}
