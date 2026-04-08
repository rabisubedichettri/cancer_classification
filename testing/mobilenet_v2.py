# =============================================================================
# testing/mobilenet_v2.py
# Test MobileNetV2 on images inside testing/data/<dataset>/
#
# Usage:
#   python mobilenet_v2.py breast
#   python mobilenet_v2.py skin
#   python mobilenet_v2.py lung
#
# Just drop images into testing/data/breast/ (no subfolders needed)
# =============================================================================

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from PIL import Image
import torchvision.transforms as transforms

from config.config     import CHECKPOINT_DIR, IMAGENET_MEAN, IMAGENET_STD
from models.cnn_models import build_model

# ── Config ────────────────────────────────────────────────────────────────────
ARCH = "mobilenet_v2"

CLASSES = {
    "breast": ["benign", "malignant"],
    "skin":   ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"],
    "lung":   ["lung_aca", "lung_n", "lung_scc"],
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

# ── Transform (same as val/test in main pipeline) ─────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ── Parse argument ────────────────────────────────────────────────────────────
if len(sys.argv) < 2 or sys.argv[1] not in CLASSES:
    print("Usage: python mobilenet_v2.py [breast | skin | lung]")
    sys.exit(1)

DS       = sys.argv[1]
CLS_LIST = CLASSES[DS]

# ── Find images in testing/data/<dataset>/ ────────────────────────────────────
testing_folder = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", DS
)

if not os.path.exists(testing_folder):
    print(f"\n  [ERR] Folder not found: {testing_folder}")
    sys.exit(1)

# Collect all images (flat folder — no subfolders needed)
image_files = []
for root, _, files in os.walk(testing_folder):
    for fn in files:
        if fn.lower().endswith(IMG_EXTENSIONS):
            image_files.append(os.path.join(root, fn))

if not image_files:
    print(f"\n  [ERR] No images found in: {testing_folder}")
    print(f"        Supported formats: {IMG_EXTENSIONS}")
    sys.exit(1)

# ── Load checkpoint ───────────────────────────────────────────────────────────
ckpt_path = os.path.join(CHECKPOINT_DIR, f"{DS}_{ARCH}_best.pth")
if not os.path.exists(ckpt_path):
    print(f"\n  [ERR] Checkpoint not found: {ckpt_path}")
    print(f"        Train first: python main.py --datasets {DS} --archs {ARCH}")
    sys.exit(1)

model = build_model(ARCH, num_classes=len(CLS_LIST))
model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
model.eval()

# ── Run inference on each image ───────────────────────────────────────────────
SEP  = "=" * 60
SEP2 = "-" * 60

print(f"\n{SEP}")
print(f"  Model      : {ARCH.upper()}")
print(f"  Dataset    : {DS.upper()}")
print(f"  Checkpoint : {ckpt_path}")
print(f"  Device     : {DEVICE}")
print(f"  Images     : {len(image_files)} found in {testing_folder}")
print(f"{SEP}")

print(f"\n  Classes this model can predict for {DS.upper()}:")
for i, cls in enumerate(CLS_LIST):
    print(f"    [{i}] {cls}")

print(f"\n{SEP2}")
print(f"  {'Image':<45} {'Predicted Class':<15} {'Confidence':>10}")
print(f"{SEP2}")

results = []

with torch.no_grad():
    for img_path in sorted(image_files):
        try:
            img    = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(DEVICE)
            output = model(tensor)

            # Softmax probabilities
            probs     = torch.softmax(output, dim=1)[0].cpu().numpy()
            pred_idx  = int(probs.argmax())
            pred_cls  = CLS_LIST[pred_idx]
            confidence = probs[pred_idx]

            fname = os.path.basename(img_path)
            # Truncate long filenames
            display_name = fname if len(fname) <= 44 else "..." + fname[-41:]

            print(f"  {display_name:<45} {pred_cls:<15} {confidence*100:>9.2f}%")

            results.append({
                "file":       fname,
                "predicted":  pred_cls,
                "confidence": confidence,
                "probs":      probs,
            })

        except Exception as e:
            print(f"  [ERR] Could not process {os.path.basename(img_path)}: {e}")

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print(f"  SUMMARY — {ARCH.upper()} on {DS.upper()}")
print(f"{SEP}")

# Count predictions per class
class_counts = {cls: 0 for cls in CLS_LIST}
for r in results:
    class_counts[r["predicted"]] += 1

print(f"\n  Total images tested: {len(results)}")
print(f"\n  Prediction breakdown:")
for cls, count in class_counts.items():
    pct = (count / len(results) * 100) if results else 0
    bar = "#" * int(pct / 3)
    print(f"    {cls:<12}: {count:>4} images  ({pct:>5.1f}%)  |{bar}")

if results:
    avg_conf = sum(r["confidence"] for r in results) / len(results)
    print(f"\n  Average confidence : {avg_conf*100:.2f}%")
    most_confident = max(results, key=lambda x: x["confidence"])
    least_confident = min(results, key=lambda x: x["confidence"])
    print(f"  Most confident     : {most_confident['file']}")
    print(f"                       -> {most_confident['predicted']} ({most_confident['confidence']*100:.2f}%)")
    print(f"  Least confident    : {least_confident['file']}")
    print(f"                       -> {least_confident['predicted']} ({least_confident['confidence']*100:.2f}%)")

print(f"\n{SEP}\n")