import os
import numpy as np
import torch
from PIL import Image

def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU  : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return device

def setup_dirs(*paths: str):
    for path in paths:
        os.makedirs(path, exist_ok=True)

def count_parameters(model) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}

def create_demo_dataset(root, class_names, n_per_class=60, img_size=(224, 224)):
    import shutil
    if os.path.exists(root):
        shutil.rmtree(root)
    for cls in class_names:
        cls_dir = os.path.join(root, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(n_per_class):
            arr = np.random.randint(0, 255, (*img_size, 3), dtype=np.uint8)
            Image.fromarray(arr).save(os.path.join(cls_dir, f"{cls}_{i:04d}.png"))
    print(f"Demo dataset → {root} ({len(class_names)} classes × {n_per_class} images)")