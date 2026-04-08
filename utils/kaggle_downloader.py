# =============================================================================
# utils/kaggle_downloader.py
# Handles Kaggle API authentication, downloading, and auto folder restructuring
#
# Usage from main.py:
#   python main.py --kaggle-key path/to/kaggle.json
#
# What it does automatically:
#   1. Copies kaggle.json to ~/.kaggle/
#   2. Downloads each dataset zip from Kaggle
#   3. Unzips everything
#   4. Finds the correct class subfolders (even if deeply nested)
#   5. Restructures into clean:  datasets/breast/benign/  datasets/breast/malignant/
# =============================================================================

import os
import shutil
import json
from pathlib import Path


# =============================================================================
# Known correct class folder names for each dataset
# Used to find the right level in a deeply nested zip structure
# =============================================================================
EXPECTED_CLASSES = {
    "breast": ["benign", "malignant"],
    "skin":   ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"],
    "lung":   ["lung_aca", "lung_n", "lung_scc"],
}

# Kaggle dataset slugs
KAGGLE_SLUGS = {
    "breast": "ambarish/breakhis",
    "skin":   "kmader/skin-cancer-mnist-ham10000",
    "lung":   "andrewmvd/lung-and-colon-cancer-histopathological-images",
}


# =============================================================================
# Step 1 -- Credentials
# =============================================================================

def setup_kaggle_credentials(kaggle_json_path: str):
    """
    Copy kaggle.json to ~/.kaggle/ so the Kaggle API can authenticate.
    Pass the path to your downloaded kaggle.json file.
    """
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    target = kaggle_dir / "kaggle.json"

    src = Path(kaggle_json_path)
    if not src.exists():
        raise FileNotFoundError(
            f"\n  [ERR] kaggle.json not found at: {kaggle_json_path}\n"
            f"  Get it from: https://www.kaggle.com/settings -> API -> Create New Token"
        )

    shutil.copy(src, target)
    target.chmod(0o600)

    # Validate it has username and key
    with open(target) as f:
        creds = json.load(f)
    if "username" not in creds or "key" not in creds:
        raise ValueError(
            f"  [ERR] kaggle.json is missing 'username' or 'key' fields.\n"
            f"  Re-download it from: https://www.kaggle.com/settings -> API"
        )

    print(f"  [OK] Kaggle credentials set for user: {creds['username']}")


# =============================================================================
# Step 2 -- Download
# =============================================================================

def _download_zip(slug: str, dest_dir: str):
    """Download and unzip a Kaggle dataset into dest_dir."""
    os.makedirs(dest_dir, exist_ok=True)
    print(f"  [DL] Downloading {slug} ...")
    ret = os.system(
        f"kaggle datasets download -d {slug} -p \"{dest_dir}\" --unzip"
    )
    if ret != 0:
        print(f"  [WARN] kaggle CLI returned non-zero for {slug}.")
        print(f"         Check your internet connection and Kaggle credentials.")
    else:
        print(f"  [OK] Download complete: {slug}")


# =============================================================================
# Step 3 -- Auto-find class folders (handles deep nesting)
# =============================================================================

def _find_class_folders(search_root: str, expected_classes: list) -> dict:
    """
    Walk the entire downloaded folder tree and find directories
    whose names match the expected class names.

    Returns: {class_name: absolute_path}
    """
    found = {}
    expected_set = set(c.lower() for c in expected_classes)

    for dirpath, dirnames, filenames in os.walk(search_root):
        folder_name = os.path.basename(dirpath).lower()
        if folder_name in expected_set:
            # Check it actually contains image files
            images = [
                f for f in filenames
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))
            ]
            if images:
                # Use original case from expected_classes
                original_name = next(
                    c for c in expected_classes if c.lower() == folder_name
                )
                if original_name not in found:
                    found[original_name] = dirpath
                    print(f"    Found class '{original_name}': {dirpath} "
                          f"({len(images)} images)")

    return found


# =============================================================================
# Step 4 -- Restructure into clean ImageFolder format
# =============================================================================

def _restructure(raw_dir: str, final_dir: str, class_folders: dict):
    """
    Copy found class folders into final_dir as:
        final_dir/
            class_a/  (images)
            class_b/  (images)

    This is the ImageFolder format PyTorch expects.
    """
    if os.path.exists(final_dir):
        shutil.rmtree(final_dir)
    os.makedirs(final_dir)

    for cls_name, src_path in class_folders.items():
        dst_path = os.path.join(final_dir, cls_name)
        print(f"    Copying {cls_name}/ -> {dst_path}")
        shutil.copytree(src_path, dst_path)

    # Remove the messy raw download folder
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"  [OK] Clean dataset ready at: {final_dir}")


# =============================================================================
# Step 5 -- Handle skin dataset specially (HAM10000 has metadata CSV + 2 image folders)
# =============================================================================

def _restructure_skin(raw_dir: str, final_dir: str):
    """
    HAM10000 skin dataset has images split across two folders
    (HAM10000_images_part_1 and HAM10000_images_part_2) with a metadata CSV
    containing the class labels. This function merges and organises by class.
    """
    import csv

    print("  [INFO] Skin dataset: merging HAM10000 parts and organising by class...")

    # Find all images across both parts
    all_images = {}
    for dirpath, _, filenames in os.walk(raw_dir):
        for fname in filenames:
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_id = os.path.splitext(fname)[0]  # e.g. ISIC_0024306
                all_images[img_id] = os.path.join(dirpath, fname)

    # Find metadata CSV
    meta_csv = None
    for dirpath, _, filenames in os.walk(raw_dir):
        for fname in filenames:
            if fname.endswith('.csv') and 'metadata' in fname.lower():
                meta_csv = os.path.join(dirpath, fname)
                break
        if meta_csv:
            break

    # Also check for HAM10000_metadata.csv
    if not meta_csv:
        for dirpath, _, filenames in os.walk(raw_dir):
            for fname in filenames:
                if fname.endswith('.csv'):
                    meta_csv = os.path.join(dirpath, fname)
                    break
            if meta_csv:
                break

    if not meta_csv:
        print("  [WARN] No metadata CSV found for skin dataset.")
        print("         Falling back to generic class folder search.")
        class_folders = _find_class_folders(raw_dir, EXPECTED_CLASSES["skin"])
        if class_folders:
            _restructure(raw_dir, final_dir, class_folders)
        return

    print(f"    Using metadata: {meta_csv}")

    # Read labels from CSV
    label_map = {}  # image_id -> dx (diagnosis class)
    with open(meta_csv, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row.get('image_id', '').strip()
            label  = row.get('dx', '').strip().lower()
            if img_id and label:
                label_map[img_id] = label

    if not label_map:
        print("  [WARN] Could not read labels from CSV. Check CSV column names.")
        return

    # Organise into class folders
    if os.path.exists(final_dir):
        shutil.rmtree(final_dir)
    os.makedirs(final_dir)

    counts = {}
    missing = 0
    for img_id, label in label_map.items():
        if img_id not in all_images:
            missing += 1
            continue
        cls_dir = os.path.join(final_dir, label)
        os.makedirs(cls_dir, exist_ok=True)
        ext = os.path.splitext(all_images[img_id])[1]
        shutil.copy(all_images[img_id], os.path.join(cls_dir, img_id + ext))
        counts[label] = counts.get(label, 0) + 1

    shutil.rmtree(raw_dir, ignore_errors=True)

    print(f"  [OK] Skin dataset organised:")
    for cls, cnt in sorted(counts.items()):
        print(f"       {cls}: {cnt} images")
    if missing:
        print(f"       (skipped {missing} entries with no matching image file)")


# =============================================================================
# Main public function -- called from main.py
# =============================================================================

def download_and_prepare(ds_name: str, final_dir: str):
    """
    Full pipeline for one dataset:
      download -> unzip -> find classes -> restructure -> clean up

    final_dir is where the clean ImageFolder structure will be placed.
    e.g.  datasets/breast/benign/  datasets/breast/malignant/
    """
    raw_dir = final_dir + "_raw_download"

    print(f"\n  {'='*50}")
    print(f"  Dataset: {ds_name.upper()}")
    print(f"  {'='*50}")

    slug = KAGGLE_SLUGS[ds_name]
    _download_zip(slug, raw_dir)

    if ds_name == "skin":
        _restructure_skin(raw_dir, final_dir)
    else:
        expected = EXPECTED_CLASSES[ds_name]
        print(f"  Searching for class folders: {expected}")
        class_folders = _find_class_folders(raw_dir, expected)

        if not class_folders:
            print(f"  [ERR] Could not find class folders for {ds_name}.")
            print(f"        Expected folders named: {expected}")
            print(f"        Raw download kept at: {raw_dir}")
            print(f"        Manually set DATASET_ROOTS['{ds_name}'] in config.py")
            return

        missing = [c for c in expected if c not in class_folders]
        if missing:
            print(f"  [WARN] Some classes not found: {missing}")

        _restructure(raw_dir, final_dir, class_folders)


def download_all_datasets(dataset_names: list, dataset_roots: dict):
    """
    Download and prepare all requested datasets.
    Skips any dataset whose final_dir already has class subfolders.

    Args:
        dataset_names : list of names e.g. ['breast', 'skin', 'lung']
        dataset_roots : dict mapping name -> final directory path
    """
    for name in dataset_names:
        final_dir = dataset_roots[name]

        # Check if already correctly structured (has class subfolders with images)
        if os.path.exists(final_dir):
            subdirs = [
                d for d in os.listdir(final_dir)
                if os.path.isdir(os.path.join(final_dir, d))
            ]
            if len(subdirs) >= 2:
                # Count images in first subdir
                first_cls = os.path.join(final_dir, subdirs[0])
                images = [
                    f for f in os.listdir(first_cls)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                ]
                if images:
                    print(f"  [SKIP] {name.upper()} already prepared "
                          f"({len(subdirs)} classes). Skipping download.")
                    continue

        download_and_prepare(name, final_dir)

    print("\n  [OK] All datasets ready.")
