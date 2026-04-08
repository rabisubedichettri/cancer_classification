# =============================================================================
# fix_datasets.py
# Run this ONCE from your project root:
#     python fix_datasets.py
#
# What it does:
#   BREAST  -- walks BreaKHis_v1/.../benign/** and malignant/**
#              copies all images into flat breast_fixed/benign/ and malignant/
#   SKIN    -- reads HAM10000_metadata.csv, sorts images by diagnosis label
#              into skin_fixed/mel/  nv/  bcc/  akiec/  bkl/  df/  vasc/
#   LUNG    -- already correct, just verifies and prints image counts
#
# After running, update config.py DATASET_ROOTS with the printed paths
# then run:  python main.py --no-download
# =============================================================================

import os
import csv
import shutil

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets')


# =============================================================================
# BREAST
# =============================================================================

def fix_breast():
    print('\n' + '='*60)
    print('  BREAST')
    print('='*60)

    breast_base = os.path.join(DATASETS_DIR, 'breast')
    src_root = None

    # Auto-find the folder that directly contains benign and malignant
    for dirpath, dirnames, _ in os.walk(breast_base):
        if 'benign' in dirnames and 'malignant' in dirnames:
            src_root = dirpath
            print(f'  Found source root: {src_root}')
            break

    if src_root is None:
        print(f'  [ERR] Could not find benign/malignant folders under {breast_base}')
        return None

    dest_root = os.path.join(DATASETS_DIR, 'breast_fixed')
    if os.path.exists(dest_root):
        shutil.rmtree(dest_root)

    for top_class in ['benign', 'malignant']:
        top_src = os.path.join(src_root, top_class)
        top_dst = os.path.join(dest_root, top_class)
        os.makedirs(top_dst, exist_ok=True)
        count = 0
        for dirpath, _, filenames in os.walk(top_src):
            for fn in filenames:
                if fn.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                    src_file = os.path.join(dirpath, fn)
                    rel = os.path.relpath(dirpath, top_src).replace(os.sep, '_')
                    dst_fn   = f'{rel}__{fn}' if rel != '.' else fn
                    shutil.copy2(src_file, os.path.join(top_dst, dst_fn))
                    count += 1
        print(f'  {top_class:<12}: {count:>6} images')

    print(f'\n  [OK] breast_fixed ready at: {dest_root}')
    print(f'  Set in config.py:  "breast": r"{dest_root}",')
    return dest_root


# =============================================================================
# SKIN
# =============================================================================

def fix_skin():
    print('\n' + '='*60)
    print('  SKIN')
    print('='*60)

    skin_root = os.path.join(DATASETS_DIR, 'skin')
    dest_root = os.path.join(DATASETS_DIR, 'skin_fixed')

    # Find metadata CSV
    meta_csv = None
    for dp, _, fnames in os.walk(skin_root):
        for fn in fnames:
            if fn.endswith('.csv'):
                meta_csv = os.path.join(dp, fn)
                print(f'  Found CSV: {meta_csv}')
                break
        if meta_csv:
            break

    if not meta_csv:
        print('  [ERR] HAM10000_metadata.csv not found in datasets/skin/')
        return None

    # Collect all images from both parts
    all_images = {}
    for dp, _, fnames in os.walk(skin_root):
        for fn in fnames:
            if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_id = os.path.splitext(fn)[0]
                all_images[img_id] = os.path.join(dp, fn)
    print(f'  Found {len(all_images):,} images across all parts')

    # Read labels
    label_map = {}
    with open(meta_csv, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            img_id = row.get('image_id', '').strip()
            label  = row.get('dx', '').strip().lower()
            if img_id and label:
                label_map[img_id] = label
    print(f'  Found {len(label_map):,} labelled entries in CSV')

    # Copy into class folders
    if os.path.exists(dest_root):
        shutil.rmtree(dest_root)
    os.makedirs(dest_root)

    counts, missing = {}, 0
    for img_id, label in label_map.items():
        if img_id not in all_images:
            missing += 1
            continue
        cls_dir = os.path.join(dest_root, label)
        os.makedirs(cls_dir, exist_ok=True)
        ext = os.path.splitext(all_images[img_id])[1]
        shutil.copy2(all_images[img_id], os.path.join(cls_dir, img_id + ext))
        counts[label] = counts.get(label, 0) + 1

    print(f'  [OK] Skin organised:')
    total = 0
    for cls, cnt in sorted(counts.items()):
        print(f'       {cls:<10}: {cnt:>5} images')
        total += cnt
    print(f'       TOTAL     : {total:>5} images')
    if missing:
        print(f'       (skipped {missing} with no matching image)')

    print(f'\n  [OK] skin_fixed ready at: {dest_root}')
    print(f'  Set in config.py:  "skin": r"{dest_root}",')
    return dest_root


# =============================================================================
# LUNG
# =============================================================================

def fix_lung():
    print('\n' + '='*60)
    print('  LUNG')
    print('='*60)

    lung_root = os.path.join(DATASETS_DIR, 'lung')
    classes   = ['lung_aca', 'lung_n', 'lung_scc']
    total     = 0
    ok        = True

    for cls in classes:
        cls_dir = os.path.join(lung_root, cls)
        if not os.path.exists(cls_dir):
            print(f'  [ERR] Missing folder: {cls_dir}')
            ok = False
            continue
        imgs = [f for f in os.listdir(cls_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f'  {cls:<12}: {len(imgs):>6} images')
        total += len(imgs)
        if len(imgs) == 0:
            ok = False

    if ok:
        print(f'  TOTAL       : {total:>6} images')
        print(f'\n  [OK] Lung already correct at: {lung_root}')
        print(f'  Set in config.py:  "lung": r"{lung_root}",')
        return lung_root
    else:
        print('  [ERR] Lung class folders are empty. Re-download the dataset.')
        return None


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    print('Dataset Fix Script')
    print('='*60)
    print(f'Datasets dir: {DATASETS_DIR}')

    breast_path = fix_breast()
    skin_path   = fix_skin()
    lung_path   = fix_lung()

    print('\n\n' + '='*60)
    print('  DONE — paste this into config.py DATASET_ROOTS:')
    print('='*60)
    print()
    print('DATASET_ROOTS = {')
    print(f'    "breast": r"{breast_path or "FAILED"}",')
    print(f'    "skin":   r"{skin_path   or "FAILED"}",')
    print(f'    "lung":   r"{lung_path   or "FAILED"}",')
    print('}')
    print()
    print('Then run:  python main.py --no-download')
    print('='*60)