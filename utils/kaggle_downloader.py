# =============================================================================
# utils/kaggle_downloader.py
# Handles Kaggle API authentication and dataset downloading
# =============================================================================

import os
import shutil
from pathlib import Path


def setup_kaggle_credentials(kaggle_json_path: str = None):
    """
    Sets up Kaggle API credentials.
    Priority:
      1. Explicit path passed to this function
      2. KAGGLE_JSON env var pointing to a path
      3. ~/.kaggle/kaggle.json (default Kaggle location)
    """
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    target = kaggle_dir / "kaggle.json"

    source = kaggle_json_path or os.environ.get("KAGGLE_JSON")
    if source and Path(source).exists():
        shutil.copy(source, target)
        target.chmod(0o600)
        print(f"  ✅ Kaggle credentials copied from: {source}")
        return

    if target.exists():
        target.chmod(0o600)
        print(f"  ✅ Kaggle credentials found at: {target}")
        return

    raise FileNotFoundError(
        "\n  ❌ kaggle.json not found!\n"
        "  Options:\n"
        "    1. Place kaggle.json in ~/.kaggle/kaggle.json\n"
        "    2. Set env var: KAGGLE_JSON=/path/to/kaggle.json\n"
        "    3. Pass path directly to setup_kaggle_credentials()\n"
        "  Get your API key: https://www.kaggle.com/settings → API → Create New Token"
    )


def download_dataset(slug: str, download_dir: str, unzip: bool = True) -> str:
    """Downloads a Kaggle dataset by slug (owner/dataset-name)."""
    try:
        import kaggle  # noqa: F401
    except ImportError:
        raise ImportError("Run: pip install kaggle")

    os.makedirs(download_dir, exist_ok=True)
    print(f"  📥 Downloading: {slug}  →  {download_dir}")
    os.system(
        f"kaggle datasets download -d {slug} -p {download_dir}"
        + (" --unzip" if unzip else "")
    )
    print(f"  ✅ Download complete: {slug}")
    return download_dir


def download_all_datasets(dataset_slugs: dict, base_dir: str):
    """Downloads all datasets; skips if already present."""
    for name, slug in dataset_slugs.items():
        dest = os.path.join(base_dir, name)
        if os.path.exists(dest) and len(os.listdir(dest)) > 0:
            print(f"  ⏭  {name.upper()} already downloaded — skipping.")
        else:
            download_dataset(slug, dest)
