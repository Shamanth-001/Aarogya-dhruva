"""
Download real datasets for Aarogya-Dhruva project.
=====================================================
Downloads:
  1. UCI Maternal Health Risk Dataset (direct from UCI repository)
  2. Anemia Eye Conjunctiva Dataset (via Kaggle API)
  
Usage:
  python scripts/download_datasets.py --kaggle-user YOUR_USERNAME --kaggle-key YOUR_KEY
  
  Or set environment variables:
    KAGGLE_USERNAME=your_username
    KAGGLE_KEY=your_key
"""

import argparse
import csv
import io
import json
import os
import sys
import zipfile
from pathlib import Path
from urllib import request, error

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


# ──────────────────────────────────────────────────────────────────────
# 1. UCI Maternal Health Risk Dataset
# ──────────────────────────────────────────────────────────────────────
UCI_URL = "https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip"
UCI_BACKUP_URL = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/maternal_health_risk.csv"


def download_maternal_health_risk():
    """Download the UCI Maternal Health Risk dataset."""
    dest_dir = DATA_DIR / "maternal_health_risk"
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / "maternal_health_risk.csv"

    if csv_path.exists():
        # Count rows
        with open(csv_path, "r") as f:
            rows = sum(1 for _ in f) - 1
        print(f"  ✅ Already downloaded: {csv_path} ({rows} records)")
        return True

    print("  📥 Downloading UCI Maternal Health Risk dataset...")

    # Try the UCI zip first
    try:
        print(f"     Trying UCI archive: {UCI_URL}")
        req = request.Request(UCI_URL, headers={"User-Agent": "Mozilla/5.0"})
        resp = request.urlopen(req, timeout=30)
        zip_data = resp.read()

        with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
            # Find the CSV inside
            csv_files = [n for n in zf.namelist() if n.endswith(".csv")]
            if csv_files:
                with zf.open(csv_files[0]) as src, open(csv_path, "wb") as dst:
                    dst.write(src.read())
                print(f"  ✅ Extracted to: {csv_path}")
                return True
    except Exception as e:
        print(f"     ⚠️  UCI direct download failed: {e}")

    # Fallback: try raw CSV URL
    try:
        print(f"     Trying fallback URL...")
        req = request.Request(UCI_BACKUP_URL, headers={"User-Agent": "Mozilla/5.0"})
        resp = request.urlopen(req, timeout=30)
        with open(csv_path, "wb") as f:
            f.write(resp.read())
        print(f"  ✅ Downloaded to: {csv_path}")
        return True
    except Exception as e:
        print(f"     ⚠️  Fallback also failed: {e}")

    # If both fail, create a manual download instruction
    print("  ❌ Automatic download failed. Please download manually:")
    print(f"     1. Go to: https://www.kaggle.com/datasets/csafrit2/maternal-health-risk-data-set")
    print(f"     2. Download the CSV file")
    print(f"     3. Save it to: {csv_path}")
    return False


# ──────────────────────────────────────────────────────────────────────
# 2. Kaggle Anemia Eye Conjunctiva Dataset
# ──────────────────────────────────────────────────────────────────────
KAGGLE_ANEMIA_DATASET = "saurav2107/detecting-anaemia-with-deep-learning"
KAGGLE_ANEMIA_ALT = "shahzaibwaseem/conjunctiva-eye-images-dataset"


def setup_kaggle_credentials(username: str, key: str):
    """Set up Kaggle API credentials."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    cred_path = kaggle_dir / "kaggle.json"
    
    creds = {"username": username, "key": key}
    with open(cred_path, "w") as f:
        json.dump(creds, f)
    
    # Set permissions (on Unix)
    try:
        os.chmod(cred_path, 0o600)
    except Exception:
        pass  # Windows doesn't support chmod the same way
    
    print(f"  ✅ Kaggle credentials saved to: {cred_path}")


def download_anemia_eyes(username: str = None, key: str = None):
    """Download the anemia eye conjunctiva dataset from Kaggle."""
    dest_dir = DATA_DIR / "anemia_eyes"
    
    # Check if we already have images
    anemic_count = len(list((dest_dir / "anemic").glob("*.*")))
    non_anemic_count = len(list((dest_dir / "non_anemic").glob("*.*")))
    
    if anemic_count > 0 and non_anemic_count > 0:
        print(f"  ✅ Already have eye images: {anemic_count} anemic, {non_anemic_count} non-anemic")
        return True
    
    # Set up credentials if provided
    if username and key:
        setup_kaggle_credentials(username, key)
    
    try:
        import kaggle
        print(f"  📥 Downloading anemia eye dataset from Kaggle: {KAGGLE_ANEMIA_DATASET}")
        
        download_dir = dest_dir / "_download"
        download_dir.mkdir(exist_ok=True)
        
        try:
            kaggle.api.authenticate()
            kaggle.api.dataset_download_files(
                KAGGLE_ANEMIA_DATASET,
                path=str(download_dir),
                unzip=True
            )
            print(f"  ✅ Downloaded and extracted to: {download_dir}")
        except Exception as e:
            print(f"  ⚠️  Primary dataset failed: {e}")
            print(f"  📥 Trying alternative dataset: {KAGGLE_ANEMIA_ALT}")
            kaggle.api.dataset_download_files(
                KAGGLE_ANEMIA_ALT,
                path=str(download_dir),
                unzip=True
            )
            print(f"  ✅ Downloaded alternative dataset to: {download_dir}")

        # Organize images into anemic/non_anemic folders
        organize_eye_images(download_dir, dest_dir)
        return True
        
    except ImportError:
        print("  ❌ kaggle package not installed. Run: pip install kaggle")
        return False
    except Exception as e:
        print(f"  ❌ Kaggle download failed: {e}")
        print("  📋 Manual download instructions:")
        print(f"     1. Go to: https://www.kaggle.com/datasets/{KAGGLE_ANEMIA_DATASET}")
        print(f"     2. Download and extract the zip")
        print(f"     3. Put anemic images in: {dest_dir / 'anemic'}")
        print(f"     4. Put non-anemic images in: {dest_dir / 'non_anemic'}")
        return False


def organize_eye_images(download_dir: Path, dest_dir: Path):
    """Organize downloaded images into anemic/non_anemic folders."""
    import shutil
    
    anemic_dir = dest_dir / "anemic"
    non_anemic_dir = dest_dir / "non_anemic"
    anemic_dir.mkdir(exist_ok=True)
    non_anemic_dir.mkdir(exist_ok=True)
    
    moved = 0
    for root, dirs, files in os.walk(download_dir):
        root_lower = root.lower()
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                src = Path(root) / f
                # Determine category from folder name
                if "anemic" in root_lower and "non" not in root_lower:
                    shutil.copy2(src, anemic_dir / f)
                    moved += 1
                elif "non" in root_lower or "healthy" in root_lower or "normal" in root_lower:
                    shutil.copy2(src, non_anemic_dir / f)
                    moved += 1
                elif "anemia" in root_lower or "positive" in root_lower:
                    shutil.copy2(src, anemic_dir / f)
                    moved += 1
                else:
                    # Default: try to infer from filename
                    if "anemic" in f.lower() or "positive" in f.lower():
                        shutil.copy2(src, anemic_dir / f)
                    else:
                        shutil.copy2(src, non_anemic_dir / f)
                    moved += 1
    
    anemic_count = len(list(anemic_dir.glob("*.*")))
    non_anemic_count = len(list(non_anemic_dir.glob("*.*")))
    print(f"  📁 Organized {moved} images: {anemic_count} anemic, {non_anemic_count} non-anemic")


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Download real datasets for Aarogya-Dhruva")
    parser.add_argument("--kaggle-user", type=str, default=os.environ.get("KAGGLE_USERNAME", ""),
                        help="Kaggle username")
    parser.add_argument("--kaggle-key", type=str, default=os.environ.get("KAGGLE_KEY", ""),
                        help="Kaggle API key")
    parser.add_argument("--skip-kaggle", action="store_true",
                        help="Skip Kaggle datasets (only download UCI)")
    args = parser.parse_args()

    print("=" * 60)
    print("  AAROGYA-DHRUVA — Real Dataset Downloader")
    print("=" * 60)

    print("\n📊 Step 1: UCI Maternal Health Risk Dataset")
    download_maternal_health_risk()

    if not args.skip_kaggle:
        print("\n👁️  Step 2: Anemia Eye Conjunctiva Dataset (Kaggle)")
        download_anemia_eyes(args.kaggle_user, args.kaggle_key)
    else:
        print("\n👁️  Step 2: Skipped Kaggle datasets")

    print("\n✅ Dataset download complete!")
    print(f"   Data directory: {DATA_DIR}")


if __name__ == "__main__":
    main()
