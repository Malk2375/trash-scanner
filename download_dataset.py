# Script utilitaire pour télécharger et organiser TrashNet
# Télécharge le zip depuis GitHub (source originale de TrashNet)
# Usage : python download_dataset.py

import os
import zipfile
import urllib.request
import shutil
from pathlib import Path

OUTPUT_DIR = Path("data/trashnet")
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# URL du zip TrashNet (dataset-resized = images 512x384, ~50 Mo)
ZIP_URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
ZIP_PATH = Path("data/dataset-resized.zip")

def show_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        bar = '#' * int(pct / 2)
        print(f"\r  [{bar:<50}] {pct:.0f}%  ({downloaded//1024//1024} Mo / {total_size//1024//1024} Mo)", end='', flush=True)

def download():
    Path("data").mkdir(exist_ok=True)
    for cls in CLASSES:
        (OUTPUT_DIR / cls).mkdir(parents=True, exist_ok=True)

    print(f"Téléchargement de TrashNet depuis GitHub...")
    print(f"  URL : {ZIP_URL}")
    urllib.request.urlretrieve(ZIP_URL, ZIP_PATH, reporthook=show_progress)
    print()

    print("Extraction du zip...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall("data/")

    # Le zip extrait dans data/dataset-resized/{classe}/
    extracted = Path("data/dataset-resized")
    if extracted.exists():
        print("Organisation des images dans data/trashnet/...")
        total = 0
        for cls in CLASSES:
            src = extracted / cls
            dst = OUTPUT_DIR / cls
            if src.exists():
                count = 0
                for img in src.iterdir():
                    shutil.copy2(img, dst / img.name)
                    count += 1
                total += count
                print(f"  {cls}: {count} images")
        shutil.rmtree(extracted)
        print(f"\nTotal : {total} images dans {OUTPUT_DIR.resolve()}")
    else:
        print(f"ERREUR : dossier extrait introuvable. Contenu de data/ :")
        for f in Path("data").iterdir():
            print(f"  {f}")

    ZIP_PATH.unlink(missing_ok=True)
    print("Dataset prêt.")

if __name__ == "__main__":
    download()
