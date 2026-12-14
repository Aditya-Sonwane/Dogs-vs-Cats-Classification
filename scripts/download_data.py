"""Download the Oxford-IIIT Pet photos (7,390 cats and dogs) into data/raw/oxford_pets.

    python scripts/download_data.py

Uses git sparse checkout so only the images (~770 MB) are fetched, not the whole repository.
Source: Parkhi, Vedaldi, Zisserman, Jawahar. "Cats and Dogs", CVPR 2012 (CC BY-SA 4.0).
Mirror with the few corrupted original files repaired: github.com/ml4py/dataset-iiit-pet
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/ml4py/dataset-iiit-pet.git"
TARGET = Path(__file__).resolve().parent.parent / "data" / "raw" / "oxford_pets"


def run(*cmd, cwd=None):
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    if shutil.which("git") is None:
        sys.exit("git is required. Install it, or download the images manually (see README).")
    if (TARGET / "images").exists():
        print(f"Already downloaded: {TARGET / 'images'}")
        return
    TARGET.mkdir(parents=True, exist_ok=True)
    tmp = TARGET / "_clone"
    run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(tmp))
    run("git", "sparse-checkout", "set", "images", cwd=tmp)
    shutil.move(str(tmp / "images"), str(TARGET / "images"))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Done: {len(list((TARGET / 'images').glob('*.jpg')))} photos in {TARGET / 'images'}")


if __name__ == "__main__":
    main()
