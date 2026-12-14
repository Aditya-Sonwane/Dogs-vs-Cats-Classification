"""Dataset discovery, splitting and caching.

The loader works with the layouts people usually have:
  1. folders named cat/cats and dog/dogs        (data/raw/train/cats/1.jpg)
  2. file names starting with cat. / dog.       (data/raw/cat.123.jpg, the Kaggle layout)
  3. Oxford-IIIT Pet naming  Breed_12.jpg       (capitalised breed = cat, lower-case = dog)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import CACHE_DIR, CLASSES, IMG_SIZE, SEED, SMALL_SIZE, SPLIT
from .imaging import load_image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CAT_WORDS, DOG_WORDS = {"cat", "cats", "kitten", "kittens"}, {"dog", "dogs", "puppy", "puppies"}


def _folder_rule(path: Path, root: Path):
    for part in path.relative_to(root).parts[:-1]:
        word = part.lower()
        if word in CAT_WORDS:
            return "cat", "cat"
        if word in DOG_WORDS:
            return "dog", "dog"
    return None


def _prefix_rule(path: Path, root: Path):
    m = re.match(r"^(cat|dog)[\s._\-(]", path.name.lower())
    return (m.group(1), m.group(1)) if m else None


def _pets_rule(path: Path, root: Path):
    m = re.match(r"^([A-Za-z]+(?:_[A-Za-z]+)*)_\d+$", path.stem)
    if not m:
        return None
    breed = m.group(1)
    return ("cat" if breed[0].isupper() else "dog"), breed.lower()


def scan_dataset(root: Path) -> pd.DataFrame:
    """Find every image under `root` and label it. Returns columns: path, label (0 cat / 1 dog), group."""
    files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise FileNotFoundError(f"No images found under {root}. See the README for how to get the data.")
    for rule in (_folder_rule, _prefix_rule, _pets_rule):
        labelled = [(p, rule(p, Path(root))) for p in files]
        ok = [(p, r) for p, r in labelled if r]
        if len(ok) >= 0.95 * len(files):
            df = pd.DataFrame({"path": [str(p) for p, _ in ok],
                               "label": [CLASSES.index(r[0]) for _, r in ok],
                               "group": [r[1] for _, r in ok]})
            if df["label"].nunique() == 2:
                return df
    raise ValueError("Could not work out which images are cats and which are dogs. Use folders named "
                     "cats/dogs, or file names that start with cat./dog.")


def add_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Stratified train/val/test split (stratified by breed when known, so every breed is in every split)."""
    df = df.copy()
    strat = df["group"] if df["group"].value_counts().min() >= 3 else df["label"]
    train, rest = train_test_split(df.index, test_size=1 - SPLIT[0], stratify=strat, random_state=SEED)
    val, test = train_test_split(rest, test_size=SPLIT[2] / (SPLIT[1] + SPLIT[2]), stratify=strat[rest],
                                 random_state=SEED)
    df["split"] = "train"
    df.loc[val, "split"] = "val"
    df.loc[test, "split"] = "test"
    return df


def build_cache(df: pd.DataFrame, force: bool = False):
    """Decode every image once into a uint8 array so training never touches the disk again."""
    CACHE_DIR.mkdir(exist_ok=True)
    f224, f128, meta = CACHE_DIR / "images_224.npy", CACHE_DIR / f"images_{SMALL_SIZE}.npy", CACHE_DIR / "meta.csv"
    if f224.exists() and f128.exists() and meta.exists() and not force:
        cached = pd.read_csv(meta)
        if len(cached) == len(df) and (cached["path"] == df["path"]).all():
            return cached
    n = len(df)
    x = np.lib.format.open_memmap(f224, mode="w+", dtype=np.uint8, shape=(n, IMG_SIZE, IMG_SIZE, 3))
    for i, p in enumerate(df["path"]):                  # written straight to disk: never holds all photos in RAM
        x[i] = load_image(p, IMG_SIZE)
    x.flush()
    del x
    import tensorflow as tf  # only needed for training
    x = np.load(f224, mmap_mode="r")
    small = np.empty((n, SMALL_SIZE, SMALL_SIZE, 3), dtype=np.uint8)
    for i in range(0, n, 256):
        resized = tf.image.resize(np.asarray(x[i:i + 256]), (SMALL_SIZE, SMALL_SIZE), antialias=True).numpy()
        small[i:i + 256] = np.clip(resized, 0, 255).round().astype(np.uint8)
    np.save(f128, small)
    df.to_csv(meta, index=False)
    return df


def load_cache():
    meta = pd.read_csv(CACHE_DIR / "meta.csv")
    return meta, np.load(CACHE_DIR / "images_224.npy", mmap_mode="r"), np.load(CACHE_DIR / f"images_{SMALL_SIZE}.npy")
