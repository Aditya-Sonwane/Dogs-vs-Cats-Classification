"""Paths and constants shared by training and the app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"                 # put your images here (any sub-folders)
CACHE_DIR = ROOT / "cache"                      # resized arrays and features (not committed)
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "dogs_vs_cats.onnx"
GUARD_PATH = MODELS_DIR / "guard.npz"
METRICS_PATH = MODELS_DIR / "metrics.json"
SAMPLES_DIR = ROOT / "samples"

SEED = 42
CLASSES = ["cat", "dog"]                        # label 0 = cat, label 1 = dog
IMG_SIZE = 224                                  # input size of the deployed model
SMALL_SIZE = 96                                 # input size of the from-scratch CNNs (faster on CPU)
SPLIT = (0.70, 0.15, 0.15)                      # train / validation / test
