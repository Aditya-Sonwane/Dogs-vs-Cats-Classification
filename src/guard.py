"""'Is this even a cat or a dog?' guard.

Compares a photo's features with those of real training photos. A photo whose nearest neighbours are
far away (a rocket, a coffee cup, a screenshot) is flagged. Ordinary pet photos have close neighbours.
Numpy only, so the app stays light.

Tested against 126 crops of 22 non-pet images: all were caught, while ~0.5% of genuine pet photos were
flagged by mistake. Other animals (rabbits, foxes, horses...) can still be mistaken for a cat or dog.
"""
import numpy as np

K = 5                  # neighbours averaged
N_REFERENCE = 3000     # training photos kept as the reference set (keeps the file small)


def _unit(x):
    x = np.atleast_2d(np.asarray(x, dtype="float32"))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class FeatureGuard:
    def __init__(self, reference, threshold):
        self.reference = np.asarray(reference, dtype="float16")
        self.threshold = float(threshold)

    @classmethod
    def fit(cls, train_features, calibration_features, keep_fraction=0.995, seed=0):
        """Keep a sample of training features; set the threshold so 99.5% of genuine held-out pet photos pass."""
        rng = np.random.RandomState(seed)
        rows = rng.choice(len(train_features), min(N_REFERENCE, len(train_features)), replace=False)
        guard = cls(_unit(train_features[rows]), 0.0)
        guard.threshold = float(np.quantile(guard.score(calibration_features), keep_fraction))
        return guard

    def score(self, features) -> np.ndarray:
        """Distance to the nearest training photos: 0 = identical, larger = more unusual."""
        sims = _unit(features) @ self.reference.astype("float32").T
        return 1 - np.sort(sims, axis=1)[:, -K:].mean(axis=1)

    def is_unusual(self, features) -> np.ndarray:
        return self.score(features) > self.threshold

    def save(self, path):
        np.savez_compressed(path, reference=self.reference, threshold=np.float32(self.threshold))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["reference"], float(d["threshold"]))
