import numpy as np
import pytest
from PIL import Image

from src.data import add_splits, scan_dataset
from src.guard import FeatureGuard
from src.imaging import load_image


def make_image(path, mode="RGB", size=(50, 80)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color=128 if mode == "L" else (200, 100, 50) if mode == "RGB" else (200, 100, 50, 80)).save(path)


@pytest.mark.parametrize("mode,ext", [("RGB", ".jpg"), ("RGBA", ".png"), ("L", ".png")])
def test_load_image_always_gives_rgb_square(tmp_path, mode, ext):
    make_image(tmp_path / f"a{ext}", mode)
    x = load_image(tmp_path / f"a{ext}", 64)
    assert x.shape == (64, 64, 3) and x.dtype == np.uint8


def test_folder_layout(tmp_path):
    for i in range(6):
        make_image(tmp_path / "train" / "cats" / f"{i}.jpg")
        make_image(tmp_path / "train" / "Dogs" / f"{i}.jpg")
    df = scan_dataset(tmp_path)
    assert len(df) == 12 and df["label"].tolist().count(0) == 6


def test_kaggle_filename_layout(tmp_path):
    for i in range(5):
        make_image(tmp_path / f"cat.{i}.jpg")
        make_image(tmp_path / f"dog.{i}.jpg")
    df = scan_dataset(tmp_path)
    assert df["label"].sum() == 5


def test_oxford_pet_layout_capital_breed_is_cat(tmp_path):
    for i in range(1, 5):
        make_image(tmp_path / f"Abyssinian_{i}.jpg")
        make_image(tmp_path / f"great_pyrenees_{i}.jpg")
    df = scan_dataset(tmp_path).set_index("group")
    assert (df.loc["abyssinian", "label"] == 0).all() and (df.loc["great_pyrenees", "label"] == 1).all()


def test_unlabelled_images_raise(tmp_path):
    make_image(tmp_path / "IMG_0001.jpg")
    with pytest.raises(ValueError):
        scan_dataset(tmp_path)


def test_no_images_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_dataset(tmp_path)


def test_splits_do_not_overlap_and_keep_both_classes():
    import pandas as pd
    df = pd.DataFrame({"path": [f"{i}.jpg" for i in range(400)], "label": [0] * 130 + [1] * 270,
                       "group": ["a"] * 65 + ["b"] * 65 + ["c"] * 135 + ["d"] * 135})
    out = add_splits(df)
    counts = out["split"].value_counts()
    assert abs(counts["train"] - 280) <= 2 and abs(counts["val"] - 60) <= 2 and abs(counts["test"] - 60) <= 2
    for s in ("train", "val", "test"):
        assert out[out.split == s]["label"].nunique() == 2


def test_guard_flags_far_points_but_not_normal_ones():
    rng = np.random.RandomState(0)
    centre = np.zeros(128)
    centre[:8] = 1.0                                              # genuine photos share a common direction
    train, calib, normal = (centre + 0.3 * rng.normal(size=(n, 128)) for n in (2000, 500, 1000))
    other = np.zeros(128)
    other[64:72] = 1.0                                            # unrelated photos point elsewhere
    far = other + 0.3 * rng.normal(size=(50, 128))
    guard = FeatureGuard.fit(train, calib)
    assert guard.is_unusual(normal).mean() < 0.03
    assert guard.is_unusual(far).all()
