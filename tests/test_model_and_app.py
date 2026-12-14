from pathlib import Path

import pytest

from src.config import GUARD_PATH, MODEL_PATH, SAMPLES_DIR

pytestmark = pytest.mark.skipif(not (MODEL_PATH.exists() and GUARD_PATH.exists()), reason="model not trained yet")
APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def classifier():
    from src.predict import PetClassifier
    return PetClassifier()


@pytest.mark.parametrize("sample,label", [("cat_1.jpg", "cat"), ("cat_2.jpg", "cat"), ("dog_1.jpg", "dog"),
                                          ("dog_2.jpg", "dog")])
def test_samples_are_classified_correctly(classifier, sample, label):
    r = classifier.predict(SAMPLES_DIR / sample)
    assert r["verdict"] == label and r["confidence"] > 0.9


def test_result_fields(classifier):
    r = classifier.predict(SAMPLES_DIR / "cat_1.jpg")
    assert set(r) == {"verdict", "label", "confidence", "p_dog"} and 0.5 <= r["confidence"] <= 1


def test_flipped_photo_gives_same_answer(classifier, tmp_path):
    from PIL import Image, ImageOps
    ImageOps.mirror(Image.open(SAMPLES_DIR / "dog_1.jpg")).save(tmp_path / "m.jpg")
    assert classifier.predict(tmp_path / "m.jpg")["label"] == "dog"


def test_app_loads_and_sample_button_gives_answer():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    next(b for b in at.button if b.key == "sample1").click().run()
    assert not at.exception
    assert any("It’s a dog" in m.value for m in at.markdown)
