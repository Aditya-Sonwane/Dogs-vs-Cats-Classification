"""Inference with ONNX Runtime. No TensorFlow needed, so the app installs fast and runs on small servers."""
import numpy as np
import onnxruntime as ort

from .config import CLASSES, GUARD_PATH, IMG_SIZE, MODEL_PATH
from .guard import FeatureGuard
from .imaging import load_image

SURE = 0.75      # below this confidence we say "not sure" instead of giving a firm answer


class PetClassifier:
    def __init__(self, model_path=MODEL_PATH, guard_path=GUARD_PATH):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.guard = FeatureGuard.load(guard_path)

    def predict(self, source) -> dict:
        """`source` is a path or an open file. Returns the verdict and how sure the model is."""
        x = load_image(source, IMG_SIZE).astype("float32")[None]
        p_dog, feats = self.session.run(None, {self.input_name: x})
        p_dog = float(p_dog[0, 0])
        label = CLASSES[int(p_dog >= 0.5)]
        confidence = p_dog if label == "dog" else 1 - p_dog
        if bool(self.guard.is_unusual(feats)[0]):
            verdict = "neither"
        else:
            verdict = label if confidence >= SURE else "unsure"
        return {"verdict": verdict, "label": label, "confidence": confidence, "p_dog": p_dog}
