"""ML model loading / inference.

Loads whatever trained models exist in models/. If a model isn't trained yet,
falls back to a clearly-labelled placeholder so the backend and dashboard can
be built and tested in parallel with ML work.
"""
from __future__ import annotations

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEAF_DIR = os.path.join(ROOT, "models", "leaf_classifier")
MOIST_PATH = os.path.join(ROOT, "models", "moisture_predictor", "model.joblib")
# Keras' image_dataset_from_directory sorts class folders alphabetically.
# The training script writes the real order to classes.json; this is the default.
CLASSES = ["diseased", "healthy", "stressed"]
IMG_SIZE = 224


class MoisturePredictor:
    def __init__(self, path: str = MOIST_PATH):
        self.model, self.features, self.source = None, None, "fallback: linear drying rate"
        if os.path.exists(path):
            import joblib
            bundle = joblib.load(path)
            self.model, self.features = bundle["model"], bundle["features"]
            self.source = bundle.get("name", "trained model")

    def predict(self, feats: dict) -> float:
        if self.model is None:
            # Placeholder: extrapolate current change rate over 6 h of 10-min steps.
            rate = min(0.0, feats.get("moisture_change", 0.0))
            return float(np.clip(feats["current_moisture"] + rate * 36, 0, 100))
        x = np.array([[feats[f] for f in self.features]], dtype=float)
        return float(np.clip(self.model.predict(x)[0], 0, 100))


class LeafClassifier:
    """Uses models/leaf_classifier/leaf_int8.tflite or leaf_model.keras if present."""

    def __init__(self, folder: str = LEAF_DIR):
        self.kind, self.source = None, "not trained yet"
        self.classes = CLASSES
        cls_path = os.path.join(folder, "classes.json")
        if os.path.exists(cls_path):  # written by training script - the true output order
            import json
            with open(cls_path) as f:
                self.classes = json.load(f)
        tfl = os.path.join(folder, "leaf_float.tflite")
        keras_path = os.path.join(folder, "leaf_model.keras")
        try:
            if os.path.exists(keras_path):
                import tensorflow as tf
                self.model = tf.keras.models.load_model(keras_path)
                self.kind, self.source = "keras", "leaf_model.keras"
            elif os.path.exists(tfl):
                import tensorflow as tf
                self.interp = tf.lite.Interpreter(model_path=tfl)
                self.interp.allocate_tensors()
                self.kind, self.source = "tflite", "leaf_float.tflite"
        except ImportError:
            self.source = "tensorflow not installed"

    @property
    def available(self) -> bool:
        return self.kind is not None

    def predict(self, image_bytes: bytes) -> dict:
        if not self.available:
            raise RuntimeError(f"leaf classifier unavailable ({self.source})")
        from io import BytesIO
        from PIL import Image
        img = Image.open(BytesIO(image_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        # Raw 0-255 pixels: the saved model contains its own MobileNetV2 preprocessing layer.
        x = np.asarray(img, dtype=np.float32)[None, ...]
        if self.kind == "keras":
            p = self.model.predict(x, verbose=0)[0]
        else:
            inp = self.interp.get_input_details()[0]
            out = self.interp.get_output_details()[0]
            self.interp.set_tensor(inp["index"], x)
            self.interp.invoke()
            p = self.interp.get_tensor(out["index"])[0]
        probs = {c: round(float(v), 4) for c, v in zip(self.classes, p)}
        label = max(probs, key=probs.get)
        return {"probs": probs, "label": label, "confidence": probs[label]}
