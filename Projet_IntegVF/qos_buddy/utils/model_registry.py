# utils/model_registry.py

import os
import joblib
import numpy as np

try:
    from tensorflow.keras.models import load_model
except Exception:  # pragma: no cover - optional dependency
    load_model = None


class ModelRegistry:

    def __init__(self, base_path=None):
        if base_path is None:
            base_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "saved_models")
            )
        self.base_path = base_path
        os.makedirs(self.base_path, exist_ok=True)

    def save_scaler(self, network, scaler):
        joblib.dump(scaler, os.path.join(self.base_path, f"{network}_scaler.pkl"))

    def load_scaler(self, network):
        path = os.path.join(self.base_path, f"{network}_scaler.pkl")
        return joblib.load(path)

    def save_model(self, network, model):
        model.save(os.path.join(self.base_path, f"{network}_model.keras"))

    def load_model(self, network):
        if load_model is None:
            raise ModuleNotFoundError("TensorFlow is required to load models from the registry.")
        path = os.path.join(self.base_path, f"{network}_model.keras")
        return load_model(path)

    def save_threshold(self, network, threshold):
        np.save(os.path.join(self.base_path, f"{network}_threshold.npy"), threshold)

    def load_threshold(self, network):
        return float(np.load(os.path.join(self.base_path, f"{network}_threshold.npy")))