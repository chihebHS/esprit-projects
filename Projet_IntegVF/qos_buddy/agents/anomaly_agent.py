import os
import numpy as np

try:
    from tensorflow.keras.models import load_model
except Exception:  # pragma: no cover - optional dependency
    load_model = None

from ..models.lstm_autoencoder import build_lstm_autoencoder
from ..utils.sequence_builder import create_sequences


class AnomalyDetectionAgent:

    def __init__(self, numeric_cols, sequence_length=30, model_dir=None):
        self.numeric_cols = numeric_cols
        self.sequence_length = sequence_length

        self.models = {}
        self.thresholds = {}

        if model_dir is None:
            model_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "saved_models")
            )

        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

    # ----------------------
    # TRAIN
    # ----------------------
    def train(self, network_data, epochs=30):

        if build_lstm_autoencoder is None or load_model is None:
            raise ModuleNotFoundError("TensorFlow is required to train the anomaly models.")

        print("[INFO] Training anomaly models...")

        for network, data in network_data.items():

            print(f"Training model for {network}...")

            train_df = data["train"]

            X_train = create_sequences(
                train_df,
                self.numeric_cols,
                self.sequence_length
            )

            if X_train is None or len(X_train) == 0:
                print(f" Skipping {network} (not enough sequences)")
                continue

            model = build_lstm_autoencoder(
                seq_len=X_train.shape[1],
                n_features=X_train.shape[2]
            )

            model.fit(
                X_train,
                X_train,
                epochs=epochs,
                batch_size=64,
                validation_split=0.1,
                verbose=1
            )

            # ----------------------
            # STORE MODEL
            # ----------------------
            self.models[network] = model

            # ----------------------
            # THRESHOLD
            # ----------------------
            recon = model.predict(X_train, verbose=0)
            errors = np.mean((X_train - recon) ** 2, axis=(1, 2))

            threshold = np.percentile(errors, 95)
            self.thresholds[network] = threshold

            # ----------------------
            # SAVE (CONSISTENT .keras)
            # ----------------------
            model_path = os.path.join(self.model_dir, f"{network}_model.keras")
            threshold_path = os.path.join(self.model_dir, f"{network}_threshold.npy")

            model.save(model_path)
            np.save(threshold_path, threshold)

            print(f" Saved {network} model + threshold")

        print("[OK] Training complete")

    # ----------------------
    # LOAD
    # ----------------------
    def load(self, networks):

        if load_model is None:
            raise ModuleNotFoundError("TensorFlow is required to load the anomaly models.")

        print("[INFO] Loading trained models...")

        for network in networks:

            model_path = os.path.join(self.model_dir, f"{network}_model.keras")
            threshold_path = os.path.join(self.model_dir, f"{network}_threshold.npy")

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")

            if not os.path.exists(threshold_path):
                raise FileNotFoundError(f"Threshold not found: {threshold_path}")

            self.models[network] = load_model(model_path)
            self.thresholds[network] = float(np.load(threshold_path))

            print(f"[OK] Loaded {network}")

        print("[OK] All models loaded")

    # ----------------------
    # DETECT
    # ----------------------
    def detect(self, network_data, network_name):

        if load_model is None:
            raise ModuleNotFoundError("TensorFlow is required to run anomaly detection.")

        if network_name not in self.models:
            raise ValueError(f"Model for {network_name} not loaded")

        model = self.models[network_name]
        threshold = self.thresholds[network_name]

        test_df = network_data[network_name]["test"]

        X_test = create_sequences(
            test_df,
            self.numeric_cols,
            self.sequence_length
        )

        if X_test is None or len(X_test) == 0:
            raise ValueError("Not enough data to create sequences for inference")

        recon = model.predict(X_test, verbose=0)

        errors = np.mean((X_test - recon) ** 2, axis=(1, 2))
        anomalies = errors > threshold

        return {
            "network": network_name,
            "test_errors": errors,
            "anomalies": anomalies,
            "threshold": threshold,
            "anomaly_rate": float(np.mean(anomalies))
        }

    # ----------------------
    # STREAMING SCORE
    # ----------------------
    def score_sequence(self, network_name, sequence_array):

        if load_model is None:
            raise ModuleNotFoundError("TensorFlow is required to run anomaly detection.")

        if network_name not in self.models:
            raise ValueError(f"Model for {network_name} not loaded")

        model = self.models[network_name]
        threshold = self.thresholds[network_name]

        X = np.asarray(sequence_array, dtype=float)
        if X.ndim == 2:
            X = X.reshape(1, X.shape[0], X.shape[1])

        if X.ndim != 3:
            raise ValueError("sequence_array must be 2D or 3D")

        recon = model.predict(X, verbose=0)
        errors = np.mean((X - recon) ** 2, axis=(1, 2))

        reconstruction_error = float(errors[0])
        severity_score = float(reconstruction_error / threshold) if threshold else 0.0
        return {
            "reconstruction_error": reconstruction_error,
            "threshold": float(threshold),
            "is_anomaly": bool(reconstruction_error > threshold),
            "severity_score": severity_score,
        }

    def score_window(self, network_name, scaled_window):
        return self.score_sequence(network_name, np.asarray(scaled_window, dtype=float))