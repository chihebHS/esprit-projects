
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping

from ..models.lstm_forecast import build_multi_forecast_model  
from ..utils.sequence_builder_forecast import create_multi_step_sequences

class ForecastingAgent:

    def __init__(self, numeric_cols, sequence_length=20, horizon=10):
        self.numeric_cols = numeric_cols
        self.sequence_length = sequence_length
        self.horizon = horizon

        self.models = {}
        self.histories = {}

    # ----------------------
    # TRAIN
    # ----------------------
    def train(self, network_data, epochs=10):

        for network, data in network_data.items():

            print(f"\nTraining {network}...")

            train_df = data["train"]

            X_train, y_train = create_multi_step_sequences(
                train_df,
                self.numeric_cols,
                self.sequence_length,
                self.horizon
            )

            if len(X_train) == 0:
                print(f"Skipping {network}")
                continue

            model = build_multi_forecast_model(
                seq_len=self.sequence_length,
                n_features=len(self.numeric_cols),
                horizon=self.horizon
            )

            early_stop = EarlyStopping(
                monitor='val_loss',
                patience=3,
                restore_best_weights=True
            )

            history = model.fit(
                X_train,
                y_train,
                epochs=epochs,
                batch_size=64,
                validation_split=0.1,
                callbacks=[early_stop],
                verbose=1
            )

            self.models[network] = model
            self.histories[network] = history

            os.makedirs("forecast_models", exist_ok=True)
            model.save(f"forecast_models/{network}_lstm.keras")

    # ----------------------
    # LOAD SINGLE NETWORK
    # ----------------------
    def load(self, network, model_dir="forecast_models"):
        """Load a single network model"""
        print(f"🔹 Loading forecasting model for {network}...")

        if not os.path.exists(model_dir):
            raise ValueError(f"Model dir not found: {model_dir}")

        path = os.path.join(model_dir, f"{network}_lstm.keras")

        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")

        try:
            self.models[network] = load_model(
                path,
                compile=False,
                safe_mode=False
            )
            print(f"  Loaded {network}")
        except Exception as e:
            print(f"  Failed loading {network}: {e}")
            raise

    # ----------------------
    # LOAD ALL MODELS
    # ----------------------

    def load_all(self, model_dir=None):
        print("🔹 Loading all forecasting models...")

        self.models = {}

        # Si pas de model_dir fourni, utilise le chemin relatif standard
        if model_dir is None:
            model_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "forecast_models")
            )

        if not os.path.exists(model_dir):
            raise ValueError(f"Model dir not found: {model_dir}")

        for file in os.listdir(model_dir):
            if file.endswith("_lstm.keras"):
                network = file.replace("_lstm.keras", "")
                path = os.path.join(model_dir, file)

                print(f"Loading model: {network}")

                try:
                    self.models[network] = load_model(
                        path,
                        compile=False,
                        safe_mode=False
                    )
                except Exception as e:
                    print(f"  Failed loading {network}: {e}")

        print(f"  Loaded {len(self.models)} models")
    # ----------------------
    # FORECAST
    # ----------------------
    def forecast(self, network_data, network_name):

        if network_name not in self.models:
            raise ValueError(
                f"Model '{network_name}' not loaded. Available: {list(self.models.keys())}"
            )

        model = self.models[network_name]
        test_df = network_data[network_name]["test"]

        X_test, y_test = create_multi_step_sequences(
            test_df,
            self.numeric_cols,
            self.sequence_length,
            self.horizon
        )

        if len(X_test) == 0:
            return None

        y_pred = model.predict(X_test, verbose=0)

        errors = np.mean((y_test - y_pred) ** 2, axis=(1, 2))

        return {
            "X_test": X_test,
            "y_test": y_test,
            "y_pred": y_pred,
            "errors": errors
        }

    # ----------------------
    # UTILITY
    # ----------------------
    def build_continuous_series(self, x_input, y_true, y_pred):
        x_last = x_input[-1]
        return (
            np.insert(y_true, 0, x_last),
            np.insert(y_pred, 0, x_last)
        )
# =========================================================
# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":

    from preprocessing.preprocessor import QoSPreprocessor

    print("Running Forecasting Agent...")

    processor = QoSPreprocessor()
    network_data, _ = processor.run_train()

    numeric_cols = [
        "latency_ms",
        "jitter_ms",
        "throughput_mbps",
        "packet_loss_rate",
        "error_rate",
        "signal_strength_dbm",
        "active_users"
    ]

    agent = ForecastingAgent(
        numeric_cols=numeric_cols,
        sequence_length=30,
        horizon=3  
    )

    network = "5G"
    TRAIN = False

    # ----------------------
    # TRAIN / LOAD
    # ----------------------
    if TRAIN:
        agent.train(network_data, epochs=20)
    else:
        agent.load(network)

    # ----------------------
    # FORECAST
    # ----------------------
    result = agent.forecast(network_data, network)

    if result is None:
        print(f"Forecast aborted for {network}: No valid data points.")
        exit()

    print("Mean error:", result["errors"].mean())

    # ----------------------
    # VISUALIZATION
    # ----------------------
    sample_id = np.random.randint(0, len(result["X_test"]))
    feature_idx = numeric_cols.index("latency_ms")

    x_input = result["X_test"][sample_id][:, feature_idx]

    # Multi-step (toujours 3D maintenant)
    y_true = result["y_test"][sample_id][:, feature_idx]
    y_pred = result["y_pred"][sample_id][:, feature_idx]

    y_true_c, y_pred_c = agent.build_continuous_series(
        x_input,
        y_true,
        y_pred
    )

    t_input = np.arange(-len(x_input), 0)
    t_future = np.arange(0, len(y_true_c))

    plt.figure(figsize=(12, 5))
    plt.plot(t_input, x_input, label="Input")
    plt.plot(t_future, y_true_c, label="Real")
    plt.plot(t_future, y_pred_c, "--", label="Predicted")

    plt.axvline(0, linestyle=":")
    plt.legend()
    plt.grid()
    plt.title("QoS Forecast")
    plt.show()


