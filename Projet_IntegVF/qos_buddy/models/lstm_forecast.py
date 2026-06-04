import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Reshape




# ─────────────────────────────────────────
# Multi-step forecasting model  (→ t+1 … t+horizon)
# ─────────────────────────────────────────
def build_multi_forecast_model(seq_len, n_features, horizon):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_len, n_features)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(horizon * n_features),
        Reshape((horizon, n_features))
    ])
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mse', 'mae']
    )
    return model

#==========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    model = build_multi_forecast_model(seq_len=30, n_features=1, horizon=10)
    model.summary()

    print("✔ Model created successfully")