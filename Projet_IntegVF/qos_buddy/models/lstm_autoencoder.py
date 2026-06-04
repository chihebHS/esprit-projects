try:
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed, Input, Dropout
except Exception:  # pragma: no cover - optional dependency
    Model = None


def build_lstm_autoencoder(seq_len, n_features):
    if Model is None:
        raise ModuleNotFoundError("TensorFlow is required to build the LSTM autoencoder.")

    inputs = Input(shape=(seq_len, n_features))

    # Encoder
    x = LSTM(64, return_sequences=True)(inputs)
    x = Dropout(0.2)(x)
    x = LSTM(32, return_sequences=False)(x)

    # Bottleneck
    x = RepeatVector(seq_len)(x)

    # Decoder
    x = LSTM(32, return_sequences=True)(x)
    x = Dropout(0.2)(x)
    x = LSTM(64, return_sequences=True)(x)

    outputs = TimeDistributed(Dense(n_features))(x)

    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")

    return model