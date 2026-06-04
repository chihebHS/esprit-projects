import numpy as np


def create_multi_step_sequences(df, features, seq_len, horizon=10):
    X, y = [], []

    data = df[features].values

    for i in range(len(data) - seq_len - horizon):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len:i+seq_len+horizon])

    return np.array(X), np.array(y)