import numpy as np

def create_sequences(df, features, seq_len=30):

    data = df[features].values
    sequences = []

    for i in range(len(data) - seq_len + 1):
        sequences.append(data[i:i+seq_len])

    return np.array(sequences)