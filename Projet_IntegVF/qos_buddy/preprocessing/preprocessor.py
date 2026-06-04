import os

import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler

try:
    from datasets import load_dataset
except Exception:  # pragma: no cover - optional dependency
    load_dataset = None


class QoSPreprocessor:

    def __init__(self):
        self.dataset_name = "electricsheepafrica/nigerian-telecom-quality-of-service-metrics"
        self.local_csv_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "df_final_pourcentage_temps.csv")
        )
        self.data_source = "unknown"

        self.numeric_cols = [
            "latency_ms",
            "jitter_ms",
            "throughput_mbps",
            "packet_loss_rate",
            "error_rate",
            "signal_strength_dbm",
            "active_users"
        ]

    # -----------------------
    # LOAD + CLEAN
    # -----------------------
    def load_data(self):
        if load_dataset is not None:
            try:
                df = load_dataset(self.dataset_name)["train"].to_pandas()
                self.data_source = "huggingface"
            except Exception:
                df = None
        else:
            df = None

        if df is None:
            if not os.path.exists(self.local_csv_path):
                raise FileNotFoundError(
                    f"Unable to load remote dataset and local fallback CSV was not found: {self.local_csv_path}"
                )

            df = pd.read_csv(self.local_csv_path)
            self.data_source = "local_csv"

        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(list(df))

        if "network_type" not in df.columns:
            raise ValueError("Missing network_type column")

        if "timestamp" not in df.columns:
            raise ValueError("Missing timestamp column")

        return df

    def clean(self, df):
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        return df.sort_values("timestamp")

    def aggregate(self, df):
        df = df.copy()
        return df.groupby(["network_type", "timestamp"], as_index=False).mean(numeric_only=True)

    def reindex(self, df):
        out = []

        for net, group in df.groupby("network_type"):
            group = group.sort_values("timestamp").copy()

            if group.empty:
                continue

            idx = pd.date_range(
                start=group["timestamp"].min(),
                end=group["timestamp"].max(),
                freq="min"
            )

            group = group.set_index("timestamp").reindex(idx)
            group.index.name = "timestamp"
            group["network_type"] = net

            out.append(group.reset_index())

        if not out:
            return pd.DataFrame()

        return pd.concat(out, ignore_index=True)

    def interpolate(self, df):
        out = []

        for net, group in df.groupby("network_type"):
            group = group.sort_values("timestamp").copy()
            group = group.set_index("timestamp")

            # ensure numeric columns exist
            valid_cols = [c for c in self.numeric_cols if c in group.columns]

            group[valid_cols] = group[valid_cols].interpolate(method="time")
            group = group.bfill().ffill()

            out.append(group.reset_index())

        return pd.concat(out, ignore_index=True)

    # -----------------------
    # TRAIN PIPELINE
    # -----------------------
    def build_train_data(self, df):
        network_data = {}
        scalers = {}

        for net, group in df.groupby("network_type"):
            group = group.sort_values("timestamp").reset_index(drop=True)

            if len(group) < 10:
                continue  # avoid tiny datasets

            split = int(len(group) * 0.8)

            train_raw = group.iloc[:split].copy()
            test_raw = group.iloc[split:].copy()

            train = train_raw.copy()
            test = test_raw.copy()

            scaler = RobustScaler()

            train[self.numeric_cols] = scaler.fit_transform(train[self.numeric_cols])
            test[self.numeric_cols] = scaler.transform(test[self.numeric_cols])

            network_data[net] = {
                "train": train,
                "test": test,
                "train_raw": train_raw,
                "test_raw": test_raw
            }

            scalers[net] = scaler

        return network_data, scalers

    # -----------------------
    # TRAIN ENTRY
    # -----------------------
    def run_train(self):
        df = self.load_data()
        df = self.clean(df)
        df = self.aggregate(df)
        df = self.reindex(df)
        df = self.interpolate(df)

        return self.build_train_data(df)

    # -----------------------
    # INFERENCE ENTRY
    # -----------------------
    def run_inference(self, scalers):
        df = self.load_data()
        df = self.clean(df)
        df = self.aggregate(df)
        df = self.reindex(df)
        df = self.interpolate(df)

        network_data = {}

        for net, group in df.groupby("network_type"):

            if net not in scalers:
                raise ValueError(f"Missing scaler for {net}")

            scaler = scalers[net]

            group = group.sort_values("timestamp").reset_index(drop=True)

            if len(group) < 10:
                continue

            raw_group = group.copy()
            group[self.numeric_cols] = scaler.transform(group[self.numeric_cols])

            split = int(len(group) * 0.8)

            network_data[net] = {
                "train": group.iloc[:split],
                "test": group.iloc[split:],
                "train_raw": raw_group.iloc[:split].copy(),
                "test_raw": raw_group.iloc[split:].copy(),
            }

        return network_data