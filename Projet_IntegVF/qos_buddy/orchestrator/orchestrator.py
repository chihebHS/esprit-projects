import os

import pandas as pd

from ..utils.event_builder import build_event_frame_for_network


class QoSOrchestrator:

    def __init__(self, preprocessor, anomaly_agent, report_agent, registry, dso3_agent=None):
        self.preprocessor = preprocessor
        self.anomaly_agent = anomaly_agent
        self.report_agent = report_agent
        self.registry = registry
        self.dso3_agent = dso3_agent

        self.network_data = None
        self.results = {}
        self.event_data = None
        self.recommendations = None
        self.anomaly_reports = None
        self.daily_reports = None

    # -----------------------
    # TRAIN
    # -----------------------
    def train_pipeline(self):

        df, scalers = self.preprocessor.run_train()

        self.network_data = df

        # save scalers properly
        for net, scaler in scalers.items():
            self.registry.save_scaler(net, scaler)

        self.anomaly_agent.train(df)

        print("✅ Training complete")

    # -----------------------
    # INFERENCE
    # -----------------------
    def inference_pipeline(self):

        # -----------------------
        # load scalers from registry directory
        # -----------------------
        scalers = {}

        model_dir = self.registry.base_path

        for file in os.listdir(model_dir):
            if file.endswith("_scaler.pkl"):
                net = file.replace("_scaler.pkl", "")
                scalers[net] = self.registry.load_scaler(net)

        # -----------------------
        # preprocess inference data
        # -----------------------
        df = self.preprocessor.run_inference(scalers)
        self.network_data = df

        # -----------------------
        # load anomaly models
        # -----------------------
        self.anomaly_agent.load(df.keys())

        # -----------------------
        # detection + reports
        # -----------------------
        self.run_detection()
        self.event_data = self.build_event_data()
        self.recommendations = self.generate_recommendations()
        self.anomaly_reports = self.generate_anomaly_reports()
        self.daily_reports = self.generate_daily_reports()

        return {
            "results": self.results,
            "events": self.event_data,
            "recommendations": self.recommendations,
            "anomaly_reports": self.anomaly_reports,
            "reports": self.daily_reports,
        }

    # -----------------------
    # DETECTION
    # -----------------------
    def run_detection(self):

        self.results = {}

        for net in self.network_data.keys():

            self.results[net] = self.anomaly_agent.detect(
                self.network_data,
                net
            )

    def build_event_data(self):
        frames = []

        for net in self.network_data.keys():
            frame = build_event_frame_for_network(
                net,
                self.network_data,
                self.results[net],
                self.anomaly_agent.sequence_length,
            )
            if frame is not None and not frame.empty:
                frames.append(frame)

        if not frames:
            return pd.DataFrame()

        return pd.concat(frames, ignore_index=True)

    def generate_recommendations(self):
        if self.dso3_agent is None or self.event_data is None or self.event_data.empty:
            return pd.DataFrame()

        recommendations = self.dso3_agent.generate_recommendations(self.event_data, anomalies_only=True)
        self.dso3_agent.save_outputs(recommendations)
        return recommendations

    def generate_anomaly_reports(self):
        if self.event_data is None or self.event_data.empty:
            return {"joined": pd.DataFrame(), "reports": []}

        return self.report_agent.generate_anomaly_reports(
            self.event_data,
            self.recommendations,
            output_dir="reports",
            save=True,
        )

    # -----------------------
    # REPORTS
    # -----------------------
    def generate_daily_reports(self):

        return self.report_agent.generate_daily_reports(
            self.results,
            self.network_data,
            self.anomaly_agent.sequence_length,
            self.anomaly_agent.numeric_cols
        )