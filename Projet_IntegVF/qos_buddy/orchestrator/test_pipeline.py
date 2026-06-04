try:
    from ..preprocessing.preprocessor import QoSPreprocessor
    from ..agents.anomaly_agent import AnomalyDetectionAgent
    from ..agents.dso3_agent import DSO3Agent
    from ..agents.report_agent import ReportAgent
    from .orchestrator import QoSOrchestrator
    from ..utils.model_registry import ModelRegistry
except ImportError:  # pragma: no cover - allows direct script execution
    from preprocessing.preprocessor import QoSPreprocessor
    from agents.anomaly_agent import AnomalyDetectionAgent
    from agents.dso3_agent import DSO3Agent
    from agents.report_agent import ReportAgent
    from orchestrator.orchestrator import QoSOrchestrator
    from utils.model_registry import ModelRegistry

# -----------------------
# INIT
# -----------------------
preprocessor = QoSPreprocessor()
anomaly_agent = AnomalyDetectionAgent(preprocessor.numeric_cols)
dso3_agent = DSO3Agent()
report_agent = ReportAgent()
registry = ModelRegistry()

# -----------------------
# ORCHESTRATOR
# -----------------------
orchestrator = QoSOrchestrator(
    preprocessor,
    anomaly_agent,
    report_agent,
    registry,
    dso3_agent=dso3_agent,
)

# -----------------------
# INFERENCE ONLY
# -----------------------
output = orchestrator.inference_pipeline()

# -----------------------
# SAFE ACCESS
# -----------------------
results = output["results"]

print("\nAvailable networks:", list(results.keys()))


for net, res in results.items():
    print(f"\n--- {net} ---")
    print("Threshold:", res["threshold"])
    print("Anomalies:", res["anomalies"].sum())

# -----------------------
# REPORTS
# -----------------------
for key, report in output["reports"].items():
    print("\n", key)
    print(report["report"])