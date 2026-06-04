try:
    from ..preprocessing.preprocessor import QoSPreprocessor
    from ..agents.anomaly_agent import AnomalyDetectionAgent
    from ..agents.dso3_agent import DSO3Agent
    from ..agents.report_agent import ReportAgent
    from ..utils.model_registry import ModelRegistry
    from .orchestrator import QoSOrchestrator
except ImportError:  # pragma: no cover - allows direct script execution
    from preprocessing.preprocessor import QoSPreprocessor
    from agents.anomaly_agent import AnomalyDetectionAgent
    from agents.dso3_agent import DSO3Agent
    from agents.report_agent import ReportAgent
    from utils.model_registry import ModelRegistry
    from orchestrator.orchestrator import QoSOrchestrator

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
# TRAIN ONCE
# -----------------------
orchestrator.train_pipeline()