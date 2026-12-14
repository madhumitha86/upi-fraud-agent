"""UPI fraud and anomaly agent: detection (rules + Isolation Forest), explanations and Q&A."""

from .detect import RULES, FraudDetector, build_features, score_dataset
from .providers import create_agent, get_provider, has_api_key, make_completer, model_name
from .store import Dataset, load_dataset

__all__ = [
    "RULES", "FraudDetector", "build_features", "score_dataset", "create_agent", "get_provider",
    "has_api_key", "make_completer", "model_name", "Dataset", "load_dataset",
]
