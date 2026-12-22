"""
Fake News Detection ML Modules Package
"""

from .preprocessing import TextPreprocessor, preprocess_text
from .dataset_manager import DatasetManager, load_sample_dataset
from .feature_extraction import TFIDFExtractor, create_tfidf_features
from .model_training import ModelTrainer, train_and_evaluate_models
from .model_evaluation import ModelEvaluator, compute_metrics
from .prediction import NewsPredictor, PredictionHistory
from .explainability import ModelExplainer, create_explanation_summary, get_model_assumptions_disclaimer

__all__ = [
    "TextPreprocessor",
    "preprocess_text",
    "DatasetManager",
    "load_sample_dataset",
    "TFIDFExtractor",
    "create_tfidf_features",
    "ModelTrainer",
    "train_and_evaluate_models",
    "ModelEvaluator",
    "compute_metrics",
    "NewsPredictor",
    "PredictionHistory",
    "ModelExplainer",
    "create_explanation_summary",
    "get_model_assumptions_disclaimer",
]

__version__ = "1.0.0"