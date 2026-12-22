"""
Model Training Module for Fake News Detection
Implements training for multiple ML algorithms with cross-validation
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")


class ModelTrainer:
    """
    Trains and manages multiple classification models for fake news detection.
    """

    MODELS = {
        "logistic_regression": {
            "name": "Logistic Regression",
            "class": LogisticRegression,
            "params": {
                "max_iter": 1000,
                "C": 1.0,
                "solver": "lbfgs",
                "random_state": 42,
            },
            "supports_proba": True,
        },
        "naive_bayes": {
            "name": "Multinomial Naive Bayes",
            "class": MultinomialNB,
            "params": {"alpha": 1.0},
            "supports_proba": True,
        },
        "linear_svm": {
            "name": "Linear SVM",
            "class": LinearSVC,
            "params": {
                "C": 1.0,
                "max_iter": 10000,
                "random_state": 42,
                "dual": "auto",
            },
            "supports_proba": False,
        },
        "random_forest": {
            "name": "Random Forest",
            "class": RandomForestClassifier,
            "params": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "random_state": 42,
                "n_jobs": -1,
            },
            "supports_proba": True,
        },
    }

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models: Dict[str, Any] = {}
        self.trained_models: Dict[str, Any] = {}
        self.cv_results: Dict[str, Dict] = {}
        self.best_model_name: Optional[str] = None
        self.best_score: float = 0.0

    def get_model_config(self, model_key: str) -> Dict:
        """
        Get model configuration.

        Args:
            model_key: Model identifier

        Returns:
            Model configuration dictionary
        """
        if model_key not in self.MODELS:
            raise ValueError(f"Unknown model: {model_key}")
        return self.MODELS[model_key].copy()

    def create_model(self, model_key: str, **kwargs) -> Any:
        """
        Create a model instance.

        Args:
            model_key: Model identifier
            **kwargs: Additional parameters to override defaults

        Returns:
            Model instance
        """
        config = self.get_model_config(model_key)
        params = config["params"].copy()
        params.update(kwargs)
        return config["class"](**params)

    def train_model(
        self,
        model_key: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ) -> Any:
        """
        Train a single model.

        Args:
            model_key: Model identifier
            X_train: Training features
            y_train: Training labels
            **kwargs: Additional parameters

        Returns:
            Trained model
        """
        model = self.create_model(model_key, **kwargs)
        model.fit(X_train, y_train)
        self.trained_models[model_key] = model
        return model

    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_keys: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train all specified models.

        Args:
            X_train: Training features
            y_train: Training labels
            model_keys: List of model keys to train (None for all)
            **kwargs: Additional parameters per model

        Returns:
            Dictionary of trained models
        """
        if model_keys is None:
            model_keys = list(self.MODELS.keys())

        for key in model_keys:
            print(f"Training {self.MODELS[key]['name']}...")
            self.train_model(key, X_train, y_train, **kwargs.get(key, {}))

        return self.trained_models

    def cross_validate_model(
        self,
        model_key: str,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
        scoring: str = "accuracy",
    ) -> Dict[str, float]:
        """
        Perform cross-validation for a model.

        Args:
            model_key: Model identifier
            X: Features
            y: Labels
            cv: Number of folds
            scoring: Scoring metric

        Returns:
            Dictionary with CV results
        """
        model = self.create_model(model_key)
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)

        scores = cross_val_score(model, X, y, cv=skf, scoring=scoring, n_jobs=-1)

        results = {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "scores": scores.tolist(),
            "min": float(scores.min()),
            "max": float(scores.max()),
        }

        self.cv_results[model_key] = results
        return results

    def cross_validate_all(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_keys: Optional[List[str]] = None,
        cv: int = 5,
        scoring: str = "accuracy",
    ) -> Dict[str, Dict]:
        """
        Cross-validate all specified models.

        Args:
            X: Features
            y: Labels
            model_keys: List of model keys (None for all)
            cv: Number of folds
            scoring: Scoring metric

        Returns:
            Dictionary of CV results
        """
        if model_keys is None:
            model_keys = list(self.MODELS.keys())

        for key in model_keys:
            print(f"Cross-validating {self.MODELS[key]['name']}...")
            self.cross_validate_model(key, X, y, cv, scoring)

        # Determine best model
        best_key = max(
            self.cv_results.keys(),
            key=lambda k: self.cv_results[k]["mean"]
        )
        self.best_model_name = best_key
        self.best_score = self.cv_results[best_key]["mean"]

        return self.cv_results

    def get_best_model(self) -> Tuple[Optional[str], Optional[Any], float]:
        """
        Get the best performing model.

        Returns:
            (model_key, model_instance, score)
        """
        if self.best_model_name is None:
            return None, None, 0.0
        return (
            self.best_model_name,
            self.trained_models.get(self.best_model_name),
            self.best_score,
        )

    def predict(
        self,
        model_key: str,
        X: np.ndarray,
        return_proba: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Make predictions with a trained model.

        Args:
            model_key: Model identifier
            X: Features
            return_proba: Whether to return probabilities

        Returns:
            Predictions (and probabilities if requested)
        """
        if model_key not in self.trained_models:
            raise ValueError(f"Model {model_key} not trained")

        model = self.trained_models[model_key]
        predictions = model.predict(X)

        if return_proba:
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X)
                return predictions, probabilities
            elif hasattr(model, "decision_function"):
                # For SVM, return decision function scores
                scores = model.decision_function(X)
                # Convert to pseudo-probabilities using sigmoid
                from scipy.special import expit
                if scores.ndim == 1:
                    # Binary classification
                    prob_pos = expit(scores)
                    probabilities = np.column_stack([1 - prob_pos, prob_pos])
                else:
                    probabilities = expit(scores)
                return predictions, probabilities
            else:
                raise ValueError(f"Model {model_key} does not support probability estimates")

        return predictions

    def get_model_coefficients(self, model_key: str) -> Optional[np.ndarray]:
        """
        Get model coefficients for linear models.

        Args:
            model_key: Model identifier

        Returns:
            Coefficient array or None
        """
        if model_key not in self.trained_models:
            return None

        model = self.trained_models[model_key]

        if hasattr(model, "coef_"):
            return model.coef_
        return None

    def save_model(self, model_key: str, filepath: str) -> None:
        """
        Save a trained model to disk.

        Args:
            model_key: Model identifier
            filepath: Path to save model
        """
        if model_key not in self.trained_models:
            raise ValueError(f"Model {model_key} not trained")

        model_data = {
            "model": self.trained_models[model_key],
            "model_key": model_key,
            "model_name": self.MODELS[model_key]["name"],
            "supports_proba": self.MODELS[model_key]["supports_proba"],
            "cv_results": self.cv_results.get(model_key, {}),
        }
        joblib.dump(model_data, filepath)

    def save_all_models(self, directory: str) -> None:
        """
        Save all trained models to directory.

        Args:
            directory: Directory path
        """
        import os
        os.makedirs(directory, exist_ok=True)

        for key in self.trained_models:
            filepath = os.path.join(directory, f"{key}.joblib")
            self.save_model(key, filepath)

    @classmethod
    def load_model(cls, filepath: str) -> Dict:
        """
        Load a saved model from disk.

        Args:
            filepath: Path to model file

        Returns:
            Model data dictionary
        """
        return joblib.load(filepath)


def train_and_evaluate_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    models_to_train: Optional[List[str]] = None,
) -> Tuple[ModelTrainer, Dict]:
    """
    Convenience function to train and evaluate models.

    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training labels
        y_test: Test labels
        models_to_train: List of model keys to train

    Returns:
        (trainer, evaluation_results)
    """
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train, models_to_train)
    trainer.cross_validate_all(X_train, y_train, models_to_train)

    # Evaluate on test set
    evaluation_results = {}
    for key in trainer.trained_models:
        y_pred = trainer.predict(key, X_test)
        accuracy = accuracy_score(y_test, y_pred)

        evaluation_results[key] = {
            "accuracy": accuracy,
            "classification_report": classification_report(y_test, y_pred, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

    return trainer, evaluation_results


if __name__ == "__main__":
    # Test with dummy data
    from scipy.sparse import csr_matrix

    X_train = csr_matrix(np.random.rand(100, 50))
    y_train = np.random.randint(0, 2, 100)
    X_test = csr_matrix(np.random.rand(20, 50))
    y_test = np.random.randint(0, 2, 20)

    trainer, results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    print("Training completed")
    for key, res in results.items():
        print(f"{key}: accuracy = {res['accuracy']:.4f}")