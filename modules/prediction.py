"""
Prediction Module for Fake News Detection
Handles making predictions on new text inputs
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

warnings.filterwarnings("ignore")


class NewsPredictor:
    """
    Makes predictions on new news articles using trained models.
    """

    def __init__(
        self,
        model: Any,
        vectorizer: Any,
        model_name: str = "model",
        supports_proba: bool = True,
        class_names: Optional[List[str]] = None,
    ):
        """
        Initialize predictor.

        Args:
            model: Trained model
            vectorizer: Fitted TF-IDF vectorizer
            model_name: Name of the model
            supports_proba: Whether model supports predict_proba
            class_names: Class label names
        """
        self.model = model
        self.vectorizer = vectorizer
        self.model_name = model_name
        self.supports_proba = supports_proba
        self.class_names = class_names or ["REAL", "FAKE"]

    def predict(
        self,
        text: Union[str, List[str]],
        return_details: bool = False,
    ) -> Union[str, List[str], Dict, List[Dict]]:
        """
        Predict class for input text(s).

        Args:
            text: Input text or list of texts
            return_details: Whether to return detailed results

        Returns:
            Prediction(s) or detailed results
        """
        single_input = isinstance(text, str)
        texts = [text] if single_input else text

        # Transform text
        X = self.vectorizer.transform(texts)

        # Get predictions
        predictions = self.model.predict(X)

        # Get probabilities if available
        probabilities = None
        decision_scores = None

        if self.supports_proba and hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(X)
        elif hasattr(self.model, "decision_function"):
            decision_scores = self.model.decision_function(X)
            # Convert to pseudo-probabilities
            if decision_scores.ndim == 1:
                prob_pos = expit(decision_scores)
                probabilities = np.column_stack([1 - prob_pos, prob_pos])
            else:
                probabilities = expit(decision_scores)

        # Format results
        results = []
        for i, pred in enumerate(predictions):
            pred_label = self.class_names[pred] if isinstance(pred, (int, np.integer)) else pred

            result = {
                "text": texts[i],
                "prediction": pred_label,
                "confidence": None,
                "probabilities": None,
                "decision_score": None,
            }

            if probabilities is not None:
                probs = probabilities[i]
                max_prob_idx = np.argmax(probs)
                result["confidence"] = float(probs[max_prob_idx])
                result["probabilities"] = {
                    self.class_names[j]: float(probs[j]) for j in range(len(probs))
                }

            if decision_scores is not None:
                if decision_scores.ndim == 1:
                    result["decision_score"] = float(decision_scores[i])
                else:
                    result["decision_score"] = float(decision_scores[i, pred])

            results.append(result)

        if single_input:
            return results[0] if return_details else results[0]["prediction"]
        return results if return_details else [r["prediction"] for r in results]

    def predict_with_explanation(
        self,
        text: str,
        top_n: int = 10,
    ) -> Dict:
        """
        Predict with feature importance explanation.

        Args:
            text: Input text
            top_n: Number of top features to return

        Returns:
            Detailed prediction with explanation
        """
        # Get basic prediction
        result = self.predict(text, return_details=True)

        # Get top contributing features
        if hasattr(self.vectorizer, "get_top_features"):
            top_features = self.vectorizer.get_top_features(text, top_n)
            result["top_features"] = [
                {"feature": f, "tfidf_score": float(s)} for f, s in top_features
            ]

        # Get model coefficients if available
        if hasattr(self.model, "coef_"):
            coef = self.model.coef_
            if coef.ndim == 2:
                # Multiclass
                pred_idx = self.class_names.index(result["prediction"])
                feature_importance = coef[pred_idx]
            else:
                feature_importance = coef

            # Get feature names
            feature_names = self.vectorizer.get_feature_names()

            # Get non-zero features for this text
            X = self.vectorizer.transform([text])
            nonzero_indices = X.nonzero()[1]

            feature_weights = []
            for idx in nonzero_indices:
                if idx < len(feature_importance):
                    feature_weights.append({
                        "feature": feature_names[idx],
                        "weight": float(feature_importance[idx]),
                        "tfidf_value": float(X[0, idx]),
                    })

            # Sort by absolute weight
            feature_weights.sort(key=lambda x: abs(x["weight"]), reverse=True)
            result["feature_weights"] = feature_weights[:top_n]

        return result

    def get_decision_boundary_info(self, text: str) -> Dict:
        """
        Get information about decision boundary for linear models.

        Args:
            text: Input text

        Returns:
            Decision boundary information
        """
        X = self.vectorizer.transform([text])

        if hasattr(self.model, "decision_function"):
            score = self.model.decision_function(X)
            if score.ndim == 1:
                return {
                    "decision_score": float(score[0]),
                    "distance_from_boundary": float(abs(score[0])),
                    "predicted_class": self.class_names[1] if score[0] > 0 else self.class_names[0],
                }
            else:
                return {
                    "decision_scores": score[0].tolist(),
                    "predicted_class": self.class_names[np.argmax(score[0])],
                }

        return {"message": "Decision function not available for this model"}


def load_predictor(model_path: str, vectorizer_path: str) -> NewsPredictor:
    """
    Load a saved model and vectorizer.

    Args:
        model_path: Path to saved model
        vectorizer_path: Path to saved vectorizer

    Returns:
        NewsPredictor instance
    """
    model_data = joblib.load(model_path)
    vectorizer_data = joblib.load(vectorizer_path)

    # Handle different save formats
    if isinstance(model_data, dict) and "model" in model_data:
        model = model_data["model"]
        model_name = model_data.get("model_name", "model")
        supports_proba = model_data.get("supports_proba", True)
    else:
        model = model_data
        model_name = "model"
        supports_proba = True

    if isinstance(vectorizer_data, dict) and "vectorizer" in vectorizer_data:
        vectorizer = vectorizer_data["vectorizer"]
    else:
        vectorizer = vectorizer_data

    return NewsPredictor(
        model=model,
        vectorizer=vectorizer,
        model_name=model_name,
        supports_proba=supports_proba,
    )


class PredictionHistory:
    """
    Manages prediction history with persistence.
    """

    def __init__(self, history_file: str = "prediction_history.csv"):
        self.history_file = history_file
        self.history: pd.DataFrame = self._load_history()

    def _load_history(self) -> pd.DataFrame:
        """Load history from file."""
        try:
            return pd.read_csv(self.history_file)
        except FileNotFoundError:
            return pd.DataFrame(columns=[
                "timestamp", "text", "headline", "prediction",
                "confidence", "model_name", "model_type"
            ])

    def _save_history(self) -> None:
        """Save history to file."""
        self.history.to_csv(self.history_file, index=False)

    def add_prediction(
        self,
        text: str,
        prediction: str,
        confidence: Optional[float] = None,
        model_name: str = "unknown",
        model_type: str = "unknown",
        headline: str = "",
    ) -> None:
        """
        Add a prediction to history.

        Args:
            text: Input text
            prediction: Predicted label
            confidence: Prediction confidence
            model_name: Name of model used
            model_type: Type of model
            headline: Optional headline
        """
        import datetime

        new_row = pd.DataFrame([{
            "timestamp": datetime.datetime.now().isoformat(),
            "text": text[:500],  # Truncate long text
            "headline": headline[:200],
            "prediction": prediction,
            "confidence": confidence,
            "model_name": model_name,
            "model_type": model_type,
        }])

        self.history = pd.concat([self.history, new_row], ignore_index=True)
        self._save_history()

    def get_history(self, limit: Optional[int] = None) -> pd.DataFrame:
        """
        Get prediction history.

        Args:
            limit: Maximum number of records

        Returns:
            History DataFrame
        """
        df = self.history.sort_values("timestamp", ascending=False)
        if limit:
            df = df.head(limit)
        return df

    def get_stats(self) -> Dict:
        """
        Get history statistics.

        Returns:
            Statistics dictionary
        """
        if len(self.history) == 0:
            return {"total_predictions": 0}

        pred_counts = self.history["prediction"].value_counts().to_dict()
        model_counts = self.history["model_name"].value_counts().to_dict()

        return {
            "total_predictions": len(self.history),
            "predictions_by_class": pred_counts,
            "predictions_by_model": model_counts,
            "avg_confidence": self.history["confidence"].mean() if "confidence" in self.history else None,
            "first_prediction": self.history["timestamp"].min(),
            "last_prediction": self.history["timestamp"].max(),
        }

    def export_csv(self, filepath: str) -> None:
        """
        Export history to CSV.

        Args:
            filepath: Output file path
        """
        self.history.to_csv(filepath, index=False)

    def clear_history(self) -> None:
        """Clear all history."""
        self.history = pd.DataFrame(columns=self.history.columns)
        self._save_history()


if __name__ == "__main__":
    # Test prediction
    from scipy.sparse import csr_matrix

    # Dummy model and vectorizer for testing
    class DummyModel:
        def predict(self, X):
            return np.array([1, 0])

        def predict_proba(self, X):
            return np.array([[0.2, 0.8], [0.7, 0.3]])

        def decision_function(self, X):
            return np.array([1.5, -0.5])

    class DummyVectorizer:
        def transform(self, texts):
            return csr_matrix(np.random.rand(len(texts), 10))

        def get_feature_names(self):
            return [f"feature_{i}" for i in range(10)]

        def get_top_features(self, text, top_n):
            return [(f"word_{i}", np.random.rand()) for i in range(top_n)]

    predictor = NewsPredictor(
        model=DummyModel(),
        vectorizer=DummyVectorizer(),
        model_name="Test Model",
        supports_proba=True,
        class_names=["REAL", "FAKE"]
    )

    result = predictor.predict("This is a test news article", return_details=True)
    print("Prediction result:")
    print(result)

    explained = predictor.predict_with_explanation("This is a test news article")
    print("\nExplained prediction:")
    print(explained)