"""
Model Evaluation Module for Fake News Detection
Calculates and visualizes performance metrics
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")


class ModelEvaluator:
    """
    Comprehensive model evaluation for classification tasks.
    """

    def __init__(self):
        self.results: Dict[str, Dict] = {}
        self.y_true: Optional[np.ndarray] = None
        self.y_pred: Optional[np.ndarray] = None
        self.y_proba: Optional[np.ndarray] = None
        self.class_names: Optional[List[str]] = None

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
        model_name: str = "model",
    ) -> Dict[str, Any]:
        """
        Evaluate model predictions.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            class_names: Class names (optional)
            model_name: Name for this model

        Returns:
            Evaluation results dictionary
        """
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_proba = y_proba
        self.class_names = class_names or sorted(np.unique(y_true).tolist())

        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)

        # Handle binary vs multiclass
        average = "binary" if len(self.class_names) == 2 else "weighted"

        precision = precision_score(y_true, y_pred, average=average, zero_division=0)
        recall = recall_score(y_true, y_pred, average=average, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=average, zero_division=0)

        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        # Classification report
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )

        # ROC AUC (if probabilities available)
        roc_auc = None
        if y_proba is not None:
            try:
                if len(self.class_names) == 2:
                    roc_auc = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    roc_auc = roc_auc_score(y_true, y_proba, multi_class="ovr")
            except Exception:
                roc_auc = None

        results = {
            "model_name": model_name,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc) if roc_auc is not None else None,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "per_class_metrics": {
                "precision": precision_per_class.tolist(),
                "recall": recall_per_class.tolist(),
                "f1_score": f1_per_class.tolist(),
            },
            "class_names": self.class_names,
        }

        self.results[model_name] = results
        return results

    def evaluate_multiple(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        probabilities: Optional[Dict[str, np.ndarray]] = None,
        class_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """
        Evaluate multiple models.

        Args:
            y_true: True labels
            predictions: Dict of model_name -> predictions
            probabilities: Dict of model_name -> probabilities
            class_names: Class names

        Returns:
            Dict of model_name -> evaluation results
        """
        results = {}
        for model_name, y_pred in predictions.items():
            y_proba = probabilities.get(model_name) if probabilities else None
            results[model_name] = self.evaluate(
                y_true, y_pred, y_proba, class_names, model_name
            )
        return results

    def get_comparison_table(self) -> pd.DataFrame:
        """
        Get comparison table of all evaluated models.

        Returns:
            DataFrame with model comparison
        """
        if not self.results:
            return pd.DataFrame()

        rows = []
        for model_name, res in self.results.items():
            rows.append({
                "Model": model_name,
                "Accuracy": round(res["accuracy"], 4),
                "Precision": round(res["precision"], 4),
                "Recall": round(res["recall"], 4),
                "F1-Score": round(res["f1_score"], 4),
                "ROC-AUC": round(res["roc_auc"], 4) if res["roc_auc"] else "N/A",
            })

        df = pd.DataFrame(rows)
        return df.sort_values("Accuracy", ascending=False).reset_index(drop=True)

    def get_best_model(self, metric: str = "accuracy") -> Optional[str]:
        """
        Get the best model name based on a metric.

        Args:
            metric: Metric to optimize ('accuracy', 'f1_score', 'precision', 'recall', 'roc_auc')

        Returns:
            Best model name or None
        """
        if not self.results:
            return None

        valid_metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        if metric not in valid_metrics:
            metric = "accuracy"

        best_model = max(
            self.results.keys(),
            key=lambda k: self.results[k].get(metric, 0) or 0
        )
        return best_model

    def plot_confusion_matrix(
        self,
        model_name: str,
        normalize: bool = False,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Plot confusion matrix heatmap.

        Args:
            model_name: Model to plot
            normalize: Normalize by row (true class)
            title: Plot title

        Returns:
            Plotly figure
        """
        if model_name not in self.results:
            raise ValueError(f"Model {model_name} not evaluated")

        cm = np.array(self.results[model_name]["confusion_matrix"])
        class_names = self.results[model_name]["class_names"]

        if normalize:
            cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
            cm = np.nan_to_num(cm)
            text_template = "%{z:.2%}"
            colorbar_title = "Normalized Count"
        else:
            text_template = "%{z}"
            colorbar_title = "Count"

        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            colorscale="Blues",
            text=cm,
            texttemplate=text_template,
            textfont={"size": 14},
            colorbar={"title": colorbar_title},
            hoverongaps=False,
        ))

        fig.update_layout(
            title=title or f"Confusion Matrix - {model_name}",
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            width=500,
            height=450,
            margin=dict(l=50, r=50, t=80, b=50),
        )

        return fig

    def plot_model_comparison(
        self,
        metrics: Optional[List[str]] = None,
        title: str = "Model Performance Comparison",
    ) -> go.Figure:
        """
        Plot model comparison bar chart.

        Args:
            metrics: List of metrics to compare
            title: Plot title

        Returns:
            Plotly figure
        """
        if not self.results:
            return go.Figure()

        if metrics is None:
            metrics = ["accuracy", "precision", "recall", "f1_score"]

        model_names = list(self.results.keys())

        fig = go.Figure()

        for metric in metrics:
            values = [self.results[m].get(metric, 0) or 0 for m in model_names]
            fig.add_trace(go.Bar(
                name=metric.replace("_", " ").title(),
                x=model_names,
                y=values,
                text=[f"{v:.3f}" for v in values],
                textposition="auto",
            ))

        fig.update_layout(
            title=title,
            xaxis_title="Model",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1.05]),
            barmode="group",
            width=700,
            height=450,
            margin=dict(l=50, r=50, t=80, b=50),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        return fig

    def plot_roc_curves(
        self,
        title: str = "ROC Curves",
    ) -> go.Figure:
        """
        Plot ROC curves for models with probabilities.

        Args:
            title: Plot title

        Returns:
            Plotly figure
        """
        fig = go.Figure()

        has_roc = False
        for model_name, res in self.results.items():
            if res.get("roc_auc") is not None and self.y_proba is not None:
                # Note: This requires storing y_proba per model
                # For now, we'll just show AUC values
                has_roc = True

        if not has_roc:
            fig.add_annotation(
                text="No probability estimates available for ROC curves",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
            )

        fig.update_layout(
            title=title,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            width=600,
            height=450,
            margin=dict(l=50, r=50, t=80, b=50),
        )

        return fig

    def plot_per_class_metrics(
        self,
        model_name: str,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Plot per-class precision, recall, F1.

        Args:
            model_name: Model to plot
            title: Plot title

        Returns:
            Plotly figure
        """
        if model_name not in self.results:
            raise ValueError(f"Model {model_name} not evaluated")

        per_class = self.results[model_name]["per_class_metrics"]
        class_names = self.results[model_name]["class_names"]

        fig = go.Figure()

        for metric in ["precision", "recall", "f1_score"]:
            values = per_class[metric]
            fig.add_trace(go.Bar(
                name=metric.replace("_", " ").title(),
                x=class_names,
                y=values,
                text=[f"{v:.3f}" for v in values],
                textposition="auto",
            ))

        fig.update_layout(
            title=title or f"Per-Class Metrics - {model_name}",
            xaxis_title="Class",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1.05]),
            barmode="group",
            width=600,
            height=400,
            margin=dict(l=50, r=50, t=80, b=50),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        return fig

    def get_classification_report_df(self, model_name: str) -> pd.DataFrame:
        """
        Get classification report as DataFrame.

        Args:
            model_name: Model name

        Returns:
            Classification report DataFrame
        """
        if model_name not in self.results:
            return pd.DataFrame()

        report = self.results[model_name]["classification_report"]
        df = pd.DataFrame(report).transpose()
        return df.round(4)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    average: str = "weighted",
) -> Dict[str, float]:
    """
    Compute all metrics at once.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        average: Averaging method

    Returns:
        Dictionary of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    if y_proba is not None:
        try:
            if y_proba.shape[1] == 2:
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba, multi_class="ovr")
        except Exception:
            metrics["roc_auc"] = None

    return metrics


if __name__ == "__main__":
    # Test evaluation
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 0, 1, 1, 1])
    y_proba = np.array([
        [0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.6, 0.4],
        [0.7, 0.3], [0.3, 0.7], [0.4, 0.6], [0.1, 0.9]
    ])

    evaluator = ModelEvaluator()
    results = evaluator.evaluate(y_true, y_pred, y_proba, class_names=["REAL", "FAKE"], model_name="Test Model")

    print("Evaluation Results:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1-Score: {results['f1_score']:.4f}")
    print(f"ROC-AUC: {results['roc_auc']:.4f}")
    print("\nConfusion Matrix:")
    print(np.array(results['confusion_matrix']))
    print("\nComparison Table:")
    print(evaluator.get_comparison_table())