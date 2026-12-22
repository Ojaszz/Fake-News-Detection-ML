"""
Explainability Module for Fake News Detection
Provides model interpretation and feature importance analysis
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")


class ModelExplainer:
    """
    Explains model predictions using feature weights and importance.
    """

    def __init__(
        self,
        model: Any,
        vectorizer: Any,
        class_names: Optional[List[str]] = None,
    ):
        """
        Initialize explainer.

        Args:
            model: Trained model
            vectorizer: Fitted TF-IDF vectorizer
            class_names: Class label names
        """
        self.model = model
        self.vectorizer = vectorizer
        self.class_names = class_names or ["REAL", "FAKE"]
        self.feature_names = vectorizer.get_feature_names() if hasattr(vectorizer, "get_feature_names") else []

    def get_global_feature_importance(
        self,
        top_n: int = 50,
        class_index: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Get global feature importance from model coefficients.

        Args:
            top_n: Number of top features
            class_index: Specific class index (for multiclass)

        Returns:
            DataFrame with feature importance
        """
        if not hasattr(self.model, "coef_"):
            return pd.DataFrame()

        coef = self.model.coef_

        if coef.ndim == 1:
            # Binary classification
            importance = coef
        elif class_index is not None:
            importance = coef[class_index]
        else:
            # Average absolute importance across classes
            importance = np.mean(np.abs(coef), axis=0)

        # Create DataFrame
        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance,
        })

        # Add absolute importance for sorting
        df["abs_importance"] = np.abs(df["importance"])
        df = df.sort_values("abs_importance", ascending=False).head(top_n)
        df = df.drop("abs_importance", axis=1).reset_index(drop=True)

        return df

    def get_class_specific_features(
        self,
        top_n: int = 20,
    ) -> Dict[str, pd.DataFrame]:
        """
        Get top features for each class.

        Args:
            top_n: Number of top features per class

        Returns:
            Dictionary mapping class name to feature DataFrame
        """
        if not hasattr(self.model, "coef_"):
            return {}

        coef = self.model.coef_
        results = {}

        if coef.ndim == 1:
            # Binary: positive coefficients -> class 1, negative -> class 0
            pos_idx = np.argsort(coef)[-top_n:][::-1]
            neg_idx = np.argsort(coef)[:top_n]

            results[self.class_names[1]] = pd.DataFrame({
                "feature": [self.feature_names[i] for i in pos_idx],
                "weight": coef[pos_idx],
            })

            results[self.class_names[0]] = pd.DataFrame({
                "feature": [self.feature_names[i] for i in neg_idx],
                "weight": coef[neg_idx],
            })
        else:
            # Multiclass
            for i, class_name in enumerate(self.class_names):
                idx = np.argsort(coef[i])[-top_n:][::-1]
                results[class_name] = pd.DataFrame({
                    "feature": [self.feature_names[j] for j in idx],
                    "weight": coef[i][idx],
                })

        return results

    def explain_prediction(
        self,
        text: str,
        top_n: int = 20,
    ) -> Dict:
        """
        Explain a single prediction.

        Args:
            text: Input text
            top_n: Number of top features to show

        Returns:
            Explanation dictionary
        """
        # Transform text
        X = self.vectorizer.transform([text])

        # Get non-zero features
        nonzero_indices = X.nonzero()[1]
        tfidf_values = X.data

        # Get feature contributions
        if hasattr(self.model, "coef_"):
            coef = self.model.coef_
            if coef.ndim == 1:
                contributions = coef[nonzero_indices] * tfidf_values
            else:
                # For multiclass, use predicted class
                pred = self.model.predict(X)[0]
                pred_idx = pred if isinstance(pred, int) else self.class_names.index(pred)
                contributions = coef[pred_idx, nonzero_indices] * tfidf_values

            # Create feature contributions DataFrame
            contrib_df = pd.DataFrame({
                "feature": [self.feature_names[i] for i in nonzero_indices],
                "tfidf_value": tfidf_values,
                "coefficient": coef[nonzero_indices] if coef.ndim == 1 else coef[pred_idx, nonzero_indices],
                "contribution": contributions,
            })
            contrib_df["abs_contribution"] = np.abs(contrib_df["contribution"])
            contrib_df = contrib_df.sort_values("abs_contribution", ascending=False).head(top_n)
        else:
            contrib_df = pd.DataFrame()

        # Get top TF-IDF features
        if hasattr(self.vectorizer, "get_top_features"):
            top_tfidf = self.vectorizer.get_top_features(text, top_n)
        else:
            top_tfidf = []

        return {
            "text": text,
            "feature_contributions": contrib_df.to_dict("records"),
            "top_tfidf_features": [
                {"feature": f, "tfidf_score": float(s)} for f, s in top_tfidf
            ],
        }

    def plot_global_importance(
        self,
        top_n: int = 30,
        class_index: Optional[int] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Plot global feature importance.

        Args:
            top_n: Number of features
            class_index: Specific class
            title: Plot title

        Returns:
            Plotly figure
        """
        df = self.get_global_feature_importance(top_n, class_index)

        if df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="Feature importance not available for this model",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
            )
            return fig

        colors = ["red" if x < 0 else "blue" for x in df["importance"]]

        fig = go.Figure(go.Bar(
            x=df["importance"],
            y=df["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{x:.3f}" for x in df["importance"]],
            textposition="auto",
        ))

        fig.update_layout(
            title=title or "Global Feature Importance",
            xaxis_title="Coefficient Weight",
            yaxis_title="Feature",
            yaxis=dict(autorange="reversed"),
            width=700,
            height=max(400, top_n * 20),
            margin=dict(l=150, r=50, t=80, b=50),
        )

        return fig

    def plot_class_features(
        self,
        top_n: int = 15,
        title: str = "Top Features per Class",
    ) -> go.Figure:
        """
        Plot top features for each class.

        Args:
            top_n: Features per class
            title: Plot title

        Returns:
            Plotly figure
        """
        class_features = self.get_class_specific_features(top_n)

        if not class_features:
            fig = go.Figure()
            fig.add_annotation(
                text="Class-specific features not available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
            )
            return fig

        n_classes = len(class_features)
        fig = go.Figure()

        colors = px.colors.qualitative.Set2[:n_classes]

        for i, (class_name, df) in enumerate(class_features.items()):
            fig.add_trace(go.Bar(
                name=class_name,
                x=df["weight"],
                y=df["feature"],
                orientation="h",
                marker_color=colors[i % len(colors)],
                text=[f"{x:.3f}" for x in df["weight"]],
                textposition="auto",
            ))

        fig.update_layout(
            title=title,
            xaxis_title="Coefficient Weight",
            yaxis_title="Feature",
            yaxis=dict(autorange="reversed"),
            barmode="relative",
            width=800,
            height=max(400, top_n * n_classes * 18),
            margin=dict(l=150, r=50, t=80, b=50),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        return fig

    def plot_prediction_explanation(
        self,
        text: str,
        top_n: int = 15,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Plot explanation for a single prediction.

        Args:
            text: Input text
            top_n: Number of features
            title: Plot title

        Returns:
            Plotly figure
        """
        explanation = self.explain_prediction(text, top_n)
        contrib_data = explanation["feature_contributions"]

        if not contrib_data:
            fig = go.Figure()
            fig.add_annotation(
                text="Explanation not available for this model",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
            )
            return fig

        df = pd.DataFrame(contrib_data)
        colors = ["red" if x < 0 else "green" for x in df["contribution"]]

        fig = go.Figure(go.Bar(
            x=df["contribution"],
            y=df["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{x:.3f}" for x in df["contribution"]],
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>TF-IDF: %{customdata[0]:.3f}<br>Coefficient: %{customdata[1]:.3f}<br>Contribution: %{x:.3f}<extra></extra>",
            customdata=df[["tfidf_value", "coefficient"]].values,
        ))

        pred = self.model.predict(self.vectorizer.transform([text]))[0]
        pred_label = pred if isinstance(pred, str) else self.class_names[pred]

        fig.update_layout(
            title=title or f"Prediction Explanation: {pred_label}",
            xaxis_title="Contribution to Prediction",
            yaxis_title="Feature",
            yaxis=dict(autorange="reversed"),
            width=700,
            height=max(400, top_n * 22),
            margin=dict(l=150, r=50, t=80, b=50),
        )

        return fig


def create_explanation_summary(
    explainer: ModelExplainer,
    text: str,
) -> str:
    """
    Create a human-readable explanation summary.

    Args:
        explainer: ModelExplainer instance
        text: Input text

    Returns:
        Formatted explanation string
    """
    explanation = explainer.explain_prediction(text)
    contributions = explanation["feature_contributions"]

    if not contributions:
        return "Model does not support feature-level explanations."

    pred = explainer.model.predict(explainer.vectorizer.transform([text]))[0]
    pred_label = pred if isinstance(pred, str) else explainer.class_names[pred]

    # Get top positive and negative contributors
    pos_contrib = [c for c in contributions if c["contribution"] > 0]
    neg_contrib = [c for c in contributions if c["contribution"] < 0]

    pos_contrib.sort(key=lambda x: x["contribution"], reverse=True)
    neg_contrib.sort(key=lambda x: x["contribution"])

    lines = [
        f"Prediction: {pred_label}",
        "",
        "Top features pushing toward FAKE:",
    ]

    for c in pos_contrib[:5]:
        lines.append(f"  • {c['feature']} (contribution: {c['contribution']:.3f})")

    lines.append("")
    lines.append("Top features pushing toward REAL:")

    for c in neg_contrib[:5]:
        lines.append(f"  • {c['feature']} (contribution: {c['contribution']:.3f})")

    lines.append("")
    lines.append(
        "Note: These are model associations learned from training data, "
        "not proof of misinformation or factual accuracy."
    )

    return "\n".join(lines)


def get_model_assumptions_disclaimer() -> str:
    """
    Get standard disclaimer about model limitations.

    Returns:
        Disclaimer text
    """
    return (
        "⚠️ **Important Disclaimer**: This model predicts whether news content "
        "**resembles patterns** found in the training data labeled as 'fake' or 'real'. "
        "It does **not** verify factual accuracy, check sources, or establish ground truth. "
        "Predictions are based on linguistic patterns and statistical associations only. "
        "Always verify important news through multiple reputable sources."
    )


if __name__ == "__main__":
    # Test explainability
    from scipy.sparse import csr_matrix

    class DummyModel:
        def __init__(self):
            self.coef_ = np.random.randn(20)

        def predict(self, X):
            return np.array([1])

    class DummyVectorizer:
        def __init__(self):
            self.feature_names = [f"word_{i}" for i in range(20)]

        def get_feature_names(self):
            return self.feature_names

        def transform(self, texts):
            return csr_matrix(np.random.rand(len(texts), 20))

        def get_top_features(self, text, top_n):
            return [(f"word_{i}", np.random.rand()) for i in range(top_n)]

    explainer = ModelExplainer(
        model=DummyModel(),
        vectorizer=DummyVectorizer(),
        class_names=["REAL", "FAKE"]
    )

    print("Global importance:")
    print(explainer.get_global_feature_importance(10))

    print("\nClass-specific features:")
    print(explainer.get_class_specific_features(5))

    print("\nPrediction explanation:")
    exp = explainer.explain_prediction("test text", 5)
    print(exp)

    print("\nExplanation summary:")
    print(create_explanation_summary(explainer, "test text"))