"""
Feature Extraction Module for Fake News Detection
Implements TF-IDF vectorization with n-gram support
"""

import warnings
from typing import List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")


class TFIDFExtractor:
    """
    TF-IDF Feature Extraction for text classification.

    Supports:
    - Unigrams and bigrams (configurable n-gram range)
    - Configurable maximum features
    - Sublinear TF scaling
    - Min/max document frequency filtering
    """

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: int = 10000,
        min_df: Union[int, float] = 2,
        max_df: Union[int, float] = 0.95,
        sublinear_tf: bool = True,
        lowercase: bool = True,
        strip_accents: Optional[str] = "unicode",
        analyzer: str = "word",
        token_pattern: Optional[str] = None,
        stop_words: Optional[Union[str, List[str]]] = "english",
    ):
        """
        Initialize TF-IDF extractor.

        Args:
            ngram_range: Range of n-grams (min_n, max_n)
            max_features: Maximum number of features
            min_df: Minimum document frequency
            max_df: Maximum document frequency (fraction or count)
            sublinear_tf: Apply sublinear TF scaling (1 + log(tf))
            lowercase: Convert to lowercase
            strip_accents: Strip accents ('unicode', 'ascii', or None)
            analyzer: 'word' or 'char'
            token_pattern: Regex pattern for tokenization
            stop_words: Stop words to remove
        """
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.lowercase = lowercase
        self.strip_accents = strip_accents
        self.analyzer = analyzer
        self.token_pattern = token_pattern
        self.stop_words = stop_words

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.feature_names: Optional[List[str]] = None
        self.is_fitted = False

    def _create_vectorizer(self) -> TfidfVectorizer:
        """Create and configure the TF-IDF vectorizer."""
        params = {
            "ngram_range": self.ngram_range,
            "max_features": self.max_features,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "sublinear_tf": self.sublinear_tf,
            "lowercase": self.lowercase,
            "strip_accents": self.strip_accents,
            "analyzer": self.analyzer,
            "stop_words": self.stop_words,
        }
        if self.token_pattern is not None:
            params["token_pattern"] = self.token_pattern
        return TfidfVectorizer(**params)

    def fit(self, texts: Union[pd.Series, List[str], np.ndarray]) -> "TFIDFExtractor":
        """
        Fit the vectorizer on training texts.

        Args:
            texts: Training text data

        Returns:
            Self for chaining
        """
        if isinstance(texts, pd.Series):
            texts = texts.tolist()
        elif isinstance(texts, np.ndarray):
            texts = texts.tolist()

        self.vectorizer = self._create_vectorizer()
        self.vectorizer.fit(texts)

        self.feature_names = self.vectorizer.get_feature_names_out().tolist()
        self.is_fitted = True

        return self

    def transform(
        self, texts: Union[pd.Series, List[str], np.ndarray]
    ) -> np.ndarray:
        """
        Transform texts to TF-IDF features.

        Args:
            texts: Text data to transform

        Returns:
            TF-IDF feature matrix
        """
        if not self.is_fitted or self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")

        if isinstance(texts, pd.Series):
            texts = texts.tolist()
        elif isinstance(texts, np.ndarray):
            texts = texts.tolist()

        return self.vectorizer.transform(texts)

    def fit_transform(
        self, texts: Union[pd.Series, List[str], np.ndarray]
    ) -> np.ndarray:
        """
        Fit and transform in one step.

        Args:
            texts: Training text data

        Returns:
            TF-IDF feature matrix
        """
        if isinstance(texts, pd.Series):
            texts = texts.tolist()
        elif isinstance(texts, np.ndarray):
            texts = texts.tolist()

        self.vectorizer = self._create_vectorizer()
        features = self.vectorizer.fit_transform(texts)

        self.feature_names = self.vectorizer.get_feature_names_out().tolist()
        self.is_fitted = True

        return features

    def get_feature_names(self) -> List[str]:
        """
        Get feature names (vocabulary).

        Returns:
            List of feature names
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted")
        return self.feature_names

    def get_vocabulary(self) -> dict:
        """
        Get vocabulary mapping.

        Returns:
            Dictionary mapping terms to feature indices
        """
        if not self.is_fitted or self.vectorizer is None:
            raise ValueError("Vectorizer not fitted")
        return self.vectorizer.vocabulary_

    def get_idf_values(self) -> np.ndarray:
        """
        Get IDF values for each feature.

        Returns:
            Array of IDF values
        """
        if not self.is_fitted or self.vectorizer is None:
            raise ValueError("Vectorizer not fitted")
        return self.vectorizer.idf_

    def get_top_features(
        self, text: str, top_n: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Get top TF-IDF features for a single text.

        Args:
            text: Input text
            top_n: Number of top features to return

        Returns:
            List of (feature_name, tfidf_score) tuples
        """
        if not self.is_fitted or self.vectorizer is None:
            raise ValueError("Vectorizer not fitted")

        tfidf_vector = self.vectorizer.transform([text])
        feature_indices = tfidf_vector.nonzero()[1]
        scores = tfidf_vector.data

        feature_scores = list(zip(
            [self.feature_names[i] for i in feature_indices],
            scores
        ))

        feature_scores.sort(key=lambda x: x[1], reverse=True)
        return feature_scores[:top_n]

    def save(self, filepath: str) -> None:
        """
        Save the fitted vectorizer to disk.

        Args:
            filepath: Path to save the vectorizer
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Nothing to save.")

        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "feature_names": self.feature_names,
                "params": {
                    "ngram_range": self.ngram_range,
                    "max_features": self.max_features,
                    "min_df": self.min_df,
                    "max_df": self.max_df,
                    "sublinear_tf": self.sublinear_tf,
                    "lowercase": self.lowercase,
                    "strip_accents": self.strip_accents,
                    "analyzer": self.analyzer,
                    "token_pattern": self.token_pattern,
                    "stop_words": self.stop_words,
                }
            },
            filepath
        )

    @classmethod
    def load(cls, filepath: str) -> "TFIDFExtractor":
        """
        Load a fitted vectorizer from disk.

        Args:
            filepath: Path to load the vectorizer from

        Returns:
            Loaded TFIDFExtractor instance
        """
        data = joblib.load(filepath)

        extractor = cls(**data["params"])
        extractor.vectorizer = data["vectorizer"]
        extractor.feature_names = data["feature_names"]
        extractor.is_fitted = True

        return extractor


def create_tfidf_features(
    X_train: Union[pd.Series, List[str]],
    X_test: Union[pd.Series, List[str]],
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 10000,
    min_df: Union[int, float] = 2,
    max_df: Union[int, float] = 0.95,
) -> Tuple[np.ndarray, np.ndarray, TFIDFExtractor]:
    """
    Convenience function to create TF-IDF features for train and test sets.

    Args:
        X_train: Training texts
        X_test: Test texts
        ngram_range: N-gram range
        max_features: Maximum features
        min_df: Minimum document frequency
        max_df: Maximum document frequency

    Returns:
        X_train_tfidf, X_test_tfidf, fitted_extractor
    """
    extractor = TFIDFExtractor(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
    )

    X_train_tfidf = extractor.fit_transform(X_train)
    X_test_tfidf = extractor.transform(X_test)

    return X_train_tfidf, X_test_tfidf, extractor


if __name__ == "__main__":
    # Test the feature extraction
    sample_texts = [
        "government announces new policy",
        "scientists discover miracle cure",
        "stock market reaches high",
        "breaking news alien invasion",
    ]

    extractor = TFIDFExtractor(ngram_range=(1, 2), max_features=100)
    features = extractor.fit_transform(sample_texts)

    print(f"Feature matrix shape: {features.shape}")
    print(f"Number of features: {len(extractor.get_feature_names())}")
    print(f"Feature names (first 20): {extractor.get_feature_names()[:20]}")
    print(f"\nTop features for first text:")
    print(extractor.get_top_features(sample_texts[0], 10))