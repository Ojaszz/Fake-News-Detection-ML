"""
Dataset Management Module for Fake News Detection
Handles data loading, validation, exploration, and preprocessing
"""

import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")


class DatasetManager:
    """
    Manages dataset loading, validation, and exploration for fake news detection.
    """

    REQUIRED_COLUMNS = ["text", "label"]
    OPTIONAL_COLUMNS = ["headline", "id", "date", "source"]

    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.text_column: Optional[str] = None
        self.label_column: Optional[str] = None
        self.headline_column: Optional[str] = None
        self.validation_results: Dict = {}

    def load_csv(self, file_path: str, encoding: str = "utf-8") -> pd.DataFrame:
        """
        Load dataset from CSV file.

        Args:
            file_path: Path to CSV file
            encoding: File encoding

        Returns:
            Loaded DataFrame
        """
        try:
            self.df = pd.read_csv(file_path, encoding=encoding)
            return self.df
        except UnicodeDecodeError:
            try:
                self.df = pd.read_csv(file_path, encoding="latin-1")
                return self.df
            except Exception as e:
                raise ValueError(f"Failed to load CSV: {str(e)}")
        except Exception as e:
            raise ValueError(f"Failed to load CSV: {str(e)}")

    def load_uploaded_file(self, uploaded_file) -> pd.DataFrame:
        """
        Load dataset from Streamlit uploaded file.

        Args:
            uploaded_file: Streamlit uploaded file object

        Returns:
            Loaded DataFrame
        """
        try:
            self.df = pd.read_csv(uploaded_file)
            return self.df
        except Exception as e:
            raise ValueError(f"Failed to load uploaded file: {str(e)}")

    def validate_dataset(
        self,
        df: pd.DataFrame,
        text_column: str,
        label_column: str,
        headline_column: Optional[str] = None
    ) -> Dict:
        """
        Validate dataset structure and content.

        Args:
            df: DataFrame to validate
            text_column: Name of text/content column
            label_column: Name of label column
            headline_column: Optional name of headline column

        Returns:
            Validation results dictionary
        """
        results = {
            "is_valid": True,
            "errors": [],
            "warnings": [],
            "info": {},
        }

        self.text_column = text_column
        self.label_column = label_column
        self.headline_column = headline_column

        # Check required columns exist
        missing_cols = []
        for col in [text_column, label_column]:
            if col not in df.columns:
                missing_cols.append(col)

        if missing_cols:
            results["is_valid"] = False
            results["errors"].append(f"Missing required columns: {missing_cols}")

        if headline_column and headline_column not in df.columns:
            results["warnings"].append(f"Headline column '{headline_column}' not found")

        if not results["is_valid"]:
            return results

        # Store validated dataframe
        self.df = df.copy()

        # Basic info
        results["info"]["total_records"] = len(df)
        results["info"]["columns"] = list(df.columns)
        results["info"]["dtypes"] = df.dtypes.to_dict()

        # Check for missing values
        missing_text = df[text_column].isnull().sum()
        missing_label = df[label_column].isnull().sum()

        if missing_text > 0:
            results["warnings"].append(f"Text column has {missing_text} missing values")
        if missing_label > 0:
            results["warnings"].append(f"Label column has {missing_label} missing values")

        results["info"]["missing_values"] = {
            "text": int(missing_text),
            "label": int(missing_label),
        }

        # Check for duplicates
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            results["warnings"].append(f"Found {duplicate_count} duplicate rows")
        results["info"]["duplicates"] = int(duplicate_count)

        # Label distribution
        label_counts = df[label_column].value_counts()
        results["info"]["label_distribution"] = label_counts.to_dict()
        results["info"]["num_classes"] = len(label_counts)

        # Check class balance
        if len(label_counts) >= 2:
            min_class = label_counts.min()
            max_class = label_counts.max()
            imbalance_ratio = max_class / min_class if min_class > 0 else float("inf")
            results["info"]["class_imbalance_ratio"] = round(imbalance_ratio, 2)
            if imbalance_ratio > 10:
                results["warnings"].append(
                    f"Severe class imbalance detected (ratio: {imbalance_ratio:.1f}:1)"
                )
            elif imbalance_ratio > 3:
                results["warnings"].append(
                    f"Moderate class imbalance detected (ratio: {imbalance_ratio:.1f}:1)"
                )

        # Text length statistics
        text_lengths = df[text_column].astype(str).str.len()
        results["info"]["text_length_stats"] = {
            "mean": round(text_lengths.mean(), 1),
            "median": round(text_lengths.median(), 1),
            "min": int(text_lengths.min()),
            "max": int(text_lengths.max()),
            "std": round(text_lengths.std(), 1),
        }

        # Word count statistics
        word_counts = df[text_column].astype(str).str.split().str.len()
        results["info"]["word_count_stats"] = {
            "mean": round(word_counts.mean(), 1),
            "median": round(word_counts.median(), 1),
            "min": int(word_counts.min()),
            "max": int(word_counts.max()),
        }

        self.validation_results = results
        return results

    def clean_dataset(self) -> pd.DataFrame:
        """
        Clean the validated dataset by handling missing values and duplicates.

        Returns:
            Cleaned DataFrame
        """
        if self.df is None:
            raise ValueError("No dataset loaded. Call validate_dataset first.")

        df = self.df.copy()

        # Remove rows with missing text or label
        original_len = len(df)
        df = df.dropna(subset=[self.text_column, self.label_column])

        # Remove duplicates
        df = df.drop_duplicates()

        # Reset index
        df = df.reset_index(drop=True)

        removed = original_len - len(df)
        if removed > 0:
            self.validation_results["info"]["records_removed_cleaning"] = removed

        self.df = df
        return df

    def get_preview(self, n_rows: int = 10) -> pd.DataFrame:
        """
        Get preview of the dataset.

        Args:
            n_rows: Number of rows to preview

        Returns:
            Preview DataFrame
        """
        if self.df is None:
            return pd.DataFrame()
        return self.df.head(n_rows)

    def get_label_distribution(self) -> pd.Series:
        """
        Get label distribution.

        Returns:
            Label counts Series
        """
        if self.df is None or self.label_column is None:
            return pd.Series()
        return self.df[self.label_column].value_counts()

    def get_combined_text(self) -> pd.Series:
        """
        Get combined text from headline and text columns.

        Returns:
            Series of combined text
        """
        if self.df is None:
            return pd.Series()

        if self.headline_column and self.headline_column in self.df.columns:
            # Combine headline and text
            combined = (
                self.df[self.headline_column].astype(str).fillna("")
                + " "
                + self.df[self.text_column].astype(str).fillna("")
            )
        else:
            combined = self.df[self.text_column].astype(str).fillna("")

        return combined

    def prepare_train_test_data(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True
    ) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """
        Prepare train-test split.

        Args:
            test_size: Proportion of test set
            random_state: Random seed
            stratify: Whether to stratify by label

        Returns:
            X_train, X_test, y_train, y_test
        """
        from sklearn.model_selection import train_test_split

        if self.df is None:
            raise ValueError("No dataset loaded")

        X = self.get_combined_text()
        y = self.df[self.label_column]

        stratify_param = y if stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_param
        )

        return X_train, X_test, y_train, y_test

    def get_dataset_info(self) -> Dict:
        """
        Get comprehensive dataset information.

        Returns:
            Dictionary with dataset info
        """
        if self.df is None:
            return {}

        return self.validation_results.get("info", {})


def load_sample_dataset() -> pd.DataFrame:
    """
    Load the built-in sample dataset for testing.

    Returns:
        Sample DataFrame
    """
    import os

    sample_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "sample_news.csv"
    )
    sample_path = os.path.abspath(sample_path)

    if os.path.exists(sample_path):
        return pd.read_csv(sample_path)

    # Fallback: create minimal sample
    data = {
        "headline": [
            "Government announces new policy",
            "Scientists discover miracle cure",
            "Stock market reaches all-time high",
        ],
        "text": [
            "The government announced a new economic policy today.",
            "Researchers found a cure that works instantly.",
            "Markets surged to record levels yesterday.",
        ],
        "label": ["REAL", "FAKE", "REAL"],
    }
    return pd.DataFrame(data)


if __name__ == "__main__":
    dm = DatasetManager()
    df = load_sample_dataset()
    print("Sample dataset loaded:")
    print(df)
    print("\nValidation:")
    results = dm.validate_dataset(df, "text", "label", "headline")
    print(results)