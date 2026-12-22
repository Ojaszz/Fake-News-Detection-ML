"""
NLP Text Preprocessing Module for Fake News Detection
Handles text cleaning, tokenization, stopword removal, and stemming/lemmatization
"""

import re
import string
import warnings
from typing import List, Optional, Union

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

warnings.filterwarnings("ignore")

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)

try:
    nltk.data.find("corpora/omw-1.4")
except LookupError:
    nltk.download("omw-1.4", quiet=True)


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline for NLP tasks.

    Supports:
    - Lowercasing
    - HTML tag removal
    - Punctuation removal
    - Whitespace normalization
    - Tokenization
    - Stopword removal
    - Stemming or Lemmatization
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_html: bool = True,
        remove_punctuation: bool = True,
        remove_extra_whitespace: bool = True,
        remove_stopwords: bool = True,
        stemming: bool = False,
        lemmatization: bool = True,
        language: str = "english",
        custom_stopwords: Optional[List[str]] = None,
    ):
        """
        Initialize the text preprocessor.

        Args:
            lowercase: Convert text to lowercase
            remove_html: Remove HTML tags
            remove_punctuation: Remove punctuation
            remove_extra_whitespace: Normalize whitespace
            remove_stopwords: Remove stopwords
            stemming: Apply Porter stemming
            lemmatization: Apply WordNet lemmatization
            language: Language for stopwords
            custom_stopwords: Additional stopwords to remove
        """
        self.lowercase = lowercase
        self.remove_html = remove_html
        self.remove_punctuation = remove_punctuation
        self.remove_extra_whitespace = remove_extra_whitespace
        self.remove_stopwords = remove_stopwords
        self.stemming = stemming
        self.lemmatization = lemmatization
        self.language = language

        self.stop_words = set(stopwords.words(language))
        if custom_stopwords:
            self.stop_words.update(custom_stopwords)

        self.stemmer = PorterStemmer() if stemming else None
        self.lemmatizer = WordNetLemmatizer() if lemmatization else None

        self.html_pattern = re.compile(r"<[^>]+>")
        self.punctuation_table = str.maketrans("", "", string.punctuation)
        self.whitespace_pattern = re.compile(r"\s+")

    def clean_text(self, text: str) -> str:
        """
        Apply all cleaning operations to a single text string.

        Args:
            text: Input text string

        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""

        if self.lowercase:
            text = text.lower()

        if self.remove_html:
            text = self.html_pattern.sub(" ", text)

        if self.remove_punctuation:
            text = text.translate(self.punctuation_table)

        if self.remove_extra_whitespace:
            text = self.whitespace_pattern.sub(" ", text).strip()

        return text

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text: Input text string

        Returns:
            List of tokens
        """
        return word_tokenize(text)

    def remove_stopwords_from_tokens(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.

        Args:
            tokens: List of tokens

        Returns:
            Filtered token list
        """
        return [token for token in tokens if token not in self.stop_words]

    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """
        Apply stemming to tokens.

        Args:
            tokens: List of tokens

        Returns:
            Stemmed tokens
        """
        if self.stemmer:
            return [self.stemmer.stem(token) for token in tokens]
        return tokens

    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Apply lemmatization to tokens.

        Args:
            tokens: List of tokens

        Returns:
            Lemmatized tokens
        """
        if self.lemmatizer:
            return [self.lemmatizer.lemmatize(token) for token in tokens]
        return tokens

    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline for a single text.

        Args:
            text: Input text string

        Returns:
            Preprocessed text string
        """
        text = self.clean_text(text)
        tokens = self.tokenize(text)

        if self.remove_stopwords:
            tokens = self.remove_stopwords_from_tokens(tokens)

        if self.stemming:
            tokens = self.stem_tokens(tokens)
        elif self.lemmatization:
            tokens = self.lemmatize_tokens(tokens)

        return " ".join(tokens)

    def preprocess_series(self, series: pd.Series) -> pd.Series:
        """
        Apply preprocessing to a pandas Series.

        Args:
            series: Pandas Series of text data

        Returns:
            Series of preprocessed text
        """
        return series.apply(self.preprocess)

    def preprocess_dataframe(
        self,
        df: pd.DataFrame,
        text_columns: Union[str, List[str]],
        new_column_suffix: str = "_clean"
    ) -> pd.DataFrame:
        """
        Apply preprocessing to specified columns in a DataFrame.

        Args:
            df: Input DataFrame
            text_columns: Column name(s) to preprocess
            new_column_suffix: Suffix for new cleaned columns

        Returns:
            DataFrame with added cleaned columns
        """
        if isinstance(text_columns, str):
            text_columns = [text_columns]

        df = df.copy()
        for col in text_columns:
            if col in df.columns:
                new_col = f"{col}{new_column_suffix}"
                df[new_col] = self.preprocess_series(df[col])

        return df


def preprocess_text(
    text: str,
    lowercase: bool = True,
    remove_html: bool = True,
    remove_punctuation: bool = True,
    remove_extra_whitespace: bool = True,
    remove_stopwords: bool = True,
    stemming: bool = False,
    lemmatization: bool = True,
) -> str:
    """
    Convenience function for quick text preprocessing.

    Args:
        text: Input text string
        lowercase: Convert to lowercase
        remove_html: Remove HTML tags
        remove_punctuation: Remove punctuation
        remove_extra_whitespace: Normalize whitespace
        remove_stopwords: Remove stopwords
        stemming: Apply stemming
        lemmatization: Apply lemmatization

    Returns:
        Preprocessed text
    """
    preprocessor = TextPreprocessor(
        lowercase=lowercase,
        remove_html=remove_html,
        remove_punctuation=remove_punctuation,
        remove_extra_whitespace=remove_extra_whitespace,
        remove_stopwords=remove_stopwords,
        stemming=stemming,
        lemmatization=lemmatization,
    )
    return preprocessor.preprocess(text)


if __name__ == "__main__":
    sample_text = "<p>This is a SAMPLE text with HTML tags, PUNCTUATION!!! And extra   whitespace.</p>"
    print(f"Original: {sample_text}")
    print(f"Cleaned: {preprocess_text(sample_text)}")