# Fake News Detection Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

An interactive machine learning application that analyzes news headlines and article text to predict whether content resembles patterns found in training data labeled as fake news or reliable news.

> ⚠️ **Important Disclaimer**: This system predicts **similarity to training data patterns** only. It does **not** verify factual accuracy, check sources, or establish ground truth. Predictions are based on linguistic patterns and statistical associations learned from labeled examples. Always verify important news through multiple reputable sources.

---

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Features](#features)
- [Machine Learning Workflow](#machine-learning-workflow)
- [NLP Preprocessing](#nlp-preprocessing)
- [TF-IDF Feature Extraction](#tf-idf-feature-extraction)
- [Algorithms Implemented](#algorithms-implemented)
- [Evaluation Methodology](#evaluation-methodology)
- [Dataset Instructions](#dataset-instructions)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## 🎯 Problem Statement

The proliferation of fake news and misinformation on social media and online platforms poses a significant challenge to informed decision-making and public discourse. Manual fact-checking is time-consuming and cannot scale to the volume of content produced daily.

This project addresses the problem by building an automated machine learning pipeline that:
1. Learns linguistic and statistical patterns from labeled news articles
2. Classifies new, unseen articles as resembling "fake" or "reliable" patterns
3. Provides explainable predictions with confidence scores
4. Serves as an educational demonstration of NLP and ML techniques

---

## ✨ Features

### 🏠 Professional Dashboard
- Modern dark/light theme support
- Real-time metrics: total records, class distribution, best model, predictions made
- Interactive performance comparison charts
- Recent prediction history

### 📊 Dataset Management
- CSV upload with automatic encoding detection
- Column mapping (text, label, optional headline)
- Data validation with detailed reports
- Missing value and duplicate detection
- Class distribution visualization
- Text length statistics

### ⚙️ NLP Preprocessing
- Lowercasing
- HTML tag removal
- Punctuation removal
- Whitespace normalization
- Tokenization (NLTK)
- Stopword removal (NLTK English)
- Optional stemming (Porter) or lemmatization (WordNet)

### 🔧 TF-IDF Feature Extraction
- Unigrams and bigrams (configurable n-gram range)
- Configurable maximum features (default: 10,000)
- Min/max document frequency filtering
- Sublinear TF scaling
- Fitted only on training data (no data leakage)

### 🤖 Multiple ML Algorithms
| Algorithm | Type | Probability Support |
|-----------|------|---------------------|
| Logistic Regression | Linear | ✅ Native |
| Multinomial Naive Bayes | Probabilistic | ✅ Native |
| Linear SVM | Linear | ⚠️ Decision function |
| Random Forest | Ensemble | ✅ Native |

### 📈 Model Evaluation
- Stratified train-test split
- Stratified k-fold cross-validation
- Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion matrix heatmaps
- Per-class metrics
- Model comparison tables and charts

### 🔮 News Prediction
- Headline + article text input
- Real-time predictions with confidence
- Probability breakdown (where supported)
- Important keyword extraction (TF-IDF)
- Feature weight visualization (linear models)

### 🔍 Explainability
- Global feature importance (model coefficients)
- Class-specific top features
- Per-prediction feature contributions
- Human-readable explanation summaries
- Clear disclaimers about association vs. causation

### 📜 Prediction History
- Local CSV-based history tracking
- Timestamp, input text, prediction, confidence, model used
- Export to CSV
- Statistics dashboard

---

## 🔄 Machine Learning Workflow

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐     ┌──────────────────┐
│   Raw Data  │────▶│ Preprocessing │────▶│  TF-IDF Vector  │────▶│  Train Models    │
│  (CSV File) │     │  (Cleaning)  │     │  (Features)     │     │  (CV + Test)     │
└─────────────┘     └──────────────┘     └─────────────────┘     └──────────────────┘
                                                                         │
                                                                         ▼
                                                               ┌──────────────────┐
                                                               │  Evaluate &      │
                                                               │  Select Best     │
                                                               └──────────────────┘
                                                                         │
                                                                         ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐     ┌──────────────────┐
│  Predict    │◀────│  Vectorize   │◀────│  Preprocess     │◀────│  New Input Text  │
│  & Explain  │     │  (Saved)     │     │  (Saved)        │     │                  │
└─────────────┘     └──────────────┘     └─────────────────┘     └──────────────────┘
```

---

## 🧹 NLP Preprocessing

The preprocessing pipeline applies the following transformations in sequence:

1. **Lowercasing**: Converts all characters to lowercase for consistency
2. **HTML Removal**: Strips HTML/XML tags using regex
3. **Punctuation Removal**: Removes all punctuation marks
4. **Whitespace Normalization**: Collapses multiple spaces, tabs, newlines
5. **Tokenization**: Splits text into word tokens using NLTK's `word_tokenize`
6. **Stopword Removal**: Removes common English stopwords (NLTK corpus)
7. **Stemming/Lemmatization**: Reduces words to root form (optional, mutually exclusive)

```python
from modules.preprocessing import TextPreprocessor

preprocessor = TextPreprocessor(
    lowercase=True,
    remove_html=True,
    remove_punctuation=True,
    remove_extra_whitespace=True,
    remove_stopwords=True,
    stemming=False,
    lemmatization=True,  # Preferred over stemming
)

cleaned_text = preprocessor.preprocess(raw_text)
```

---

## 🔤 TF-IDF Feature Extraction

Term Frequency-Inverse Document Frequency (TF-IDF) converts text documents into numerical feature vectors:

- **Term Frequency (TF)**: How often a term appears in a document
- **Inverse Document Frequency (IDF)**: How rare a term is across all documents
- **TF-IDF = TF × IDF**: High for terms frequent in a document but rare globally

### Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ngram_range` | (1, 2) | Unigrams + bigrams |
| `max_features` | 10,000 | Vocabulary size limit |
| `min_df` | 2 | Ignore terms in fewer than 2 documents |
| `max_df` | 0.95 | Ignore terms in >95% of documents |
| `sublinear_tf` | True | Use 1 + log(TF) instead of raw TF |

### Critical: No Data Leakage

The vectorizer is **fit only on training data** and then applied to test data:

```python
# CORRECT - No leakage
extractor = TFIDFExtractor()
X_train_tfidf = extractor.fit_transform(X_train)  # Fit on train
X_test_tfidf = extractor.transform(X_test)        # Transform test only

# WRONG - Data leakage!
extractor.fit(pd.concat([X_train, X_test]))  # DON'T DO THIS
```

---

## 🤖 Algorithms Implemented

### 1. Logistic Regression
- **Type**: Linear classifier
- **Loss**: Logistic loss with L2 regularization
- **Strengths**: Interpretable coefficients, fast training, probabilistic output
- **Best for**: Baseline linear model, feature importance analysis

### 2. Multinomial Naive Bayes
- **Type**: Probabilistic (Bayes theorem with independence assumption)
- **Strengths**: Fast, works well with high-dimensional sparse features (TF-IDF)
- **Best for**: Text classification baseline, probabilistic interpretation

### 3. Linear SVM (Support Vector Machine)
- **Type**: Linear maximum-margin classifier
- **Strengths**: Effective in high dimensions, robust to overfitting
- **Note**: Uses decision function (not native probabilities); calibrated via sigmoid

### 4. Random Forest
- **Type**: Ensemble of decision trees
- **Strengths**: Captures non-linear interactions, feature importance, robust
- **Tradeoff**: Slower training, less interpretable than linear models

---

## 📊 Evaluation Methodology

### Data Split
- **Stratified Train-Test Split**: 80/20 by default (configurable)
- **Stratification**: Preserves class distribution in both splits

### Cross-Validation
- **Stratified K-Fold**: 5 folds by default (configurable)
- **Metrics per fold**: Accuracy (primary), can extend to others
- **Aggregation**: Mean ± standard deviation across folds

### Test Set Metrics
| Metric | Formula | Description |
|--------|---------|-------------|
| Accuracy | (TP+TN)/(TP+TN+FP+FN) | Overall correctness |
| Precision | TP/(TP+FP) | Positive prediction reliability |
| Recall | TP/(TP+FN) | Positive class coverage |
| F1-Score | 2×(P×R)/(P+R) | Harmonic mean of P & R |
| ROC-AUC | Area under ROC curve | Ranking quality (if probs available) |

### Visualization
- Confusion matrix heatmaps (normalized & raw)
- Grouped bar charts for model comparison
- Per-class metric breakdowns
- ROC curves (when probabilities available)

---

## 📁 Dataset Instructions

### Required Format
Your CSV must contain at minimum:
- **Text column**: Full article content
- **Label column**: Binary labels (e.g., "FAKE"/"REAL", "fake"/"real", 1/0)
- **Headline column** (optional): Article headline

### Recommended Public Datasets

1. **Fake and Real News Dataset (Kaggle)**
   - ~44,000 articles
   - Columns: title, text, subject, date, label
   - https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

2. **FakeNewsCorpus (GitHub)**
   - ~9 million articles with metadata
   - https://github.com/several27/FakeNewsCorpus

3. **LIAR Dataset**
   - ~12,000 political statements with fine-grained labels
   - https://www.cs.ucsb.edu/~william/data/liar_dataset.zip

4. **Fake News Detection Datasets (Kaggle)**
   - Multiple variants available
   - https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets

### Sample Dataset
A small labeled sample is included at `data/sample_news.csv` for testing the interface only. **Do not use for actual training** — it contains only 20 examples.

---

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/Fake-News-Detection-ML.git
cd Fake-News-Detection-ML

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (first run only)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### Requirements
```
streamlit>=1.28.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
nltk>=3.8.0
plotly>=5.15.0
joblib>=1.3.0
```

---

## 💻 Usage

### Run the Application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

### Workflow Walkthrough

1. **📊 Dataset Management**
   - Upload your CSV or load the sample dataset
   - Map text, label, and optional headline columns
   - Validate and clean the dataset

2. **⚙️ Preprocessing**
   - Configure NLP preprocessing options
   - Preview effect on sample text
   - Apply to full dataset

3. **🔧 Feature Extraction**
   - Set TF-IDF parameters (n-grams, max features, etc.)
   - Extract features with train/test split

4. **🤖 Model Training**
   - Select algorithms to train
   - Configure cross-validation folds
   - Train all models and run CV

5. **📈 Model Evaluation**
   - Evaluate on held-out test set
   - Compare metrics across models
   - View confusion matrices and reports

6. **🔮 News Prediction**
   - Select trained model
   - Enter headline and/or article text
   - Get prediction with confidence and explanation

7. **🔍 Explainability**
   - View global feature importance
   - See class-specific top features
   - Explain custom predictions

8. **📜 Prediction History**
   - Review past predictions
   - Export to CSV
   - View statistics

---

## 📂 Project Structure

```
Fake-News-Detection-ML/
│
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── .gitignore                  # Git ignore rules
│
├── modules/                    # Core ML modules
│   ├── __init__.py
│   ├── preprocessing.py        # NLP text preprocessing
│   ├── dataset_manager.py      # Data loading & validation
│   ├── feature_extraction.py   # TF-IDF vectorization
│   ├── model_training.py       # Model training & CV
│   ├── model_evaluation.py     # Metrics & visualization
│   ├── prediction.py           # Prediction & history
│   └── explainability.py       # Model interpretation
│
├── models/                     # Saved models (created at runtime)
│   ├── tfidf_vectorizer.joblib
│   ├── logistic_regression.joblib
│   ├── naive_bayes.joblib
│   ├── linear_svm.joblib
│   └── random_forest.joblib
│
├── data/                       # Data files
│   └── sample_news.csv         # Sample dataset for testing
│
├── assets/                     # Static assets (images, etc.)
│
└── screenshots/                # Application screenshots
```

---

## ⚠️ Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| **Pattern matching, not fact-checking** | Cannot verify truthfulness | Clear disclaimers, human-in-the-loop |
| **Training data bias** | Reflects biases in labeled data | Diverse datasets, bias audits |
| **Language dependency** | English-only (NLTK stopwords) | Extend to multilingual models |
| **Context ignorance** | No world knowledge or reasoning | Hybrid with knowledge graphs |
| **Adversarial vulnerability** | Can be fooled by crafted text | Adversarial training, ensemble |
| **Static model** | No online learning | Periodic retraining pipeline |
| **Class imbalance sensitivity** | Skewed metrics | Stratified CV, balanced metrics |

---

## 🔮 Future Improvements

### Short Term
- [ ] Add more algorithms (XGBoost, LightGBM, BERT fine-tuning)
- [ ] Implement hyperparameter tuning (Optuna/GridSearch)
- [ ] Add learning curves and validation curves
- [ ] Support for multi-class labels (satire, biased, etc.)
- [ ] Batch prediction from CSV upload

### Medium Term
- [ ] Transformer-based models (DistilBERT, RoBERTa)
- [ ] Active learning loop for human feedback
- [ ] Model cards and documentation
- [ ] API endpoint (FastAPI) for integration
- [ ] Docker containerization

### Long Term
- [ ] Real-time news feed monitoring
- [ ] Fact-checking API integration (ClaimReview, Google Fact Check)
- [ ] Multi-modal analysis (images, videos)
- [ ] Explainable AI with SHAP/LIME integration
- [ ] Federated learning for privacy-preserving training

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **NLTK** for NLP preprocessing utilities
- **Scikit-learn** for machine learning algorithms
- **Streamlit** for the interactive web framework
- **Plotly** for interactive visualizations
- **Joblib** for model persistence
- Dataset creators and contributors in the open-source community

---

## 📞 Contact

For questions, suggestions, or contributions, please open an issue on GitHub.

---

**Built for B.Tech AI & DS Portfolio** — Demonstrating end-to-end ML engineering skills from data preprocessing to production-ready deployment.