"""
Fake News Detection System - Main Streamlit Application
A complete ML pipeline for detecting fake news using NLP and machine learning.
"""

import warnings
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), "modules"))

from preprocessing import TextPreprocessor, preprocess_text
from dataset_manager import DatasetManager, load_sample_dataset
from feature_extraction import TFIDFExtractor, create_tfidf_features
from model_training import ModelTrainer, train_and_evaluate_models
from model_evaluation import ModelEvaluator, compute_metrics
from prediction import NewsPredictor, PredictionHistory
from explainability import ModelExplainer, create_explanation_summary, get_model_assumptions_disclaimer

warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# DESIGN TOKENS - Clean/Minimal Design System
# ============================================================
st.markdown("""
<style>
/* ===== DESIGN TOKENS ===== */
:root {
    /* Color Palette - Clean Blue Primary */
    --color-primary: #2563eb;
    --color-primary-hover: #1d4ed8;
    --color-primary-light: #dbeafe;
    --color-primary-dark: #1e40af;

    /* Neutral Scale */
    --color-neutral-50: #f8fafc;
    --color-neutral-100: #f1f5f9;
    --color-neutral-200: #e2e8f0;
    --color-neutral-300: #cbd5e1;
    --color-neutral-400: #94a3b8;
    --color-neutral-500: #64748b;
    --color-neutral-600: #475569;
    --color-neutral-700: #334155;
    --color-neutral-800: #1e293b;
    --color-neutral-900: #0f172a;
    --color-neutral-950: #020617;

    /* Semantic Colors */
    --color-success: #059669;
    --color-success-light: #d1fae5;
    --color-success-dark: #065f46;
    --color-warning: #d97706;
    --color-warning-light: #fef3c7;
    --color-warning-dark: #92400e;
    --color-danger: #dc2626;
    --color-danger-light: #fee2e2;
    --color-danger-dark: #991b1b;

    /* Surface & Background */
    --color-surface: #ffffff;
    --color-surface-hover: #f8fafc;
    --color-background: #f8fafc;
    --color-background-elevated: #ffffff;

    /* Text */
    --color-text-primary: #0f172a;
    --color-text-secondary: #475569;
    --color-text-tertiary: #94a3b8;
    --color-text-inverse: #ffffff;
    --color-text-link: #2563eb;

    /* Border */
    --color-border: #e2e8f0;
    --color-border-strong: #cbd5e1;

    /* Shadow */
    --shadow-xs: 0 1px 2px 0 rgb(0 0 0 / 0.05);
    --shadow-sm: 0 1px 3px 0 rgb(0 0 0 / 0.1), 0 1px 2px -1px rgb(0 0 0 / 0.1);
    --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
    --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
    --shadow-xl: 0 20px 25px -5px rgb(0 0 0 / 0.1), 0 8px 10px -6px rgb(0 0 0 / 0.1);

    /* Radius */
    --radius-sm: 6px;
    --radius-md: 8px;
    --radius-lg: 12px;
    --radius-xl: 16px;
    --radius-full: 9999px;

    /* Spacing (4px base unit) */
    --space-1: 4px;
    --space-2: 8px;
    --space-3: 12px;
    --space-4: 16px;
    --space-5: 20px;
    --space-6: 24px;
    --space-8: 32px;
    --space-10: 40px;
    --space-12: 48px;
    --space-16: 64px;

    /* Typography */
    --font-sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --font-mono: "JetBrains Mono", "Fira Code", "SF Mono", monospace;
    --text-xs: 0.75rem;
    --text-sm: 0.875rem;
    --text-base: 1rem;
    --text-lg: 1.125rem;
    --text-xl: 1.25rem;
    --text-2xl: 1.5rem;
    --text-3xl: 1.875rem;
    --text-4xl: 2.25rem;
    --font-normal: 400;
    --font-medium: 500;
    --font-semibold: 600;
    --font-bold: 700;
    --leading-tight: 1.25;
    --leading-normal: 1.5;
    --leading-relaxed: 1.625;

    /* Transitions */
    --transition-fast: 150ms ease;
    --transition-normal: 200ms ease;
    --transition-slow: 300ms ease;

    /* Z-index */
    --z-dropdown: 100;
    --z-sticky: 200;
    --z-fixed: 300;
    --z-modal-backdrop: 400;
    --z-modal: 500;
    --z-popover: 600;
    --z-tooltip: 700;
}

/* Dark Mode */
@media (prefers-color-scheme: dark) {
    :root {
        --color-primary: #3b82f6;
        --color-primary-hover: #60a5fa;
        --color-primary-light: #1e3a5f;
        --color-primary-dark: #1d4ed8;

        --color-neutral-50: #020617;
        --color-neutral-100: #0f172a;
        --color-neutral-200: #1e293b;
        --color-neutral-300: #334155;
        --color-neutral-400: #475569;
        --color-neutral-500: #64748b;
        --color-neutral-600: #94a3b8;
        --color-neutral-700: #cbd5e1;
        --color-neutral-800: #e2e8f0;
        --color-neutral-900: #f1f5f9;
        --color-neutral-950: #f8fafc;

        --color-success: #10b981;
        --color-success-light: #064e3b;
        --color-success-dark: #34d399;
        --color-warning: #f59e0b;
        --color-warning-light: #78350f;
        --color-warning-dark: #fbbf24;
        --color-danger: #ef4444;
        --color-danger-light: #7f1d1d;
        --color-danger-dark: #f87171;

        --color-surface: #1e293b;
        --color-surface-hover: #334155;
        --color-background: #0f172a;
        --color-background-elevated: #1e293b;

        --color-text-primary: #f8fafc;
        --color-text-secondary: #cbd5e1;
        --color-text-tertiary: #64748b;
        --color-text-inverse: #0f172a;
        --color-text-link: #60a5fa;

        --color-border: #334155;
        --color-border-strong: #475569;

        --shadow-xs: 0 1px 2px 0 rgb(0 0 0 / 0.3);
        --shadow-sm: 0 1px 3px 0 rgb(0 0 0 / 0.4), 0 1px 2px -1px rgb(0 0 0 / 0.4);
        --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.4), 0 2px 4px -2px rgb(0 0 0 / 0.4);
        --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.4), 0 4px 6px -4px rgb(0 0 0 / 0.4);
        --shadow-xl: 0 20px 25px -5px rgb(0 0 0 / 0.4), 0 8px 10px -6px rgb(0 0 0 / 0.4);
    }
}

/* Force light mode by default, allow toggle */
[data-theme="dark"] {
    --color-primary: #3b82f6;
    --color-primary-hover: #60a5fa;
    --color-primary-light: #1e3a5f;
    --color-primary-dark: #1d4ed8;
    --color-neutral-50: #020617;
    --color-neutral-100: #0f172a;
    --color-neutral-200: #1e293b;
    --color-neutral-300: #334155;
    --color-neutral-400: #475569;
    --color-neutral-500: #64748b;
    --color-neutral-600: #94a3b8;
    --color-neutral-700: #cbd5e1;
    --color-neutral-800: #e2e8f0;
    --color-neutral-900: #f1f5f9;
    --color-neutral-950: #f8fafc;
    --color-success: #10b981;
    --color-success-light: #064e3b;
    --color-success-dark: #34d399;
    --color-warning: #f59e0b;
    --color-warning-light: #78350f;
    --color-warning-dark: #fbbf24;
    --color-danger: #ef4444;
    --color-danger-light: #7f1d1d;
    --color-danger-dark: #f87171;
    --color-surface: #1e293b;
    --color-surface-hover: #334155;
    --color-background: #0f172a;
    --color-background-elevated: #1e293b;
    --color-text-primary: #f8fafc;
    --color-text-secondary: #cbd5e1;
    --color-text-tertiary: #64748b;
    --color-text-inverse: #0f172a;
    --color-text-link: #60a5fa;
    --color-border: #334155;
    --color-border-strong: #475569;
}

/* ===== RESET & BASE ===== */
* {
    box-sizing: border-box;
}

html, body, [data-testid="stAppViewContainer"] {
    font-family: var(--font-sans) !important;
    background-color: var(--color-background) !important;
    color: var(--color-text-primary) !important;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

.main .block-container {
    padding-top: var(--space-6) !important;
    padding-bottom: var(--space-10) !important;
    max-width: 1200px !important;
}

/* ===== TYPOGRAPHY ===== */
h1, h2, h3, h4, h5, h6 {
    font-family: var(--font-sans) !important;
    font-weight: var(--font-semibold) !important;
    line-height: var(--leading-tight) !important;
    color: var(--color-text-primary) !important;
    margin: 0 0 var(--space-4) !important;
}

h1 { font-size: var(--text-3xl) !important; }
h2 { font-size: var(--text-2xl) !important; }
h3 { font-size: var(--text-xl) !important; }
h4 { font-size: var(--text-lg) !important; }

p {
    font-size: var(--text-base) !important;
    line-height: var(--leading-normal) !important;
    color: var(--color-text-secondary) !important;
    margin: 0 0 var(--space-4) !important;
}

a {
    color: var(--color-text-link) !important;
    text-decoration: none !important;
    transition: color var(--transition-fast) !important;
}
a:hover { color: var(--color-primary-hover) !important; }

code, pre {
    font-family: var(--font-mono) !important;
    font-size: var(--text-sm) !important;
}

/* ===== COMPONENTS ===== */

/* Card */
.card {
    background: var(--color-surface);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-lg);
    padding: var(--space-6);
    box-shadow: var(--shadow-sm);
    transition: box-shadow var(--transition-normal), transform var(--transition-normal);
}
.card:hover {
    box-shadow: var(--shadow-md);
}
.card-elevated {
    box-shadow: var(--shadow-lg);
}

/* Metric Card */
.metric-card {
    background: var(--color-surface);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-lg);
    padding: var(--space-6);
    box-shadow: var(--shadow-sm);
    transition: box-shadow var(--transition-normal), transform var(--transition-normal);
}
.metric-card:hover {
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
}
.metric-value {
    font-size: var(--text-3xl);
    font-weight: var(--font-bold);
    color: var(--color-primary);
    line-height: var(--leading-tight);
    font-variant-numeric: tabular-nums;
}
.metric-label {
    font-size: var(--text-xs);
    font-weight: var(--font-medium);
    color: var(--color-text-tertiary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: var(--space-2);
}
.metric-delta {
    font-size: var(--text-sm);
    font-weight: var(--font-medium);
    margin-top: var(--space-2);
}
.metric-delta.positive { color: var(--color-success); }
.metric-delta.negative { color: var(--color-danger); }

/* Button */
.btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: var(--space-2);
    padding: var(--space-3) var(--space-5);
    font-size: var(--text-sm);
    font-weight: var(--font-medium);
    line-height: var(--leading-normal);
    border-radius: var(--radius-md);
    border: 1px solid transparent;
    cursor: pointer;
    transition: all var(--transition-fast);
    text-decoration: none;
    white-space: nowrap;
}
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-primary {
    background: var(--color-primary);
    color: var(--color-text-inverse);
    border-color: var(--color-primary);
}
.btn-primary:hover:not(:disabled) {
    background: var(--color-primary-hover);
    border-color: var(--color-primary-hover);
}
.btn-secondary {
    background: var(--color-surface);
    color: var(--color-text-primary);
    border-color: var(--color-border);
}
.btn-secondary:hover:not(:disabled) {
    background: var(--color-surface-hover);
    border-color: var(--color-border-strong);
}
.btn-ghost {
    background: transparent;
    color: var(--color-text-secondary);
    border-color: transparent;
}
.btn-ghost:hover:not(:disabled) {
    background: var(--color-neutral-100);
    color: var(--color-text-primary);
}
.btn-danger {
    background: var(--color-danger);
    color: var(--color-text-inverse);
    border-color: var(--color-danger);
}
.btn-danger:hover:not(:disabled) {
    background: var(--color-danger-dark);
    border-color: var(--color-danger-dark);
}
.btn-sm { padding: var(--space-2) var(--space-3); font-size: var(--text-xs); }
.btn-lg { padding: var(--space-4) var(--space-6); font-size: var(--text-base); }
.btn-full { width: 100%; }

/* Alert */
.alert {
    padding: var(--space-4) var(--space-5);
    border-radius: var(--radius-md);
    border-left: 4px solid;
    margin: var(--space-4) 0;
    font-size: var(--text-sm);
    line-height: var(--leading-normal);
}
.alert-info {
    background: var(--color-primary-light);
    border-color: var(--color-primary);
    color: var(--color-primary-dark);
}
.alert-success {
    background: var(--color-success-light);
    border-color: var(--color-success);
    color: var(--color-success-dark);
}
.alert-warning {
    background: var(--color-warning-light);
    border-color: var(--color-warning);
    color: var(--color-warning-dark);
}
.alert-danger {
    background: var(--color-danger-light);
    border-color: var(--color-danger);
    color: var(--color-danger-dark);
}

/* Badge */
.badge {
    display: inline-flex;
    align-items: center;
    padding: var(--space-1) var(--space-3);
    font-size: var(--text-xs);
    font-weight: var(--font-medium);
    border-radius: var(--radius-full);
    white-space: nowrap;
}
.badge-primary { background: var(--color-primary-light); color: var(--color-primary-dark); }
.badge-success { background: var(--color-success-light); color: var(--color-success-dark); }
.badge-warning { background: var(--color-warning-light); color: var(--color-warning-dark); }
.badge-danger { background: var(--color-danger-light); color: var(--color-danger-dark); }
.badge-neutral { background: var(--color-neutral-100); color: var(--color-text-secondary); }

/* Section Header */
.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: var(--space-6);
    padding-bottom: var(--space-3);
    border-bottom: 1px solid var(--color-border);
}
.section-header h2 { margin: 0; }
.section-header .section-actions { display: flex; gap: var(--space-2); }

/* Divider */
.divider {
    height: 1px;
    background: var(--color-border);
    margin: var(--space-6) 0;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: var(--space-2) !important;
    background: transparent !important;
    padding: 0 !important;
    border-bottom: 1px solid var(--color-border) !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-radius: var(--radius-md) var(--radius-md) 0 0 !important;
    padding: var(--space-3) var(--space-5) !important;
    font-size: var(--text-sm) !important;
    font-weight: var(--font-medium) !important;
    color: var(--color-text-tertiary) !important;
    transition: all var(--transition-fast) !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--color-text-primary) !important;
    background: var(--color-neutral-100) !important;
}
.stTabs [aria-selected="true"] {
    color: var(--color-primary) !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"]::after {
    content: "";
    position: absolute;
    bottom: -1px;
    left: 0;
    right: 0;
    height: 2px;
    background: var(--color-primary);
    border-radius: 2px 2px 0 0;
}

/* DataFrame */
.stDataFrame {
    border: 1px solid var(--color-border) !important;
    border-radius: var(--radius-lg) !important;
    overflow: hidden !important;
}
.stDataFrame [data-testid="stDataFrameResizable"] {
    background: var(--color-surface) !important;
}

/* Progress */
.stProgress > div > div > div {
    background: var(--color-primary) !important;
    border-radius: var(--radius-full) !important;
}
.stProgress > div > div {
    background: var(--color-neutral-200) !important;
    border-radius: var(--radius-full) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--color-neutral-50) !important;
    border-right: 1px solid var(--color-border) !important;
}
[data-testid="stSidebar"] .stMarkdown {
    color: var(--color-text-primary) !important;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    justify-content: flex-start;
}

/* Input */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div > div {
    background: var(--color-surface) !important;
    border: 1px solid var(--color-border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--color-text-primary) !important;
    transition: all var(--transition-fast) !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus,
.stSelectbox > div > div > div:focus-within {
    border-color: var(--color-primary) !important;
    box-shadow: 0 0 0 3px var(--color-primary-light) !important;
}

/* Checkbox/Radio */
.stCheckbox > label, .stRadio > label {
    color: var(--color-text-primary) !important;
}

/* Expander */
.stExpander {
    border: 1px solid var(--color-border) !important;
    border-radius: var(--radius-lg) !important;
    background: var(--color-surface) !important;
}
.stExpander > summary {
    font-weight: var(--font-medium) !important;
    color: var(--color-text-primary) !important;
}

/* File Uploader */
.stFileUploader > div {
    border: 2px dashed var(--color-border) !important;
    border-radius: var(--radius-lg) !important;
    background: var(--color-surface) !important;
    transition: all var(--transition-fast) !important;
}
.stFileUploader > div:hover {
    border-color: var(--color-primary) !important;
    background: var(--color-primary-light) !important;
}

/* Metric */
[data-testid="stMetric"] {
    background: var(--color-surface) !important;
    border: 1px solid var(--color-border) !important;
    border-radius: var(--radius-lg) !important;
    padding: var(--space-5) !important;
    box-shadow: var(--shadow-sm) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--color-text-tertiary) !important;
    font-size: var(--text-xs) !important;
    font-weight: var(--font-medium) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}
[data-testid="stMetricValue"] {
    color: var(--color-primary) !important;
    font-size: var(--text-3xl) !important;
    font-weight: var(--font-bold) !important;
}
[data-testid="stMetricDelta"] {
    font-size: var(--text-sm) !important;
    font-weight: var(--font-medium) !important;
}

/* Selectbox options */
[data-baseweb="select"] > div {
    background: var(--color-surface) !important;
    border-color: var(--color-border) !important;
}
[data-baseweb="popover"] [data-baseweb="menu"] {
    background: var(--color-surface) !important;
    border: 1px solid var(--color-border) !important;
    box-shadow: var(--shadow-lg) !important;
}
[data-baseweb="menu"] li {
    color: var(--color-text-primary) !important;
}
[data-baseweb="menu"] li[aria-selected="true"] {
    background: var(--color-primary-light) !important;
    color: var(--color-primary-dark) !important;
}

/* Slider */
.stSlider [data-baseweb="slider"] {
    color: var(--color-primary) !important;
}
.stSlider [role="slider"] {
    background: var(--color-primary) !important;
}
.stSlider [data-baseweb="slider"] > div:first-child {
    background: var(--color-neutral-300) !important;
}

/* Hide Streamlit branding */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* ===== CUSTOM PREDICTION CARDS ===== */
.prediction-card {
    border-radius: var(--radius-lg);
    padding: var(--space-6);
    border: 2px solid;
    transition: all var(--transition-normal);
}
.prediction-real {
    background: linear-gradient(135deg, var(--color-success-light) 0%, #ecfdf5 100%);
    border-color: var(--color-success);
}
.prediction-fake {
    background: linear-gradient(135deg, var(--color-danger-light) 0%, #fef2f2 100%);
    border-color: var(--color-danger);
}
@media (prefers-color-scheme: dark) {
    .prediction-real { background: linear-gradient(135deg, var(--color-success-light) 0%, #064e3b 100%); }
    .prediction-fake { background: linear-gradient(135deg, var(--color-danger-light) 0%, #7f1d1d 100%); }
}

/* Feature importance bar */
.feature-bar {
    height: 8px;
    border-radius: var(--radius-full);
    background: var(--color-neutral-200);
    overflow: hidden;
}
.feature-bar-fill {
    height: 100%;
    border-radius: var(--radius-full);
    transition: width var(--transition-normal);
}
.feature-bar-positive { background: var(--color-success); }
.feature-bar-negative { background: var(--color-danger); }

/* Step indicator */
.step-indicator {
    display: flex;
    align-items: center;
    gap: var(--space-4);
    margin: var(--space-6) 0;
}
.step {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: var(--space-2);
    flex: 1;
    position: relative;
}
.step:not(:last-child)::after {
    content: "";
    position: absolute;
    top: 12px;
    left: 50%;
    right: -50%;
    height: 2px;
    background: var(--color-border);
    z-index: 0;
}
.step.completed:not(:last-child)::after { background: var(--color-success); }
.step.active:not(:last-child)::after { background: var(--color-primary); }
.step-circle {
    width: 24px;
    height: 24px;
    border-radius: var(--radius-full);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: var(--text-xs);
    font-weight: var(--font-bold);
    color: var(--color-text-inverse);
    background: var(--color-neutral-300);
    border: 2px solid var(--color-border);
    z-index: 1;
    transition: all var(--transition-normal);
}
.step.completed .step-circle { background: var(--color-success); border-color: var(--color-success); }
.step.active .step-circle { background: var(--color-primary); border-color: var(--color-primary); }
.step-label {
    font-size: var(--text-xs);
    font-weight: var(--font-medium);
    color: var(--color-text-tertiary);
    text-align: center;
    white-space: nowrap;
}
.step.active .step-label { color: var(--color-primary); }
.step.completed .step-label { color: var(--color-success); }

/* Empty state */
.empty-state {
    text-align: center;
    padding: var(--space-12) var(--space-6);
    color: var(--color-text-tertiary);
}
.empty-state-icon {
    font-size: var(--text-4xl);
    margin-bottom: var(--space-4);
    opacity: 0.5;
}

/* Loading skeleton */
.skeleton {
    background: linear-gradient(90deg, var(--color-neutral-200) 25%, var(--color-neutral-100) 50%, var(--color-neutral-200) 75%);
    background-size: 200% 100%;
    animation: shimmer 1.5s infinite;
    border-radius: var(--radius-md);
}
@keyframes shimmer {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

/* Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--color-neutral-300); border-radius: var(--radius-full); }
::-webkit-scrollbar-thumb:hover { background: var(--color-neutral-400); }

/* Focus visible */
:focus-visible {
    outline: 2px solid var(--color-primary) !important;
    outline-offset: 2px !important;
}

/* Reduced motion */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "dataset": None,
        "dataset_validated": False,
        "validation_results": {},
        "preprocessor": None,
        "vectorizer": None,
        "trainer": None,
        "evaluator": None,
        "trained_models": {},
        "evaluation_results": {},
        "best_model_name": None,
        "best_model": None,
        "predictor": None,
        "explainer": None,
        "prediction_history": PredictionHistory(),
        "current_page": "🏠 Dashboard",
        "theme": "light",
        "preprocessing_options": {
            "lowercase": True,
            "remove_html": True,
            "remove_punctuation": True,
            "remove_extra_whitespace": True,
            "remove_stopwords": True,
            "stemming": False,
            "lemmatization": True,
        },
        "tfidf_options": {
            "ngram_range": (1, 2),
            "max_features": 10000,
            "min_df": 2,
            "max_df": 0.95,
        },
        "training_options": {
            "test_size": 0.2,
            "cv_folds": 5,
            "models_to_train": ["logistic_regression", "naive_bayes", "linear_svm", "random_forest"],
        },
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def render_metric_card(label: str, value: str, delta: Optional[str] = None, delta_type: str = "neutral"):
    """Render a metric card with clean styling."""
    delta_html = ""
    if delta:
        delta_class = "positive" if delta_type == "positive" else "negative" if delta_type == "negative" else ""
        delta_html = f'<div class="metric-delta {delta_class}">{delta}</div>'
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)

def render_alert(message: str, alert_type: str = "info"):
    """Render an alert box."""
    st.markdown(f'<div class="alert alert-{alert_type}">{message}</div>', unsafe_allow_html=True)

def render_badge(text: str, variant: str = "neutral"):
    """Render a badge."""
    st.markdown(f'<span class="badge badge-{variant}">{text}</span>', unsafe_allow_html=True)

def render_section_header(title: str, action: Optional[str] = None):
    """Render a section header with optional action."""
    action_html = f'<div class="section-actions">{action}</div>' if action else ""
    st.markdown(f"""
    <div class="section-header">
        <h2>{title}</h2>
        {action_html}
    </div>
    """, unsafe_allow_html=True)

def render_divider():
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

def format_number(num: float) -> str:
    """Format number for display."""
    if num >= 1000000:
        return f"{num/1000000:.1f}M"
    elif num >= 1000:
        return f"{num/1000:.1f}K"
    return str(num)

def render_step_indicator(steps: List[Dict], current_step: int):
    """Render a step progress indicator."""
    html = '<div class="step-indicator">'
    for i, step in enumerate(steps):
        status = ""
        if i < current_step:
            status = "completed"
        elif i == current_step:
            status = "active"
        html += f"""
        <div class="step {status}">
            <div class="step-circle">{i+1}</div>
            <div class="step-label">{step['label']}</div>
        </div>
        """
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

def render_empty_state(icon: str, title: str, description: str, action_label: str = None, action_key: str = None):
    """Render an empty state with optional action."""
    action_html = ""
    if action_label and action_key:
        if st.button(action_label, key=action_key, use_container_width=True, type="primary"):
            return True
    st.markdown(f"""
    <div class="empty-state">
        <div class="empty-state-icon">{icon}</div>
        <h3 style="color: var(--color-text-secondary); margin-bottom: var(--space-2);">{title}</h3>
        <p style="color: var(--color-text-tertiary);">{description}</p>
    </div>
    """, unsafe_allow_html=True)
    return False

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    # Logo & Title
    st.markdown("""
    <div style="text-align: center; padding: var(--space-6) 0 var(--space-4); border-bottom: 1px solid var(--color-border);">
        <div style="font-size: 2.5rem; margin-bottom: var(--space-2);">📰</div>
        <h1 style="margin: 0; font-size: var(--text-xl); font-weight: var(--font-bold);">Fake News Detector</h1>
        <p style="margin: var(--space-2) 0 0; color: var(--color-text-tertiary); font-size: var(--text-sm);">ML-Powered Classification</p>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    pages = [
        ("🏠", "Dashboard", "🏠 Dashboard"),
        ("📊", "Dataset", "📊 Dataset Management"),
        ("⚙️", "Preprocessing", "⚙️ Preprocessing"),
        ("🔧", "Features", "🔧 Feature Extraction"),
        ("🤖", "Training", "🤖 Model Training"),
        ("📈", "Evaluation", "📈 Model Evaluation"),
        ("🔮", "Prediction", "🔮 News Prediction"),
        ("🔍", "Explainability", "🔍 Explainability"),
        ("📜", "History", "📜 Prediction History"),
    ]

    current_page_key = st.session_state.current_page
    current_idx = next((i for i, (_, _, key) in enumerate(pages) if key == current_page_key), 0)

    for icon, label, key in pages:
        is_active = (key == current_page_key)
        btn_style = """
            display: flex;
            align-items: center;
            gap: var(--space-3);
            width: 100%;
            padding: var(--space-3) var(--space-4);
            margin: var(--space-1) 0;
            border-radius: var(--radius-md);
            border: none;
            background: {bg};
            color: {color};
            font-size: var(--text-sm);
            font-weight: var(--font-medium);
            cursor: pointer;
            transition: all var(--transition-fast);
            text-align: left;
        """.format(
            bg="var(--color-primary-light)" if is_active else "transparent",
            color="var(--color-primary-dark)" if is_active else "var(--color-text-secondary)"
        )
        if st.button(f"{icon}  {label}", key=f"nav_{key}", use_container_width=True):
            st.session_state.current_page = key
            st.rerun()

    render_divider()

    # Quick Stats
    if st.session_state.dataset is not None:
        df = st.session_state.dataset
        st.markdown("### 📊 Dataset")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Records", format_number(len(df)))
        with col2:
            if "label" in df.columns:
                fake_count = int((df["label"] == "FAKE").sum())
                st.metric("Fake", format_number(fake_count))

    render_divider()

    # Theme Toggle
    with st.expander("⚙️ Settings", expanded=False):
        dark_mode = st.toggle("Dark Mode", value=False, key="dark_mode_toggle")
        if dark_mode:
            st.markdown('<script>document.documentElement.setAttribute("data-theme", "dark");</script>', unsafe_allow_html=True)
        else:
            st.markdown('<script>document.documentElement.removeAttribute("data-theme");</script>', unsafe_allow_html=True)

        st.selectbox(
            "Default Model",
            ["Logistic Regression", "Naive Bayes", "Linear SVM", "Random Forest"],
            key="default_model_select",
        )

    # Footer
    st.markdown("""
    <div style="text-align: center; padding: var(--space-6) 0; color: var(--color-text-tertiary); font-size: var(--text-xs); border-top: 1px solid var(--color-border);">
        Built with Streamlit & Scikit-learn<br>
        For educational purposes only
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# MAIN CONTENT AREA
# ============================================================

# ---- DASHBOARD PAGE ----
if st.session_state.current_page == "🏠 Dashboard":
    render_section_header("Dashboard")

    # Welcome
    render_alert("""
    <strong>Welcome to the Fake News Detection System!</strong><br>
    This application demonstrates a complete machine learning pipeline for classifying news articles
    as potentially fake or reliable based on patterns learned from labeled training data.
    """, "info")

    # Disclaimer
    render_alert(get_model_assumptions_disclaimer(), "warning")

    # Metric Cards
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        total_records = len(st.session_state.dataset) if st.session_state.dataset is not None else 0
        render_metric_card("Total Records", format_number(total_records))

    with col2:
        fake_count = 0
        if st.session_state.dataset is not None and "label" in st.session_state.dataset.columns:
            fake_count = int((st.session_state.dataset["label"] == "FAKE").sum())
        render_metric_card("Fake Labelled", format_number(fake_count))

    with col3:
        real_count = 0
        if st.session_state.dataset is not None and "label" in st.session_state.dataset.columns:
            real_count = int((st.session_state.dataset["label"] == "REAL").sum())
        render_metric_card("Reliable Labelled", format_number(real_count))

    with col4:
        best_model = st.session_state.best_model_name or "Not trained"
        render_metric_card("Best Model", best_model.replace("_", " ").title())

    with col5:
        history = st.session_state.prediction_history
        total_preds = len(history.history)
        render_metric_card("Predictions Made", format_number(total_preds))

    render_divider()

    # Charts Row
    col_left, col_right = st.columns([2, 1])

    with col_left:
        if st.session_state.evaluation_results:
            st.markdown("### 📊 Model Performance Comparison")
            evaluator = ModelEvaluator()
            evaluator.results = st.session_state.evaluation_results
            fig = evaluator.plot_model_comparison()
            # Style the plotly chart
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Sans", color="#0f172a"),
                margin=dict(l=40, r=40, t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state("📊", "No Model Data", "Train models to see performance comparison")

    with col_right:
        if st.session_state.dataset is not None and "label" in st.session_state.dataset.columns:
            st.markdown("### 🎯 Class Distribution")
            label_counts = st.session_state.dataset["label"].value_counts()
            fig = px.pie(
                values=label_counts.values,
                names=label_counts.index,
                color_discrete_sequence=["#ef4444", "#10b981"],
                hole=0.5,
            )
            fig.update_layout(
                height=280,
                showlegend=True,
                margin=dict(l=20, r=20, t=20, b=20),
                font=dict(family="IBM Plex Sans", color="#0f172a"),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            fig.update_traces(textposition='inside', textinfo='percent+label', textfont_size=12)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state("🎯", "No Dataset", "Load dataset to see class distribution")

    # Recent Predictions
    st.markdown("### 🕐 Recent Predictions")
    history = st.session_state.prediction_history
    recent = history.get_history(limit=5)

    if len(recent) > 0:
        display_df = recent[["timestamp", "headline", "prediction", "confidence", "model_name"]].copy()
        display_df["timestamp"] = pd.to_datetime(display_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
        display_df["confidence"] = display_df["confidence"].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A")
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        render_empty_state("🔮", "No Predictions Yet", "Go to the News Prediction page to start classifying articles!")

    # Quick Actions
    render_divider()
    st.markdown("### ⚡ Quick Actions")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📥 Load Sample Dataset", use_container_width=True, type="secondary"):
            df = load_sample_dataset()
            st.session_state.dataset = df
            st.session_state.dataset_validated = False
            st.success("Sample dataset loaded!")
            st.rerun()

    with col2:
        disabled = st.session_state.dataset is None
        if st.button("🤖 Train All Models", use_container_width=True, type="primary", disabled=disabled):
            st.session_state.current_page = "🤖 Model Training"
            st.rerun()

    with col3:
        disabled = st.session_state.best_model is None
        if st.button("🔮 Make Prediction", use_container_width=True, type="secondary", disabled=disabled):
            st.session_state.current_page = "🔮 News Prediction"
            st.rerun()

# ---- DATASET MANAGEMENT PAGE ----
elif st.session_state.current_page == "📊 Dataset Management":
    render_section_header("Dataset Management")

    render_alert("""
    <strong>Dataset Requirements:</strong> Your CSV must contain at minimum a <strong>text column</strong> (article content)
    and a <strong>label column</strong> (FAKE/REAL or 0/1). An optional <strong>headline column</strong> can be included
    for combined text analysis.
    """, "info")

    # File Upload
    st.markdown("### 📤 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload a labeled news dataset (CSV format)",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("📥 Load Sample Dataset", use_container_width=True):
            df = load_sample_dataset()
            st.session_state.dataset = df
            st.session_state.dataset_validated = False
            st.success("Sample dataset loaded!")
            st.rerun()

    with col2:
        st.markdown("""
        **Recommended Public Datasets:**
        - <a href="https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset" target="_blank">Fake and Real News Dataset (Kaggle)</a>
        - <a href="https://github.com/several27/FakeNewsCorpus" target="_blank">FakeNewsCorpus (GitHub)</a>
        - <a href="https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets" target="_blank">Fake News Detection Datasets (Kaggle)</a>
        """, unsafe_allow_html=True)

    if uploaded_file is not None:
        try:
            dm = DatasetManager()
            df = dm.load_uploaded_file(uploaded_file)
            st.session_state.dataset = df
            st.session_state.dataset_validated = False
            st.success(f"Dataset uploaded: {len(df)} records, {len(df.columns)} columns")
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")

    # Dataset Preview & Validation
    if st.session_state.dataset is not None:
        df = st.session_state.dataset

        render_divider()
        st.markdown("### 📋 Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)

        # Column Configuration
        st.markdown("### 🔧 Column Configuration")
        cols = st.columns(3)
        with cols[0]:
            text_col = st.selectbox(
                "Text/Content Column *",
                df.columns.tolist(),
                index=df.columns.tolist().index("text") if "text" in df.columns else 0,
            )
        with cols[1]:
            label_col = st.selectbox(
                "Label Column *",
                df.columns.tolist(),
                index=df.columns.tolist().index("label") if "label" in df.columns else 0,
            )
        with cols[2]:
            headline_col = st.selectbox(
                "Headline Column (Optional)",
                ["None"] + df.columns.tolist(),
                index=(["None"] + df.columns.tolist()).index("headline") if "headline" in df.columns else 0,
            )
            headline_col = None if headline_col == "None" else headline_col

        # Validate
        if st.button("✅ Validate Dataset", use_container_width=True, type="primary"):
            dm = DatasetManager()
            results = dm.validate_dataset(df, text_col, label_col, headline_col)
            st.session_state.validation_results = results
            st.session_state.dataset_validated = results["is_valid"]

            if results["is_valid"]:
                st.success("Dataset validation passed!")
            else:
                st.error("Dataset validation failed!")

        # Validation Results
        if st.session_state.validation_results:
            results = st.session_state.validation_results

            st.markdown("### 📋 Validation Results")

            # Stats
            stats_cols = st.columns(4)
            with stats_cols[0]:
                render_metric_card("Total Rows", format_number(results.get("total_rows", 0)))
            with stats_cols[1]:
                render_metric_card("Valid Rows", format_number(results.get("valid_rows", 0)))
            with stats_cols[2]:
                render_metric_card("Missing Text", format_number(results.get("missing_text", 0)))
            with stats_cols[3]:
                render_metric_card("Missing Labels", format_number(results.get("missing_labels", 0)))

            # Label Distribution
            if "label_distribution" in results:
                st.markdown("#### Label Distribution")
                dist_df = pd.DataFrame(list(results["label_distribution"].items()), columns=["Label", "Count"])
                fig = px.bar(dist_df, x="Label", y="Count", color="Label",
                            color_discrete_map={"FAKE": "#ef4444", "REAL": "#10b981", "0": "#ef4444", "1": "#10b981"})
                fig.update_layout(
                    showlegend=False,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="IBM Plex Sans", color="#0f172a"),
                    margin=dict(l=40, r=20, t=20, b=40),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            # Errors/Warnings
            if results.get("errors"):
                st.markdown("#### ❌ Errors")
                for error in results["errors"]:
                    st.markdown(f'<div class="alert alert-danger">{error}</div>', unsafe_allow_html=True)

            if results.get("warnings"):
                st.markdown("#### ⚠️ Warnings")
                for warning in results["warnings"]:
                    st.markdown(f'<div class="alert alert-warning">{warning}</div>', unsafe_allow_html=True)

# ---- PREPROCESSING PAGE ----
elif st.session_state.current_page == "⚙️ Preprocessing":
    render_section_header("Text Preprocessing")

    if st.session_state.dataset is None:
        render_empty_state("📊", "No Dataset Loaded", "Please load a dataset first from the Dataset Management page.",
                          "📥 Load Sample Dataset", "preprocess_load_sample")
        if st.session_state.get("preprocess_load_sample"):
            df = load_sample_dataset()
            st.session_state.dataset = df
            st.session_state.dataset_validated = False
            st.rerun()
    else:
        # Preprocessing Options
        st.markdown("### ⚙️ Preprocessing Options")

        opts = st.session_state.preprocessing_options
        cols = st.columns(2)

        with cols[0]:
            opts["lowercase"] = st.checkbox("Lowercase", value=opts["lowercase"], help="Convert all text to lowercase")
            opts["remove_html"] = st.checkbox("Remove HTML", value=opts["remove_html"], help="Strip HTML tags and entities")
            opts["remove_punctuation"] = st.checkbox("Remove Punctuation", value=opts["remove_punctuation"], help="Remove punctuation marks")
            opts["remove_extra_whitespace"] = st.checkbox("Remove Extra Whitespace", value=opts["remove_extra_whitespace"], help="Normalize whitespace")

        with cols[1]:
            opts["remove_stopwords"] = st.checkbox("Remove Stopwords", value=opts["remove_stopwords"], help="Remove common English stopwords")
            opts["stemming"] = st.checkbox("Stemming (Porter)", value=opts["stemming"], help="Apply Porter stemming algorithm")
            opts["lemmatization"] = st.checkbox("Lemmatization (WordNet)", value=opts["lemmatization"], help="Apply WordNet lemmatization")

            if opts["stemming"] and opts["lemmatization"]:
                st.warning("Both stemming and lemmatization selected. Lemmatization will be applied after stemming.")

        # Preview
        render_divider()
        st.markdown("### 🔍 Preview Preprocessing")

        sample_idx = st.number_input("Sample Index", min_value=0, max_value=len(st.session_state.dataset)-1, value=0)
        sample_text = st.session_state.dataset.iloc[sample_idx]["text"]

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original Text**")
            st.text_area("", value=sample_text[:500] + ("..." if len(sample_text) > 500 else ""), height=200, disabled=True, label_visibility="collapsed")

        with col2:
            st.markdown("**Preprocessed Text**")
            preprocessor = TextPreprocessor(**opts)
            cleaned = preprocessor.preprocess(sample_text)
            st.text_area("", value=cleaned[:500] + ("..." if len(cleaned) > 500 else ""), height=200, disabled=True, label_visibility="collapsed")

        # Apply to full dataset
        render_divider()
        if st.button("✅ Apply Preprocessing to Dataset", use_container_width=True, type="primary"):
            with st.spinner("Preprocessing dataset..."):
                preprocessor = TextPreprocessor(**opts)
                df = st.session_state.dataset.copy()
                text_col = "text" if "text" in df.columns else df.columns[0]
                df["cleaned_text"] = df[text_col].apply(preprocessor.preprocess)
                st.session_state.dataset = df
                st.session_state.preprocessor = preprocessor
                st.success(f"Preprocessing applied to {len(df)} records!")
                st.rerun()

# ---- FEATURE EXTRACTION PAGE ----
elif st.session_state.current_page == "🔧 Feature Extraction":
    render_section_header("TF-IDF Feature Extraction")

    if st.session_state.dataset is None or "cleaned_text" not in st.session_state.dataset.columns:
        render_empty_state("📊", "Preprocessing Required", "Please preprocess your dataset first on the Preprocessing page.")
    else:
        # TF-IDF Options
        st.markdown("### ⚙️ TF-IDF Configuration")

        opts = st.session_state.tfidf_options
        cols = st.columns(3)

        with cols[0]:
            ngram_min = st.number_input("Min N-gram", min_value=1, max_value=3, value=opts["ngram_range"][0])
            ngram_max = st.number_input("Max N-gram", min_value=1, max_value=3, value=opts["ngram_range"][1])
            opts["ngram_range"] = (ngram_min, ngram_max)

        with cols[1]:
            opts["max_features"] = st.number_input("Max Features", min_value=100, max_value=50000, value=opts["max_features"], step=500)
            opts["min_df"] = st.number_input("Min Document Frequency", min_value=1, max_value=100, value=opts["min_df"])

        with cols[2]:
            opts["max_df"] = st.slider("Max Document Frequency", min_value=0.1, max_value=1.0, value=float(opts["max_df"]), step=0.05)
            opts["sublinear_tf"] = st.checkbox("Sublinear TF Scaling", value=True, help="Apply 1 + log(tf) scaling")

        # Extract Features
        render_divider()
        if st.button("🔧 Extract TF-IDF Features", use_container_width=True, type="primary"):
            with st.spinner("Extracting TF-IDF features..."):
                extractor = TFIDFExtractor(**opts)
                texts = st.session_state.dataset["cleaned_text"].tolist()
                X = extractor.fit_transform(texts)
                st.session_state.vectorizer = extractor
                st.session_state.X_tfidf = X
                st.success(f"Extracted {X.shape[1]} features from {X.shape[0]} documents!")

                # Show feature stats
                st.markdown("### 📊 Feature Statistics")
                stat_cols = st.columns(4)
                with stat_cols[0]:
                    render_metric_card("Documents", format_number(X.shape[0]))
                with stat_cols[1]:
                    render_metric_card("Features", format_number(X.shape[1]))
                with stat_cols[2]:
                    density = (X.nnz / (X.shape[0] * X.shape[1])) * 100
                    render_metric_card("Density", f"{density:.2f}%")
                with stat_cols[3]:
                    render_metric_card("Non-zero Elements", format_number(X.nnz))

        # Show Top Features
        if "vectorizer" in st.session_state and st.session_state.vectorizer is not None:
            render_divider()
            st.markdown("### 🔤 Top Features (Vocabulary Sample)")
            feature_names = st.session_state.vectorizer.get_feature_names()
            sample_features = feature_names[:50]
            st.markdown(", ".join([f"`{f}`" for f in sample_features]) + "...")

# ---- MODEL TRAINING PAGE ----
elif st.session_state.current_page == "🤖 Model Training":
    render_section_header("Model Training")

    # Check prerequisites
    if "X_tfidf" not in st.session_state or st.session_state.X_tfidf is None:
        render_empty_state("🔧", "Features Required", "Please extract TF-IDF features first on the Feature Extraction page.")
    elif st.session_state.dataset is None or "label" not in st.session_state.dataset.columns:
        render_empty_state("📊", "Labels Required", "Dataset must have a 'label' column for training.")
    else:
        # Training Options
        st.markdown("### ⚙️ Training Configuration")

        opts = st.session_state.training_options
        cols = st.columns(3)

        with cols[0]:
            opts["test_size"] = st.slider("Test Split", min_value=0.1, max_value=0.5, value=float(opts["test_size"]), step=0.05)
        with cols[1]:
            opts["cv_folds"] = st.number_input("CV Folds", min_value=2, max_value=10, value=opts["cv_folds"])
        with cols[2]:
            model_options = {
                "logistic_regression": "Logistic Regression",
                "naive_bayes": "Multinomial Naive Bayes",
                "linear_svm": "Linear SVM",
                "random_forest": "Random Forest",
            }
            selected = st.multiselect(
                "Models to Train",
                options=list(model_options.keys()),
                default=opts["models_to_train"],
                format_func=lambda x: model_options[x],
            )
            opts["models_to_train"] = selected

        # Train
        render_divider()
        if st.button("🚀 Train Models", use_container_width=True, type="primary", disabled=len(opts["models_to_train"]) == 0):
            with st.spinner("Training models... This may take a moment."):
                # Prepare data
                X = st.session_state.X_tfidf
                y = st.session_state.dataset["label"].map({"REAL": 1, "FAKE": 0, "real": 1, "fake": 0, 1: 1, 0: 0})

                # Train
                trainer = ModelTrainer(random_state=42)
                trainer.train_all_models(X, y, opts["models_to_train"])
                trainer.cross_validate_all(X, y, opts["models_to_train"], cv=opts["cv_folds"])

                st.session_state.trainer = trainer
                st.session_state.trained_models = trainer.trained_models
                st.session_state.cv_results = trainer.cv_results
                st.session_state.best_model_name = trainer.best_model_name
                st.session_state.best_model = trainer.trained_models.get(trainer.best_model_name)

                st.success("Training completed!")
                st.rerun()

        # Show Results
        if st.session_state.trainer is not None:
            render_divider()
            st.markdown("### 📊 Cross-Validation Results")

            trainer = st.session_state.trainer

            # Results table
            results_data = []
            for key in trainer.cv_results:
                res = trainer.cv_results[key]
                model_name = trainer.MODELS[key]["name"]
                results_data.append({
                    "Model": model_name,
                    "CV Mean": f"{res['mean']:.4f}",
                    "CV Std": f"{res['std']:.4f}",
                    "Min": f"{res['min']:.4f}",
                    "Max": f"{res['max']:.4f}",
                    "Status": "🏆 Best" if key == trainer.best_model_name else "",
                })

            results_df = pd.DataFrame(results_data)
            st.dataframe(results_df, use_container_width=True, hide_index=True)

            # Bar chart
            fig = px.bar(
                results_df,
                x="Model",
                y="CV Mean",
                color="Model",
                color_discrete_sequence=px.colors.qualitative.Set2,
                text="CV Mean",
            )
            fig.update_layout(
                showlegend=False,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Sans", color="#0f172a"),
                margin=dict(l=40, r=20, t=40, b=40),
                yaxis=dict(range=[0, 1.05]),
            )
            fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            # Best model highlight
            if trainer.best_model_name:
                best_name = trainer.MODELS[trainer.best_model_name]["name"]
                best_score = trainer.best_score
                render_alert(f"""
                <strong>🏆 Best Model: {best_name}</strong><br>
                Cross-Validation Accuracy: <strong>{best_score:.4f}</strong>
                """, "success")

# ---- MODEL EVALUATION PAGE ----
elif st.session_state.current_page == "📈 Model Evaluation":
    render_section_header("Model Evaluation")

    if st.session_state.trainer is None:
        render_empty_state("🤖", "No Trained Models", "Please train models first on the Model Training page.")
    else:
        trainer = st.session_state.trainer

        # Model selector
        model_keys = list(trainer.trained_models.keys())
        model_names = {k: trainer.MODELS[k]["name"] for k in model_keys}
        selected_key = st.selectbox("Select Model to Evaluate", model_keys, format_func=lambda x: model_names[x])

        if selected_key:
            model = trainer.trained_models[selected_key]

            # Evaluate on test set
            from sklearn.model_selection import train_test_split
            X = st.session_state.X_tfidf
            y = st.session_state.dataset["label"].map({"REAL": 1, "FAKE": 0, "real": 1, "fake": 0, 1: 1, 0: 0})

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=st.session_state.training_options["test_size"],
                random_state=42, stratify=y
            )

            y_pred = model.predict(X_test)
            y_proba = None
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                from scipy.special import expit
                scores = model.decision_function(X_test)
                y_proba = expit(scores) if scores.ndim == 1 else expit(scores)[:, 1]

            # Metrics
            evaluator = ModelEvaluator()
            metrics = evaluator.evaluate(y_test, y_pred, y_proba, class_names=["FAKE", "REAL"], model_name=model_names[selected_key])

            st.session_state.evaluation_results = {selected_key: metrics}

            # Display Metrics
            st.markdown("### 📊 Performance Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                render_metric_card("Accuracy", f"{metrics['accuracy']:.4f}")
            with metric_cols[1]:
                render_metric_card("Precision", f"{metrics['precision']:.4f}")
            with metric_cols[2]:
                render_metric_card("Recall", f"{metrics['recall']:.4f}")
            with metric_cols[3]:
                render_metric_card("F1 Score", f"{metrics['f1']:.4f}")

            # ROC-AUC if available
            if "roc_auc" in metrics and metrics["roc_auc"]:
                render_metric_card("ROC-AUC", f"{metrics['roc_auc']:.4f}")

            render_divider()

            # Confusion Matrix
            st.markdown("### 🔀 Confusion Matrix")
            cm = metrics["confusion_matrix"]
            fig = px.imshow(
                cm,
                text_auto=True,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=["FAKE", "REAL"],
                y=["FAKE", "REAL"],
                color_continuous_scale="Blues",
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Sans", color="#0f172a"),
                margin=dict(l=40, r=40, t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            # Classification Report
            st.markdown("### 📋 Classification Report")
            report = metrics["classification_report"]
            if isinstance(report, dict):
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

            # ROC Curve
            if "roc_curve" in metrics and metrics["roc_curve"]:
                st.markdown("### 📈 ROC Curve")
                fpr, tpr, _ = metrics["roc_curve"]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC = {metrics["roc_auc"]:.4f})', line=dict(color='#2563eb', width=3)))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(color='#94a3b8', width=1, dash='dash')))
                fig.update_layout(
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="IBM Plex Sans", color="#0f172a"),
                    margin=dict(l=40, r=40, t=40, b=40),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ---- NEWS PREDICTION PAGE ----
elif st.session_state.current_page == "🔮 News Prediction":
    render_section_header("News Prediction")

    if st.session_state.best_model is None or st.session_state.vectorizer is None:
        render_empty_state("🤖", "Model Not Ready", "Please train a model and extract features first.")
    else:
        # Input
        st.markdown("### 📝 Enter News Article")

        input_method = st.radio("Input Method", ["Text Area", "Headline + Text"], horizontal=True)

        if input_method == "Text Area":
            user_text = st.text_area(
                "Article Text",
                placeholder="Paste the full news article text here...",
                height=200,
                label_visibility="collapsed",
            )
            user_headline = ""
        else:
            user_headline = st.text_input("Headline", placeholder="Enter article headline...")
            user_text = st.text_area(
                "Article Text",
                placeholder="Paste the article body text here...",
                height=150,
                label_visibility="collapsed",
            )

        # Model selection
        if st.session_state.trainer:
            model_keys = list(st.session_state.trainer.trained_models.keys())
            model_names = {k: st.session_state.trainer.MODELS[k]["name"] for k in model_keys}
            selected_model_key = st.selectbox(
                "Model",
                model_keys,
                format_func=lambda x: model_names[x],
                index=model_keys.index(st.session_state.best_model_name) if st.session_state.best_model_name in model_keys else 0,
            )
        else:
            selected_model_key = st.session_state.best_model_name

        # Predict
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            predict_btn = st.button("🔮 Predict", use_container_width=True, type="primary", disabled=not user_text.strip())
        with col2:
            explain_btn = st.button("🔍 Explain", use_container_width=True, type="secondary", disabled=not user_text.strip())

        if predict_btn and user_text.strip():
            combined_text = f"{user_headline} {user_text}".strip() if user_headline else user_text

            # Preprocess
            preprocessor = st.session_state.preprocessor or TextPreprocessor(**st.session_state.preprocessing_options)
            cleaned = preprocessor.preprocess(combined_text)

            # Vectorize
            vectorizer = st.session_state.vectorizer
            X = vectorizer.transform([cleaned])

            # Predict
            model = st.session_state.trainer.trained_models[selected_model_key]
            prediction = model.predict(X)[0]

            # Get probability
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0]
                confidence = proba[1] if prediction == 1 else proba[0]
            elif hasattr(model, "decision_function"):
                from scipy.special import expit
                score = model.decision_function(X)[0]
                confidence = expit(score) if prediction == 1 else 1 - expit(score)
            else:
                confidence = 0.5

            # Store result
            label = "REAL" if prediction == 1 else "FAKE"
            label_color = "success" if prediction == 1 else "danger"

            # Save to history
            st.session_state.prediction_history.add_prediction(
                headline=user_headline or "N/A",
                text=user_text,
                prediction=label,
                confidence=confidence,
                model_name=st.session_state.trainer.MODELS[selected_model_key]["name"],
            )

            # Display Result
            render_divider()
            st.markdown("### 🎯 Prediction Result")

            pred_class = "prediction-real" if prediction == 1 else "prediction-fake"
            st.markdown(f"""
            <div class="prediction-card {pred_class}">
                <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: var(--space-4);">
                    <div>
                        <span style="font-size: var(--text-2xl); font-weight: var(--font-bold);">{label}</span>
                        <span class="badge badge-{label_color}" style="margin-left: var(--space-3); font-size: var(--text-sm);">
                            {confidence:.1%} Confidence
                        </span>
                    </div>
                    <div style="font-size: var(--text-sm); color: var(--color-text-tertiary);">
                        Model: {st.session_state.trainer.MODELS[selected_model_key]["name"]}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence bar
            st.markdown("### 📊 Confidence Breakdown")
            conf_cols = st.columns(2)
            with conf_cols[0]:
                st.markdown("**REAL**")
                st.progress(confidence if prediction == 1 else 1 - confidence)
                st.caption(f"{(confidence if prediction == 1 else 1 - confidence):.1%}")
            with conf_cols[1]:
                st.markdown("**FAKE**")
                st.progress(1 - confidence if prediction == 1 else confidence)
                st.caption(f"{(1 - confidence if prediction == 1 else confidence):.1%}")

# ---- EXPLAINABILITY PAGE ----
elif st.session_state.current_page == "🔍 Explainability":
    render_section_header("Model Explainability")

    if st.session_state.best_model is None or st.session_state.vectorizer is None:
        render_empty_state("🤖", "Model Not Ready", "Please train a model and extract features first.")
    else:
        # Initialize explainer
        if st.session_state.explainer is None:
            st.session_state.explainer = ModelExplainer(
                st.session_state.best_model,
                st.session_state.vectorizer,
                class_names=["FAKE", "REAL"],
            )

        explainer = st.session_state.explainer

        # Global Feature Importance
        st.markdown("### 🌍 Global Feature Importance")

        try:
            importance = explainer.get_global_importance(top_n=20)
            if importance is not None and len(importance) > 0:
                imp_df = pd.DataFrame(importance, columns=["Feature", "Importance"])
                imp_df = imp_df.sort_values("Importance", ascending=True)

                fig = px.bar(imp_df, x="Importance", y="Feature", orientation='h',
                            color="Importance", color_continuous_scale="RdBu_r",
                            color_continuous_midpoint=0)
                fig.update_layout(
                    height=500,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="IBM Plex Sans", color="#0f172a"),
                    margin=dict(l=150, r=20, t=40, b=40),
                    yaxis=dict(tickfont=dict(size=10)),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            else:
                render_empty_state("📊", "No Feature Importance", "This model doesn't support feature importance extraction.")
        except Exception as e:
            st.error(f"Error computing feature importance: {e}")

        render_divider()

        # Local Explanation
        st.markdown("### 🔍 Local Explanation (Single Prediction)")

        sample_idx = st.number_input("Sample Index", min_value=0, max_value=len(st.session_state.dataset)-1, value=0, key="explain_idx")
        sample_text = st.session_state.dataset.iloc[sample_idx]["text"]

        if st.button("🔍 Explain This Sample", use_container_width=True, type="primary"):
            # Preprocess
            preprocessor = st.session_state.preprocessor or TextPreprocessor(**st.session_state.preprocessing_options)
            cleaned = preprocessor.preprocess(sample_text)

            # Vectorize
            X = st.session_state.vectorizer.transform([cleaned])

            # Get explanation
            explanation = explainer.explain_prediction(X[0], top_n=15)

            if explanation:
                st.markdown("#### Top Contributing Features")
                for i, (feature, weight) in enumerate(explanation):
                    bar_class = "feature-bar-positive" if weight > 0 else "feature-bar-negative"
                    st.markdown(f"""
                    <div style="margin-bottom: var(--space-2);">
                        <div style="display: flex; justify-content: space-between; margin-bottom: var(--space-1);">
                            <code style="font-size: var(--text-sm);">{feature}</code>
                            <span style="font-size: var(--text-sm); font-weight: var(--font-medium); color: {'var(--color-success)' if weight > 0 else 'var(--color-danger)'};">
                                {weight:+.4f}
                            </span>
                        </div>
                        <div class="feature-bar">
                            <div class="feature-bar-fill {bar_class}" style="width: {min(abs(weight) * 10, 100)}%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # Summary
            summary = create_explanation_summary(explanation)
            st.markdown("#### Summary")
            st.markdown(summary)

# ---- PREDICTION HISTORY PAGE ----
elif st.session_state.current_page == "📜 Prediction History":
    render_section_header("Prediction History")

    history = st.session_state.prediction_history
    history_df = history.get_history()

    if len(history_df) == 0:
        render_empty_state("📜", "No Predictions Yet", "Make predictions on the News Prediction page to build history.")
    else:
        # Stats
        st.markdown("### 📊 History Statistics")
        stat_cols = st.columns(4)
        with stat_cols[0]:
            render_metric_card("Total Predictions", format_number(len(history_df)))
        with stat_cols[1]:
            real_count = int((history_df["prediction"] == "REAL").sum())
            render_metric_card("REAL Predictions", format_number(real_count))
        with stat_cols[2]:
            fake_count = int((history_df["prediction"] == "FAKE").sum())
            render_metric_card("FAKE Predictions", format_number(fake_count))
        with stat_cols[3]:
            avg_conf = history_df["confidence"].mean()
            render_metric_card("Avg Confidence", f"{avg_conf:.1%}")

        render_divider()

        # Filters
        st.markdown("### 🔍 Filters")
        filter_cols = st.columns(3)
        with filter_cols[0]:
            pred_filter = st.selectbox("Prediction", ["All", "REAL", "FAKE"])
        with filter_cols[1]:
            model_filter = st.selectbox("Model", ["All"] + history_df["model_name"].unique().tolist())
        with filter_cols[2]:
            sort_by = st.selectbox("Sort By", ["timestamp", "confidence", "prediction"], index=0)

        # Apply filters
        filtered = history_df.copy()
        if pred_filter != "All":
            filtered = filtered[filtered["prediction"] == pred_filter]
        if model_filter != "All":
            filtered = filtered[filtered["model_name"] == model_filter]

        # Sort
        ascending = sort_by != "confidence"
        filtered = filtered.sort_values(sort_by, ascending=ascending)

        # Display
        st.markdown(f"### 📋 Predictions ({len(filtered)} of {len(history_df)})")
        display_df = filtered.copy()
        display_df["timestamp"] = pd.to_datetime(display_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        display_df["confidence"] = display_df["confidence"].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A")

        # Color code predictions
        def highlight_prediction(val):
            if val == "REAL":
                return "background-color: #d1fae5; color: #065f46;"
            elif val == "FAKE":
                return "background-color: #fee2e2; color: #991b1b;"
            return ""

        styled_df = display_df.style.applymap(highlight_prediction, subset=["prediction"])
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        # Export
        render_divider()
        col1, col2 = st.columns(2)
        with col1:
            csv = history.export_csv()
            st.download_button(
                "📥 Download CSV",
                data=csv,
                file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col2:
            if st.button("🗑️ Clear History", use_container_width=True, type="secondary"):
                history.clear()
                st.success("History cleared!")
                st.rerun()