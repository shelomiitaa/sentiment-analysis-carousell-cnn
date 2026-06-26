# Sentiment Analysis of Carousell Reviews Using CNN + FastText

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow) ![FastText](https://img.shields.io/badge/FastText-cc.id.300-green) ![Accuracy](https://img.shields.io/badge/Accuracy-93.83%25-brightgreen) ![ROC--AUC](https://img.shields.io/badge/ROC--AUC-0.9789-brightgreen)

> Undergraduate thesis project — Binary sentiment classification of Indonesian-language user reviews from the Carousell marketplace application using Convolutional Neural Networks (CNN) with FastText pre-trained word embeddings.

---

## Overview

This project classifies user reviews of the Carousell mobile marketplace app (scraped from Google Play Store) into **positive** or **negative** sentiment. The pipeline handles informal Indonesian text, including slang, abbreviations, and mixed-language expressions common in app reviews.

The model combines **FastText's pre-trained Indonesian word vectors** (`cc.id.300.bin`, 300-dimensional) with a **1D CNN architecture** for feature extraction and classification.

---

## Results

### Selected Configuration (Split 80:20)

The **80:20 split** was selected as the final configuration. While 90:10 yields marginally higher metrics, its test set of only 300 samples is insufficient for reliable evaluation. Conversely, 70:30 reduces training data to 2,100 samples, limiting the model's exposure to the high variability of informal Indonesian text. The 80:20 split provides the optimal balance between sufficient training data (2,400 samples) and a robust test set (600 samples) for trustworthy performance estimation.

| Metric | Score |
|--------|-------|
| Accuracy | **93.83%** |
| Precision | **95.10%** |
| Recall | **92.97%** |
| F1-Score | **94.02%** |
| ROC-AUC | **0.9789** |

### Split Ratio Comparison

| Split | Train | Test | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Epoch |
|-------|-------|------|----------|-----------|--------|----------|---------|-------|
| 70:30 | 2100 | 900 | 94.67% | 95.79% | 93.71% | 94.74% | 0.9808 | 15 |
| 80:20 | 2400 | 600 | 93.83% | 95.10% | 92.97% | 94.02% | 0.9789 | 13 |
| 90:10 | 2700 | 300 | 94.67% | 96.03% | 93.55% | 94.77% | **0.9872** | 14 |

### Classification Report (80:20 Split)

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Negative (0) | 0.93 | 0.94 | 0.94 | 287 |
| Positive (1) | 0.95 | 0.94 | 0.94 | 313 |
| **Weighted Avg** | **0.94** | **0.94** | **0.94** | 600 |

### Confusion Matrix & ROC Curve (80:20 Split)

> TP: 293 · TN: 270 · FP: 17 · FN: 20

_Confusion matrix and ROC curve visualizations are generated in the notebook._

---

## Dataset

- **Source:** Google Play Store reviews of the Carousell app (Indonesian users)
- **Total labeled data:** 3,000 reviews (1,500 positive · 1,500 negative)
- **Language:** Informal Indonesian (Bahasa Indonesia) with slang and abbreviations

### Preprocessing Pipeline

1. Case normalization & punctuation removal
2. Slang word normalization (`slangwords.txt`)
3. Abbreviation expansion (`kamus_singkatan.csv`)
4. Stopword removal (`stopwords.txt`)
5. Tokenization & FastText embedding lookup

---

## Model Architecture

```
Input (tokenized text)
    ↓
Embedding Layer (FastText cc.id.300, frozen)
    ↓
Conv1D (128 filters, kernel size 5, ReLU)
    ↓
GlobalMaxPooling1D
    ↓
Dense (64, ReLU) → Dropout (0.5)
    ↓
Dense (1, Sigmoid) → Binary Output
```

**Training config:** Adam optimizer · Binary cross-entropy loss · Early stopping (patience=3) · Best epoch restored

---

## Repository Structure

```
sentiment-analysis-carousell-cnn/
├── Sentiment_Analysis.ipynb       # Main notebook (full pipeline)
├── labeled_data_combined.xlsx     # Raw labeled dataset
├── labeled_data_combined_cleaned.xlsx  # Cleaned dataset
├── label-positif.xlsx             # Positive class labels
├── label-negatif.xlsx             # Negative class labels
├── kamus_singkatan.csv            # Abbreviation dictionary
├── slangwords.txt                 # Slang normalization dictionary
├── stopwords.txt                  # Indonesian stopwords list
└── .gitignore
```

---

## How to Run

### Requirements

```bash
pip install tensorflow keras numpy pandas scikit-learn matplotlib seaborn wordcloud gensim
```

### FastText Embeddings

Download the pre-trained Indonesian FastText model (300-dim):

```bash
# ~4.2 GB — download from FastText official
wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.id.300.bin.gz
gunzip cc.id.300.bin.gz
```

> The `.bin` file is not included in this repo due to size. Place it in the root directory before running the notebook.

### Running the Notebook

Open `Sentiment_Analysis.ipynb` in **Google Colab** (recommended due to RAM requirements for loading the 300-dim FastText binary) or a local environment with ≥8 GB RAM.

---

## Key Findings

- CNN with FastText embeddings achieves **consistent performance across all split ratios** (~94% accuracy range), indicating robust generalization on informal Indonesian text.
- The **80:20 split was selected as the final configuration**, balancing sufficient training data (2,400 samples) with a reliable test set (600 samples). The 90:10 split's higher ROC-AUC (0.9872 vs 0.9789) is considered less trustworthy given its test set is only 300 samples.
- **Slang and abbreviation normalization** is critical for Indonesian informal text; raw tokenization without this preprocessing step significantly degrades embedding quality.
- Word cloud analysis reveals that negative reviews are dominated by terms related to **fraud ("penipu"), account issues ("banned", "login"), and app bugs**, while positive reviews center on **ease of use ("mudah"), helpful features ("membantu"), and successful transactions**.

---

## Tech Stack

| Component | Tool |
|-----------|------|
| Language | Python 3.x |
| Deep Learning | TensorFlow / Keras |
| Word Embeddings | FastText (`cc.id.300.bin`) |
| Data Processing | Pandas, NumPy |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Environment | Google Colab |

---

## Author

**Shelomita Marjan** · Computer Science, Universitas Muslim Indonesia  
📧 [LinkedIn](https://linkedin.com/in/shelomiitaa)

> This project was completed as an undergraduate thesis (skripsi) and submitted for academic journal publication.
