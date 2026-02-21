# 🔍 Beyond Binary: Payment Fraud Risk Classification with Machine Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)

**A machine learning pipeline for proactive, risk-stratified payment fraud intelligence**  

[📄 Read the Paper](#-publication) · [📊 View Results](#-results) · [🚀 Quick Start](#-quick-start) · [📁 Data](#-data)

</div>

---

## 📖 Overview

Most payment fraud detection systems are **reactive and binary** — they flag individual suspicious transactions after the fact. This project takes a fundamentally different approach: classifying **aggregate fraud risk intensity** across payment channels and time periods into structured risk tiers, enabling proactive monitoring and strategic decision-making.

> *"The question is not just which individual transaction is fraudulent — it is where, when, and how fraud risk concentrates systematically across payment channels."*

### 🎯 What This Project Does

- **Multi-class risk classification** (Low / Medium / High) of aggregated payment fraud data using Logistic Regression and Random Forest
- **Unsupervised fraud typology discovery** via KMeans clustering + PCA visualisation
- **End-to-end ML pipeline**: EDA → preprocessing → feature engineering → modelling → evaluation
- **Business-ready insights** aligned with EU PSD2 regulatory requirements

---

## 📊 Results at a Glance

| Model | Weighted F1 | Weighted Recall | High-Risk Precision | High-Risk Recall |
|-------|-------------|-----------------|---------------------|------------------|
| Logistic Regression | 0.80 | 0.80 | ~0.80 | ~0.80 |
| **Random Forest** ✅ | **0.92** | **0.93** | **1.00** | **1.00** |

> **Random Forest achieves perfect precision and recall on the High-risk class** — zero missed high-risk windows, zero false alarms for the most critical fraud tier.

### 🔎 Three Fraud Typologies Discovered

| Cluster | Profile | Characteristics | Mitigation Strategy |
|---------|---------|-----------------|---------------------|
| 🎯 Type 1 | High-Value Targeted | Low volume, very high per-tx value | Enhanced KYC, out-of-band verification |
| 📦 Type 2 | High-Volume Scaled | Very high volume, low per-tx value | Velocity controls, rate limiting |
| 🔀 Type 3 | Mixed-Profile Hybrid | Moderate value + volume | Behavioural analytics |

---

## 🗂️ Repository Structure

```
payment-fraud-ml/
│
├── 📁 data/
│   ├── raw/                    # Original CSVs from data.gov.ie
│   │   ├── card_payments_2022.csv
│   │   ├── card_payments_2023.csv
│   │   ├── card_payments_2024.csv
│   │   ├── credit_transfers_fraud.csv
│   │   ├── direct_debits_fraud.csv
│   │   ├── emoney_fraud.csv
│   │   └── payment_transactions_fraud.csv
│   └── processed/              # Engineered feature datasets
│
├── 📁 notebooks/
│   ├── 01_eda.ipynb            # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb  # Feature engineering pipeline
│   ├── 03_modelling.ipynb      # Model training and evaluation
│   └── 04_clustering.ipynb     # KMeans + PCA typology discovery
│
├── 📁 src/
│   ├── features.py             # Feature engineering functions
│   ├── models.py               # Model training and evaluation
│   ├── clustering.py           # KMeans + PCA pipeline
│   ├── visualisation.py        # Chart and plot generation
│   └── utils.py                # Helper utilities
│
├── 📁 outputs/
│   ├── figures/                # All EDA and results charts
│   ├── models/                 # Serialised trained models
│   └── reports/                # Classification reports
│
├── 📁 paper/
│   └── fraud_detection_paper.tex   # Publication-ready LaTeX
│
├── requirements.txt
├── environment.yml
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip or conda

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/payment-fraud-ml.git
cd payment-fraud-ml

# Option A: pip
pip install -r requirements.txt

# Option B: conda
conda env create -f environment.yml
conda activate fraud-ml
```

### Run the Full Pipeline

```bash
# 1. Exploratory Data Analysis
jupyter notebook notebooks/01_eda.ipynb

# 2. Feature Engineering
jupyter notebook notebooks/02_preprocessing.ipynb

# 3. Model Training & Evaluation
jupyter notebook notebooks/03_modelling.ipynb

# 4. Clustering & Typology Discovery
jupyter notebook notebooks/04_clustering.ipynb
```

---

## 📐 Methodology

### Machine Learning Task

**Primary task:** Multi-class classification — assigning fraud observations to ordered risk tiers

```
Y ∈ { LOW, MEDIUM, HIGH }
```

Derived via quantile-based thresholding on a Fraud Intensity Score:

```
FIS_i = α · FraudValue_normalised + β · FraudVolume_normalised

Labels:
  LOW    →  FIS < Q₃₃
  MEDIUM →  Q₃₃ ≤ FIS < Q₆₇
  HIGH   →  FIS ≥ Q₆₇
```

**Secondary task:** Unsupervised KMeans clustering to discover latent fraud typologies

### Feature Engineering

| Feature | Formula | Purpose |
|---------|---------|---------|
| `avg_fraud_per_tx` | `fraud_value / fraud_volume` | Per-transaction intensity |
| `value_growth_rate` | `(V_t - V_{t-1}) / V_{t-1}` | Temporal velocity |
| `volume_growth_rate` | `(N_t - N_{t-1}) / N_{t-1}` | Transaction velocity |
| `channel_risk_ratio` | `channel_value / total_value` | Concentration measure |
| `PaymentType_*` | One-hot encoded | Channel indicators |

### Pipeline Architecture

```
Raw Data (data.gov.ie)
       │
       ▼
┌─────────────────┐
│  Data Ingestion │  7 CSV datasets, multiple payment channels
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│      EDA        │  Distribution, temporal, heatmap analysis
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│  Feature Engineering    │  Median imputation, OHE, growth rates
└────────────┬────────────┘
             │
      ┌──────┴──────┐
      │             │
      ▼             ▼
┌──────────┐  ┌──────────────┐
│ Logistic │  │    Random    │
│Regression│  │    Forest    │
│(baseline)│  │  (primary)   │
└──────────┘  └──────────────┘
      │             │
      └──────┬──────┘
             │
             ▼
     ┌───────────────┐
     │   KMeans +    │
     │   PCA (k=3)   │
     └───────────────┘
             │
             ▼
    Fraud Typology Report
    + Risk Classification
```

---

## 📁 Data

All data is sourced from **Ireland's Open Government Data Portal** ([data.gov.ie](https://data.gov.ie)), which publishes official payment fraud statistics under EU PSD2 reporting requirements.

| Dataset | Description | Link |
|---------|-------------|------|
| Payment Transactions Fraud | All-channel aggregate | [data.gov.ie](https://data.gov.ie) |
| Card Payments 2022 (Fraud) | Card channel, 2022 | [data.gov.ie](https://data.gov.ie) |
| Card Payments 2023 (Fraud) | Card channel, 2023 | [data.gov.ie](https://data.gov.ie) |
| Card Payments 2024 (Fraud) | Card channel, 2024 | [data.gov.ie](https://data.gov.ie) |
| Credit Transfers (Fraud)   | CT channel | [data.gov.ie](https://data.gov.ie) |
| Direct Debits (Fraud)      | DD channel | [data.gov.ie](https://data.gov.ie) |
| E-Money (Fraud)            | EMI channel | [data.gov.ie](https://data.gov.ie) |

> **Data is publicly available and free to use.** Place downloaded CSVs in `data/raw/` before running the notebooks.

---

## 💡 Key Findings

### 1. Fraud is structurally concentrated, not random
Card payments account for **>60% of aggregate fraud value** despite being one of many payment channels. This structural concentration means risk cannot be treated as uniformly distributed.

### 2. Random Forest captures the non-linearity
The 15% F1 improvement over Logistic Regression reflects the non-linear, interaction-rich nature of fraud intensity signals — exactly the domain where ensemble methods excel.

### 3. Clustering reveals operationally distinct fraud modes
The three typologies discovered are not labelled anywhere in the raw data — they emerge from the feature geometry. Each requires a fundamentally different mitigation strategy.

### 4. Temporal structure is real and exploitable
Fraud intensity exhibits identifiable Q3 spikes and secular growth trends. A classifier trained on historical risk patterns can anticipate elevated risk windows before they peak.

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.4
matplotlib>=3.8
seaborn>=0.13
jupyterlab>=4.0
scipy>=1.11
joblib>=1.3
```

See `requirements.txt` for full pinned versions.

---

## 🔮 Future Extensions

- [ ] Multi-country EU dataset integration for cross-jurisdictional validation
- [ ] Real-time streaming pipeline (Apache Kafka / Flink)
- [ ] Graph Neural Network for coordinated fraud ring detection
- [ ] LSTM / Transformer for sequential temporal modelling
- [ ] SHAP-based explainability for EU AI Act compliance

---

## 📄 Publication

This work was submitted as the assessed project for:

- **Module:** Programming for Financial Data Science (H9PFDS)
- **Programme:** MSc Financial Technology (Year 1)
- **Institution:** National College of Ireland, Dublin
- **Student:** Iyanuoluwa Gabriel Olaniran (ID: 24278165)

The accompanying LaTeX paper (`paper/fraud_detection_paper.tex`) is formatted for academic publication and includes full mathematical derivations, equations, and references.

---

## 📬 Contact

**Iyanuoluwa Gabriel Olaniran**  
MSc FinTech — National College of Ireland  
📧 24278165@ncirl.ie  
🔗 [LinkedIn](https://linkedin.com) | 🐦 [Twitter](https://twitter.com)

---

## 📜 License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

Data sourced from [data.gov.ie](https://data.gov.ie) under the Irish Government Open Data Licence.

---

<div align="center">
<sub>Built with ❤️ in Dublin · National College of Ireland · 2025</sub>
</div>
