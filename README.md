# 🎗️ Breast Cancer Prediction - Reproducibility Case Study

[![CI/CD](https://github.com/ahtalebi/breast-cancer-versioned/actions/workflows/ci.yml/badge.svg)](https://github.com/ahtalebi/breast-cancer-versioned/actions)

A machine learning project demonstrating **reproducibility**, **version control**, and **iterative model improvement**.

---

## 🎯 Project Goal

Predict breast cancer diagnosis (malignant vs benign) using **3 iterative versions**:

| Version | Model | Accuracy | F1-Score | Notes |
|---------|-------|----------|----------|-------|
| v1.0 | Logistic Regression | TBD | TBD | Baseline with all features |
| v2.0 | Random Forest + Feature Selection | TBD | TBD | Top 10 features |
| v3.0 | XGBoost + Hyperparameter Tuning | TBD | TBD | Optimized |

---

## 📊 Dataset

**Breast Cancer Wisconsin (Diagnostic) Dataset**
- **Source**: UCI ML Repository (via scikit-learn)
- **Samples**: 569
- **Features**: 30 (computed from cell images)
- **Classes**: 
  - Malignant (212 samples)
  - Benign (357 samples)

### Features

30 numeric features computed from digitized images of fine needle aspirate (FNA) of breast mass:
- Mean radius, texture, perimeter, area, smoothness
- Standard error of above
- "Worst" (mean of 3 largest values) of above

### Download Data
```bash
# Load dataset (built into scikit-learn)
python data/load_data.py
```

---

## 🔄 Reproducibility Guarantees

### 1. **Fixed Random Seeds**
```python
RANDOM_STATE = 42  # Used everywhere
```

### 2. **Exact Package Versions**
```bash
pip install -r requirements.txt
```

### 3. **Version Tags**
```bash
git checkout v1.0  # Exact code for v1.0
git checkout v2.0  # Exact code for v2.0
git checkout v3.0  # Exact code for v3.0
```

### 4. **Documented Train/Test Split**
- 80% train, 20% test
- Stratified sampling
- Same split across all versions

---

## 🏗️ Project Structure
```
breast-cancer-versioned/
├── .github/workflows/ci.yml
├── data/
│   ├── load_data.py
│   ├── breast_cancer.csv
│   └── DATASET_INFO.md
├── experiments/
│   ├── v1_baseline.py          # Logistic Regression
│   ├── v2_feature_selection.py # Random Forest + Top 10 features
│   └── v3_tuned.py             # XGBoost + Hyperparameter tuning
├── models/
│   ├── v1.0/
│   ├── v2.0/
│   └── v3.0/
├── results/
│   ├── v1_results.json
│   ├── v2_results.json
│   └── v3_results.json
├── tests/
│   └── test_reproducibility.py
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Setup
```bash
# Clone
git clone https://github.com/ahtalebi/breast-cancer-versioned.git
cd breast-cancer-versioned

# Virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Load data
python data/load_data.py
```

### Run Experiments
```bash
# Version 1.0 - Baseline
git checkout v1.0
python experiments/v1_baseline.py

# Version 2.0 - Feature Selection
git checkout v2.0
python experiments/v2_feature_selection.py

# Version 3.0 - Tuned Model
git checkout v3.0
python experiments/v3_tuned.py
```

---

## 📈 Results

### Version Comparison

| Metric | v1.0 | v2.0 | v3.0 |
|--------|------|------|------|
| Accuracy | TBD% | TBD% | TBD% |
| Precision | TBD | TBD | TBD |
| Recall | TBD | TBD | TBD |
| F1-Score | TBD | TBD | TBD |
| ROC-AUC | TBD | TBD | TBD |
| Training Time | TBD | TBD | TBD |

*Updated after each version release*

---

## 🌿 Git Workflow

### Branching Strategy
```
main (stable, tagged releases)
  ↓
develop (integration branch)
  ↓
feature/v1-baseline
feature/v2-feature-selection
feature/v3-hyperparameter-tuning
```

### Version Tags
```bash
# List versions
git tag

# Checkout specific version
git checkout v1.0

# Compare versions
git diff v1.0 v2.0
```

### Commits

Follow conventional commits:
```
feat: Add XGBoost model
fix: Correct class imbalance handling
docs: Update results for v2.0
test: Add reproducibility tests
```

---

## 🧪 Testing
```bash
# Run all tests
python -m pytest tests/

# Test reproducibility
python tests/test_reproducibility.py
```

Tests verify:
- ✅ Same random seed = same results
- ✅ Same data split across versions
- ✅ Model loads correctly
- ✅ Predictions are deterministic

---

## 📦 Releases

Each release includes:
- ✅ Tagged commit (v1.0, v2.0, v3.0)
- ✅ Trained model (.pkl)
- ✅ Results (JSON)
- ✅ Confusion matrix plot
- ✅ Feature importance (if applicable)
- ✅ Changelog

**Download:** [GitHub Releases](https://github.com/ahtalebi/breast-cancer-versioned/releases)

---

## 🎓 Learning Objectives

This project teaches:
1. ✅ **Reproducibility** - Same code = same results
2. ✅ **Version Control** - Track model evolution
3. ✅ **Git Workflow** - Branching, tagging, releases
4. ✅ **Iterative Improvement** - Build on previous versions
5. ✅ **Documentation** - Clear setup instructions
6. ✅ **Testing** - Automated checks
7. ✅ **CI/CD** - Automated validation

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -m 'feat: Add new feature'`)
4. Push branch (`git push origin feature/improvement`)
5. Open Pull Request

---

## 📚 References

- **Dataset**: Dua, D. and Graff, C. (2019). UCI Machine Learning Repository
- **Paper**: Street, W.N., Wolberg, W.H., & Mangasarian, O.L. (1993). Nuclear feature extraction for breast tumor diagnosis.
- **Source**: https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)

---

## 📄 Citation
```bibtex
@software{breast_cancer_versioned,
  author = {Your Name},
  title = {Breast Cancer Prediction - Reproducibility Case Study},
  year = {2024},
  url = {https://github.com/ahtalebi/breast-cancer-versioned}
}
```

---

## 📝 License

MIT License

---

## 🏥 Medical Disclaimer

This is an educational project. **Do NOT use for actual medical diagnosis.**
Always consult qualified healthcare professionals.

---

**Built for learning ML reproducibility and version control best practices** 🎓
# breast-cancer-versioned
