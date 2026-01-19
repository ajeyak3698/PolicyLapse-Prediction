# PolicyLapse-Prediction

## Overview

PolicyLapse-Prediction is a research-grade, production-ready Python project that predicts insurance policy lapse (non-renewal) using structured tabular data and modern machine learning techniques. The repository contains data processing pipelines, feature engineering utilities, model training, evaluation scripts, and reproducible notebooks to help actuaries and data scientists build, evaluate, and interpret lapse-risk models.

This README is intentionally thorough: it explains the problem, describes the repository layout, shows how to reproduce experiments, gives example usage, lists evaluation metrics and baseline results, and provides tips for deployment and contribution.

---

## Key Features

- End-to-end pipeline: data ingestion -> cleaning -> feature engineering -> training -> evaluation -> explainability
- Multiple model backends: scikit-learn, XGBoost, LightGBM (modular training wrappers)
- Reproducible notebooks: exploratory analysis and model development in Jupyter
- Comprehensive evaluation: AUC, Precision-Recall, calibration, and business-focused metrics
- Explainability: SHAP integration and feature importance reporting
- Easy experimentation: configuration-driven training with seed control and logging

---

## Motivation

Policy lapse (non-renewal) directly impacts insurance lifetime value and churn mitigation strategies. Predicting lapse risk enables targeted retention offers, better pricing, and risk-aware underwriting. This project provides a practical and transparent pipeline to build predictive models for lapse and measure their real-world impact.

---

## Quick start

Prerequisites
- Python 3.9+ (tested on 3.9–3.11)
- pip or conda
- Optional: GPU for faster LightGBM/XGBoost training (not required)

Installation (recommended: in a virtual environment)

```bash
python -m venv .venv
source .venv/bin/activate  # Linux / macOS
.\.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

If requirements.txt is not present, install essentials:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm shap matplotlib seaborn jupyterlab
```

Data
- This repository does not include private policyholder data. Example and synthetic datasets are available in the `data/` folder or via the provided notebooks.

Run a quick training on example data:

```bash
python scripts/train.py --config configs/default.yaml --mode quick
```

Start the notebooks:

```bash
jupyter lab notebooks/
```

---

## Usage examples

1) Train a production model

```bash
python scripts/train.py --config configs/production.yaml
```

2) Evaluate a saved model

```bash
python scripts/evaluate.py --model-path outputs/models/best_model.pkl --data-path data/test.csv
```

3) Export feature importance and SHAP explanations (notebook-driven)

Open `notebooks/01_exploration_and_shap.ipynb` and run the SHAP cells to generate per-policy explanations.

---

## Directory structure

A recommended layout — adjust to your repo contents:

- data/                       # Example and synthetic datasets (CSV)
- notebooks/                  # EDA, model analysis, SHAP explanation notebooks
- src/                        # Main python package
  - data/                     # data loaders and preprocessing pipelines
  - features/                 # feature engineering utilities
  - models/                   # model wrappers and training utilities
  - eval/                     # evaluation metrics and plotting
  - utils/                    # helpers: logging, seed setting, persistence
- scripts/                    # CLI scripts: train.py, evaluate.py, predict.py
- configs/                    # YAML config files for experiments
- outputs/                    # generated artifacts (models, figures, logs)
- tests/                      # unit tests
- requirements.txt            # pinned dependencies
- README.md                   # this file

---

## Modeling approach

1. Data cleaning: impute missing values, normalize or transform skewed variables, treat categorical variables with frequency encoding or target encoding where appropriate.
2. Feature engineering: create tenure, premium ratios, policy-change indicators, and interaction features informed by domain knowledge.
3. Modeling: baseline logistic regression and tree-based ensembles (XGBoost / LightGBM). Use stratified K-fold cross validation and careful temporal validation if time-ordered data is available.
4. Calibration: post-hoc calibration (Platt scaling or isotonic) to ensure predicted probabilities are well-calibrated for business decisions.
5. Explainability: SHAP values for global and local interpretability.

---

## Evaluation & Business-oriented metrics

Standard metrics
- AUC-ROC — discrimination ability
- Average Precision (Precision-Recall) — useful for imbalanced target
- Brier score — calibration quality

Business metrics
- Expected retention lift: estimate expected premium saved by targeting a fraction of high-risk policies
- Cost-sensitive confusion matrix: weigh false negatives (missed high-risk) vs false positives (unnecessary retention cost)

Recommended reporting
- Present decile lift charts and cumulative gains
- Show calibration plots and reliability diagrams

Example baseline results (on example dataset)

- Logistic Regression: AUC 0.72, Avg Precision 0.31
- XGBoost: AUC 0.80, Avg Precision 0.45
- Calibrated XGBoost: Brier score improved by ~8%

Note: your real dataset and validation strategy will determine realistic results — treat these as illustrative.

---

## Reproducibility

- Set seeds for numpy, python random, and any framework-specific RNGs in `src/utils/seed.py`.
- Use the provided `configs/*.yaml` to capture hyperparameters and preprocessing choices.
- Log experiments with the built-in logger or integrate with MLflow/W&B by adding a few lines to `scripts/train.py`.

Example deterministic run:

```bash
python -u scripts/train.py --config configs/default.yaml --seed 42 --deterministic True
```

---

## Deployment & Inference

- Use `scripts/predict.py` to run batch inference on new policy data and produce per-policy risk scores.
- Export the trained model (joblib / pickle) and a small metadata JSON that lists feature columns, encoders, and expected input schema.
- For low-latency scoring, convert the model to ONNX or serve with a lightweight FastAPI microservice (example scaffold in `src/serving/`).

---

## Tests

Run tests with pytest:

```bash
pytest -q
```

Add unit tests for preprocessing pipelines, custom metrics, and wrapper classes to ensure stable behavior during refactor.

---

## Contributing

Contributions are welcome. Suggested workflow:
1. Fork the repo
2. Create a feature branch
3. Add tests for new functionality
4. Open a pull request describing your changes

Please follow the Python style guide (PEP8) and add docstrings for public functions and classes.

---

## Troubleshooting & Tips

- Memory: use chunked CSV reading or Dask for very large datasets
- Class imbalance: try up/down-sampling, class weights, or using metrics suited for imbalance
- Temporal leakage: always use time-aware splits when features or target reflect future information

---

## Acknowledgments

- Inspired by actuarial best practice for retention modeling and by open-source model explainability work (SHAP)

---

## License

This project is open-source. Replace or confirm the LICENSE file as appropriate. Suggested: MIT License.

---

## Contact

Maintainer: ajeyak3698

If you use this repository in published work, please cite or attribute appropriately.