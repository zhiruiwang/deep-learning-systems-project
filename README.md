# Deep Learning Systems: Personalized Fashion Recommendation

Neural collaborative filtering for fashion recommendation using the H&M Kaggle dataset. This project implements a baseline MLP recommender and compares it with **Two Tower** and **DLRM** architectures in PyTorch.

---

## Overview

- **Task:** Predict the probability of a customer–article (purchase) interaction from user/item IDs and side features (customer age, article product type).
- **Models:** Baseline MLP (BCE), Two Tower (in-batch negative softmax), DLRM-style (BCE).
- **Evaluation:** Test-set AUC, Precision@K, Recall@K; learning curves.

---

## Dataset

**[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)** (Kaggle). 

**Required files** (place in `data/raw/`):

| File | Description |
|------|-------------|
| `transactions_train.csv` | Customer–article transactions (date, customer_id, article_id, etc.) |
| `articles.csv` | Article metadata (product type, etc.) |
| `customers.csv` | Customer attributes (e.g., age) |

After downloading from Kaggle, the project expects:

```
data/
  raw/
    transactions_train.csv
    articles.csv
    customers.csv
```

---

## Setup

1. **Clone or download** this repository.

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   Core packages used by the notebook: `torch`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `tqdm`, `jupyter`.

---

## How to Run

1. Ensure the H&M data files are in `data/raw/`.
2. Start Jupyter:
   ```bash
   jupyter notebook
   ```
   or open `deep_learning.ipynb` in JupyterLab / VS Code.
3. Run all cells (**Kernel → Restart & Run All**). The notebook will load data, train the three models, and report test metrics and learning curves.

Training uses a subsample of the full dataset and fixed random seeds for reproducibility.

---

## Project Structure

| Path | Description |
|------|-------------|
| `deep_learning.ipynb` | Main notebook (Tasks 1–6): data load, baseline MLP, Two Tower, DLRM, evaluation, summary |
| `Deep_Learning_Systems_Analysis_Report.pdf` | Report export for submission |
| `data/raw/` | H&M Kaggle CSV files (not in repo; download from link above) |
| `requirements.txt` | Python dependencies |

---

## Results (summary)

| Model | Test AUC | P@5 | P@10 |
|-------|----------|-----|------|
| Baseline MLP | 0.373 | 0.113 | 0.150 |
| **Two Tower** | **0.524** | 0.072 | 0.142 |
| DLRM | 0.380 | 0.114 | 0.147 |

See `Deep_Learning_Systems_Analysis_Report.pdf` for full results, interpretation, limitations, and references.

---

## References

- He et al. (2017). Neural collaborative filtering. *WWW*.
- Naumov et al. (2019). Deep learning recommendation model. *arXiv*.
- Yi et al. (2019). Sampling-bias-corrected neural modeling for large corpus item recommendations. *RecSys*.

Full citations are in the report.
