# AI Engineering Bootcamp Assignment

Machine Learning and Deep Learning assignment notebooks, completed by **Sania Shakeel**.

## Contents

| File | Description |
|---|---|
| `Sania_Shakeel_ML_Assignment.ipynb` | Customer churn prediction with scikit-learn: data inspection, leakage-free preprocessing pipeline, Logistic Regression vs Random Forest, `max_depth` tuning and conclusion. |
| `Sania_Shakeel_DL_Assignment.ipynb` | PyTorch MLP on the two-feature `make_moons` dataset from Chapter 1: tensor inspection, training, learning curves and a controlled learning-rate experiment. |
| `online_store_customer_churn.csv` | Synthetic customer churn dataset used by the ML notebook. |

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn torch jupyter
jupyter notebook
```

Open a notebook and run all cells from top to bottom. Both notebooks were executed and include their outputs.

## Summary of results

- **ML:** Logistic Regression gave the best validation F1 (0.340) and recall (0.784), while Random Forest had higher accuracy (0.855) but lower F1 (0.297). For churn, recall matters because false negatives are missed retention opportunities.
- **ML tuning:** For Random Forest, `max_depth=5` had the best cross-validated F1 (0.281) and recall (0.503); deeper trees raised accuracy but lowered churn detection.
- **DL:** Both learning rates reached 0.972 validation accuracy and 0.950 test accuracy; `lr=0.001` finished with a slightly lower validation loss and a smoother curve.
