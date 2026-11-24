# What Drives Used Car Prices?

A CRISP-DM regression project for a used-car dealership, using the provided Kaggle used-car listing subset.

## Notebook

[Open the complete Jupyter notebook](used_car_price_analysis.ipynb)

## Summary of findings

- The source dataset has **426,880 listings and 18 columns**. Removing duplicate listing IDs and restricting the analysis to asking prices **$1,000–$100,000**, model years **1990–2022**, and odometer readings **0–400,000 miles** leaves **364,039 listings (85.3%)**.
- In the cleaned data, the median asking price is **$15,995**. Newer model years correlate positively with price (**r ≈ +0.59**), whereas mileage correlates negatively (**r ≈ −0.55**).
- Pickups (**$28,657**) and trucks (**$26,950**) have higher **unadjusted** median asking prices than SUVs (**$14,999**) and sedans (**$11,600**). This does **not** establish profit margins or causal premiums.
- A **15,000-row random modeling sample** was split into **12,000 training** and **3,000 test** observations. The tuning stage used **3-fold cross-validation** and hyperparameter grid search.

### Model comparison on held-out test listings

Three regression models were compared using the same training and holdout split. Linear Regression provides the benchmark, Ridge adds L2 regularization, and the Decision Tree captures nonlinear patterns.

| Model | 3-fold CV MAE (USD) | Test MAE (USD) | Test R² |
|---|---:|---:|---:|
| Linear regression | $5,657 | $5,717 | 0.676 |
| Ridge regression | $5,655 | $5,716 | 0.676 |
| **Decision tree** | **$5,338** | **$5,299** | **0.685** |

**MAE** is the primary metric because it expresses the average absolute pricing discrepancy directly in dollars, which is understandable to nontechnical dealership staff. The decision tree was selected using the lowest training cross-validation MAE; its holdout MAE was approximately **7.3% lower than Linear Regression**. Its average prediction error remains sizable for individual acquisitions. The notebook includes model coefficient interpretation, permutation importance, and diagnostic plots.

## Recommendations to the dealership

1. **Benchmark price against comparable vehicles** using year, mileage, make, body type, and title status rather than a single broad markup.
2. **Evaluate trucks and pickups selectively.** Higher asking prices do not prove better margins or faster sales. Require acquisition costs, reconditioning costs, and days-to-sell before buying more of these vehicle types.
3. **Verify title and actual condition.** Damaged/unclear title history and inconsistent condition labels warrant physical inspections and documentation.
4. **Use estimated listing price as a review signal, not an automatic purchase offer.** Investigate unusually high or low asking prices with local comparables.

## Important limitations and next steps

Listings record **asking prices, not sale prices or consumer willingness to pay**. Observed associations are not causal. The modeling stage uses a sample for faster processing and a random test split; it is not a true out-of-time deployment evaluation. Cleaning thresholds deliberately exclude unusual low- and high-priced inventory. Add transaction prices, costs, vehicle trim, accident history, listing dates, and days on lot; validate across later time periods and dealership markets before operational use.

## Project layout

```text
used_car_price_analysis/
├── README.md
├── used_car_price_analysis.ipynb
└── data/
    └── vehicles.csv
```

## Reproduction

Run from the project directory with Python 3.10+ and the following packages installed: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`, `nbformat`.

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter nbformat
jupyter notebook used_car_price_analysis.ipynb
```

The notebook has been executed successfully in the preparation environment; output figures and model results are saved in the notebook. If using an older scikit-learn release (before 1.2), change `OneHotEncoder(sparse_output=True)` to `OneHotEncoder(sparse=True)`.
