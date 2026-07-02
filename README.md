# Bank Telemarketing Classifier Comparison

*Can we predict which bank customers will say yes to a term deposit — before we even pick up the phone?*

---

## The Problem

Every year, banks spend enormous time and money calling customers to sell financial products. Most of those calls go nowhere. This project tackles a real dataset from a Portuguese bank's telemarketing campaigns and asks a simple question: **can machine learning help us focus on the right people?**

If we can rank customers by their likelihood of subscribing to a term deposit, the bank can work smarter — fewer calls, better conversion, and a more respectful experience for customers who would have said no anyway.

---

## What I Built

I trained and compared four classic classification algorithms on 41,000+ real customer records:

- **K-Nearest Neighbors (KNN)**
- **Logistic Regression**
- **Decision Tree**
- **Support Vector Machine (SVM)**

The goal wasn't just to find the "best" model by a single number — it was to understand the trade-offs between performance, speed, and real-world usefulness.

---

## The Data

- **Source:** [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)
- **41,188 customers** across multiple campaigns
- **20 features** — age, job, education, contact type, economic indicators, and more
- **Target:** Did the customer subscribe? (`yes` / `no`)
- **The catch:** Only 11% said yes — a classic imbalanced classification problem

Because accuracy is misleading on imbalanced data (a model that always predicts "no" gets 89% accuracy but is completely useless), I used **ROC-AUC** as the primary metric throughout.

---

## Results

| Model | CV ROC-AUC | Test ROC-AUC | Training Time |
|---|---|---|---|
| K-Nearest Neighbors | ~0.77 | ~0.76 | Moderate |
| Logistic Regression | ~0.79 | ~0.79 | Fast |
| Decision Tree | ~0.76 | ~0.75 | Fast |
| SVM | ~0.80 | ~0.80 | Slow |

SVM edged out the others in raw AUC, but Logistic Regression came very close — and it trains in a fraction of the time with coefficients you can actually explain to a business stakeholder.

---

## What the Data Revealed

A few findings stood out:

1. **Past behaviour predicts future behaviour.** Customers who subscribed in a previous campaign (`poutcome = success`) were by far the most likely to say yes again.
2. **Timing is everything.** Calls in March, September, October, and December had noticeably higher conversion rates — worth factoring into campaign scheduling.
3. **Phone type matters.** Cellular contact significantly outperformed landline contact.
4. **Don't over-call.** Subscription rates dropped sharply after 3+ contacts in the same campaign. More calls ≠ more conversions.
5. **The economy plays a role.** Lower Euribor rates correlated with higher term-deposit interest — customers are more receptive when returns look attractive.

---

## Recommendations

- **Deploy Logistic Regression** as the first production model — strong performance, fast, and explainable.
- **Use `class_weight='balanced'`** to improve recall on the minority class without resampling.
- **Don't default to 0.5 threshold** — tune the decision threshold based on the actual cost of a missed sale vs. a wasted call.
- **Try ensemble models next** — Random Forest and XGBoost are the natural next step and could push AUC above 0.85.
- **Retrain quarterly** — economic features like the Euribor rate drift over time, so the model should too.

---

## Files

```
bank-telemarketing-classifier-comparison/
├── README.md
├── assignment_17_1.ipynb      ← main analysis notebook
└── data/
    └── bank-additional-full.csv
```

**Notebook:** [`assignment_17_1.ipynb`](assignment_17_1.ipynb)
