# 3MTT-Airline-Satisfaction-Decision-Tree

## Project Overview

This project builds an interpretable, hyperparameter-optimized **Decision Tree Classifier** to predict airline passenger satisfaction using the `Invistico_Airline.csv` dataset (129,880 records, 22 features). The model is tuned via `GridSearchCV` with 5-fold cross-validation to minimize overfitting, and its performance is benchmarked against a Logistic Regression baseline.

The analysis identifies **Inflight Entertainment** as the single most powerful driver of satisfaction (feature importance = 0.434), followed by **Seat Comfort** (0.192) and **Ease of Online Booking** (0.070), providing clear investment priorities for airline management.

---

## Dataset Description

| Attribute | Detail |
|---|---|
| **Source** | `Invistico_Airline.csv` |
| **Records** | 129,880 |
| **Features** | 22 (18 ordinal service ratings, 2 delay metrics, 1 age, 1 flight distance) |
| **Target** | `satisfaction` (binary: satisfied / dissatisfied) |
| **Missing Values** | 393 in `Arrival Delay in Minutes` (imputed with median) |
| **Categorical Features** | `Customer Type`, `Type of Travel`, `Class` (LabelEncoder) |

### Feature Encoding Mappings

| Feature | Encoding |
|---|---|
| `Customer Type` | Loyal Customer = 1, Disloyal Customer = 0 |
| `Type of Travel` | Business travel = 0, Personal Travel = 1 |
| `Class` | Business = 2, Eco = 0, Eco Plus = 1 |
| `satisfaction` | satisfied = 1, dissatisfied = 0 |

---

## Environment Setup

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
```

**Python Version:** 3.12+  
**Key Dependencies:** scikit-learn (DecisionTreeClassifier, GridSearchCV), seaborn, matplotlib

---

## Best Hyperparameters (GridSearchCV)

The optimal configuration was found through an exhaustive grid search over 80 combinations with 5-fold CV, scoring on F1 for the satisfied class:

| Hyperparameter | Optimal Value | Purpose |
|---|---|---|
| `max_depth` | 20 | Limits tree depth to prevent overfitting while allowing sufficient complexity |
| `min_samples_split` | 20 | Requires at least 20 samples to create a split, filtering noisy subdivisions |
| `min_samples_leaf` | 2 | Ensures each leaf contains at least 2 samples for stable predictions |

**Best Cross-Validated F1-score:** 0.9453

---

## Top Feature Importance Rankings

| Rank | Feature | Importance |
|---|---|---|
| 1 | Inflight entertainment | 0.4342 |
| 2 | Seat comfort | 0.1916 |
| 3 | Ease of Online booking | 0.0695 |
| 4 | Customer Type | 0.0481 |
| 5 | Gate location | 0.0287 |
| 6 | Type of Travel | 0.0249 |
| 7 | Class | 0.0238 |
| 8 | Departure/Arrival time convenient | 0.0201 |
| 9 | Online support | 0.0177 |
| 10 | Age | 0.0166 |

> **Inflight Entertainment alone accounts for 43.4% of all splitting decisions**, making it the dominant predictive factor by a wide margin.

---

## Final Performance Metrics

| Metric | Score |
|---|---|
| **Accuracy** | 0.9402 |
| **F1-score (Satisfied)** | 0.9448 |
| **F1-score (Macro)** | 0.9398 |
| **Precision (Satisfied)** | 0.9554 |
| **Recall (Satisfied)** | 0.9345 |
| **Tree Depth** | 20 |
| **Tree Leaves** | 1,832 |

### Confusion Matrix (Test Set: 25,976 samples)

|  | Predicted Dissatisfied | Predicted Satisfied |
|---|---|---|
| **Actual Dissatisfied** | 11,137 (TN) | 622 (FP) |
| **Actual Satisfied** | 931 (FN) | 13,286 (TP) |

---

## Project Files

```
3MTT-Airline-Satisfaction-Decision-Tree/
├── decision_tree_airline.ipynb   # Complete analysis notebook
├── README.md                     # This file
├── dt_confusion_matrix.png       # Confusion matrix heatmap
├── decision_tree_pathway.png     # Decision tree visualization (top 4 levels)
├── feature_importances.png       # Feature importance bar chart
└── Invistico_Airline.csv         # Source dataset
```

---

## Key Business Insights

1. **Inflight Entertainment is the #1 Investment Priority** — With 43.4% feature importance, upgrading entertainment systems will yield the largest satisfaction improvement per dollar spent. The decision tree reveals a critical threshold: passengers rating entertainment ≤ 3.5 are overwhelmingly dissatisfied.

2. **Seat Comfort is the Physical Baseline** — At 19.2% importance, comfort cannot be neglected. Even world-class entertainment cannot compensate for uncomfortable seating.

3. **Digital Touchpoints Matter** — Ease of Online Booking (7.0%) and Online Support (1.8%) account for ~9% of the model's decisions, indicating that the passenger experience begins well before boarding.

4. **Loyalty Compounds Satisfaction** — Customer Type (4.8%) confirms that loyal customers have a higher satisfaction baseline, validating investment in loyalty programs.

5. **Decision Tree vs. Logistic Regression** — The tree captures non-linear threshold effects (e.g., entertainment must exceed 3.5 to matter) and feature interactions (e.g., low entertainment + low comfort = near-certain dissatisfaction) that Logistic Regression fundamentally cannot model, making the tree more operationally actionable for management decision-making.

---

## Methodology

1. **Data Ingestion & Cleaning:** Loaded 129,880 records; imputed 393 missing `Arrival Delay in Minutes` with median; label-encoded 3 categorical features.
2. **Train/Test Split:** 80/20 stratified split (`random_state=42`): 103,904 train / 25,976 test.
3. **Hyperparameter Tuning:** `GridSearchCV` with 5-fold CV over 80 parameter combinations, scoring on F1 (satisfied class).
4. **Final Model:** Fitted `DecisionTreeClassifier(max_depth=20, min_samples_leaf=2, min_samples_split=20, random_state=42)`.
5. **Evaluation:** Confusion matrix, F1-score, precision, recall, classification report on held-out test set.
6. **Baseline Comparison:** Logistic Regression with `StandardScaler` preprocessing for interpretability vs. actionability trade-off analysis.

---

*3MTT Data Science & AI Program – Decision Tree Classification Project*
