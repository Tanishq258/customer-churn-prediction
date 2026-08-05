# Customer Churn Prediction 📉

This is my mini project on predicting customer churn for a telecom company using Machine Learning. The goal isn't just to predict whether a customer will leave, but also to understand **why** they leave, so the business can actually do something about it.

## Business Problem

Losing customers is expensive - it costs a lot more to acquire a new customer than to keep an existing one. If a company can predict which customers are about to churn, they can proactively offer discounts, better plans, or support to retain them.

So this project has two parts:
1. **Business analysis** - understanding churn patterns in the data
2. **Classification model** - predicting churn for new customers

## Dataset

I used the **IBM Telco Customer Churn dataset** (a very commonly used dataset for this problem). It has **7,043 customers** and **21 columns** - demographics (gender, senior citizen, etc.), account info (tenure, contract type, payment method), services subscribed (internet, phone, streaming, etc.) and whether they churned or not.

## Tech Stack

- Python
- Pandas - data cleaning and analysis
- Matplotlib / Seaborn - visualizations
- Scikit-learn - Logistic Regression, Random Forest, model evaluation
- Streamlit - interactive demo app

This is a **classic Machine Learning project** (no deep learning), which actually makes sense here since interpretability matters a lot for a business use case like this - you want to be able to explain *why* the model predicts churn, not just get a black-box answer.

## Business Insights (from EDA)

Before building any model, I looked at churn patterns in the data:

- **Overall churn rate: 26.54%** - about 1 in 4 customers churn
- **Revenue at risk**: churned customers account for **~30.5% of monthly revenue** ($139,130 out of $456,116) - way higher than their 26.5% share of customers, meaning higher-paying customers churn more
- **Contract type matters a LOT**:
  - Month-to-month: 42.71% churn
  - One year: 11.27% churn
  - Two year: 2.83% churn
- **New customers churn the most** - customers in their first 12 months churn at 47.68%, vs just 9.51% for customers who've stayed 4+ years
- **Fiber optic internet customers churn more** (41.89%) than DSL customers (18.96%) - possibly a pricing or service quality issue

![churn by contract](screenshots/churn_by_contract.png)
![churn by tenure](screenshots/churn_by_tenure.png)

### What the business should do about this
- Push month-to-month customers toward 1-year/2-year contracts (maybe with a discount) since long contracts clearly reduce churn
- Focus retention efforts on new customers in their first year, that's where the biggest drop-off happens
- Investigate why fiber optic customers are unhappy - could be pricing, could be reliability

## Model

I trained and compared two classifiers:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 80.6% | 65.9% | 55.9% | 60.5% | **0.8422** |
| Random Forest | 80.7% | 67.2% | 53.2% | 59.4% | 0.8412 |

I picked **ROC-AUC** as the main metric to compare models (not just accuracy), because the classes are imbalanced - only ~26% of customers actually churn, so a model could get 74% accuracy by just predicting "no churn" for everyone and still be useless.

**Logistic Regression** ended up winning (barely) on ROC-AUC, so that's the model saved and used in `predict.py`/`app.py`. It also has a nice side benefit: the coefficients directly tell you which features increase or decrease churn risk, which fits well with the "business analysis" side of things.

Confusion matrix:

![confusion matrix](screenshots/confusion_matrix.png)

### Which features matter most for predicting churn

![feature importance](screenshots/feature_importance.png)

This lines up with what I found in the EDA - contract length and tenure are by far the strongest predictors, followed by internet service type.

## Folder Structure

```
customer-churn-prediction/
├── dataset/
│   └── Telco-Customer-Churn.csv    # IBM Telco churn dataset (7043 rows)
├── model/
│   ├── churn_model.pkl             # saved trained model
│   ├── scaler.pkl                  # saved StandardScaler
│   └── feature_columns.pkl         # saved column order (for encoding new data consistently)
├── screenshots/                    # EDA charts + model evaluation charts
├── preprocess.py                   # data cleaning + encoding functions
├── eda.py                          # exploratory data analysis + business insights
├── train_model.py                  # trains, evaluates and saves the model
├── predict.py                      # CLI to predict churn for a new customer
├── app.py                          # streamlit web demo
├── requirements.txt
└── README.md
```

## How to run this project

1. Clone/download this repo and go inside the folder
2. Install the requirements:
```
pip install -r requirements.txt
```
3. (Optional) run the EDA script to see the business insights and regenerate the charts:
```
python eda.py
```
4. Train the model:
```
python train_model.py
```
5. Try it out from the terminal (it'll ask you questions about a customer):
```
python predict.py
```
   OR run the web app:
```
streamlit run app.py
```

## A data cleaning gotcha I ran into

The `TotalCharges` column looks numeric but is actually stored as text, and has 11 blank values. Turns out all 11 of those are brand new customers with `tenure = 0` (they haven't been billed a full cycle yet), so I just filled those with 0 instead of dropping the rows.

Also — a subtle bug I hit while building `predict.py`: one-hot encoding a single customer row (like when predicting on new data) doesn't work the same as encoding the full dataset, because pandas only creates dummy columns for categories it actually sees in the data. With just 1 row, most category columns only have 1 possible value, so `pd.get_dummies()` silently drops columns it should have created — the prediction would then look like it defaulted to a different category than what was entered. Fixed it by explicitly locking in all possible category values (via `pd.Categorical`) before one-hot encoding, so it always produces the full, consistent set of columns whether it's 1 row or 7,043.

## What I learned making this

- How to do EDA with a business lens, not just plotting things for the sake of it
- Why ROC-AUC is a better metric than accuracy for imbalanced classification problems
- How to properly one-hot encode categorical data, and a real bug I hit doing it for single-row predictions
- Comparing multiple models properly instead of just picking one
- How to translate model output (feature importance/coefficients) into actual business recommendations, not just "here's the accuracy"

## Future improvements

- Try other models like XGBoost or Gradient Boosting to see if they beat Logistic Regression
- Handle class imbalance better with SMOTE or class weighting - might improve recall (currently the model misses ~44% of actual churners)
- Do a proper cost-benefit analysis (e.g. cost of a retention offer vs. cost of losing a customer) to decide the best probability threshold, instead of the default 50%
- Add SHAP values for individual prediction explanations, not just overall feature importance
- Deploy the Streamlit app so it's live instead of just running locally

---
Made as a BTech mini project 🙂
