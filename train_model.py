"""
train_model.py
----------------
Trains classification models to predict customer churn.

Steps:
1. load + clean + encode data (preprocess.py)
2. split into train/test
3. scale numeric features (helps Logistic Regression converge better)
4. train Logistic Regression and Random Forest, compare them
5. pick the better model based on ROC-AUC (better than plain accuracy here
   since the classes are imbalanced - only ~26% of customers actually churn)
6. save confusion matrix + feature importance plots
7. save model, scaler and column list using pickle
"""

import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)

from preprocess import load_and_prepare

print("Loading and preparing data...")
df = load_and_prepare()

X = df.drop('Churn', axis=1)
y = df['Churn']

# numeric columns that need scaling (rest are already 0/1 from encoding)
NUMERIC_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)

    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")

    return {'model': model, 'preds': preds, 'proba': proba, 'auc': auc, 'name': name}


print("\nTraining Logistic Regression...")
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)
lr_result = evaluate("Logistic Regression", log_reg, X_test, y_test)

print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
rf_result = evaluate("Random Forest", rf, X_test, y_test)

# pick the better model based on ROC-AUC
best = rf_result if rf_result['auc'] >= lr_result['auc'] else lr_result
print(f"\nBest model: {best['name']} (ROC-AUC: {best['auc']:.4f})")

print("\nClassification Report (best model):")
print(classification_report(y_test, best['preds']))

# ---- confusion matrix ----
cm = confusion_matrix(y_test, best['preds'])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f'Confusion Matrix - {best["name"]}')
plt.tight_layout()
plt.savefig('screenshots/confusion_matrix.png')
plt.close()

# ---- feature importance (for business insights - which factors drive churn) ----
# Random Forest gives feature_importances_, Logistic Regression gives coefficients.
# Either way we want to know which features matter most, regardless of which
# model ended up being "best" by ROC-AUC.
if best['name'] == 'Random Forest':
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    chart_title = 'Top 10 Features Driving Churn (Random Forest importance)'
else:
    # use absolute coefficient value - bigger magnitude = bigger effect on churn
    importances = pd.Series(log_reg.coef_[0], index=X.columns).abs()
    chart_title = 'Top 10 Features Driving Churn (Logistic Regression |coefficient|)'

top_features = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(7, 5))
top_features.plot(kind='barh', color='#4C72B0')
plt.gca().invert_yaxis()
plt.title(chart_title)
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('screenshots/feature_importance.png')
plt.close()
print("\nTop 5 features driving churn:")
print(top_features.head(5).round(4))

print("\nSaved confusion matrix (and feature importance if applicable) to screenshots/")

# ---- save everything needed for prediction later ----
with open('model/churn_model.pkl', 'wb') as f:
    pickle.dump(best['model'], f)

with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('model/feature_columns.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("\nModel, scaler and feature columns saved in model/ folder")
print("Done! Run predict.py or app.py to test it.")
