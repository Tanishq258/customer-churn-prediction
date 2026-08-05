"""
predict.py
-----------
CLI to predict churn for a new/hypothetical customer.

Usage:
    python predict.py

It will ask you a series of questions about the customer and then tell you
whether they are likely to churn, along with a probability.
"""

import pickle
import pandas as pd
from preprocess import clean_data, encode_features

# load saved model, scaler and the exact column order used during training
with open('model/churn_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('model/feature_columns.pkl', 'rb') as f:
    feature_columns = pickle.load(f)

NUMERIC_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']


def predict_churn(customer_dict):
    """
    customer_dict should have the same raw fields as the original dataset
    (minus customerID and Churn). See app.py or the questions below for
    an example of the expected keys.
    """
    df = pd.DataFrame([customer_dict])

    # reuse the exact same cleaning + encoding used for training
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df = encode_features(df)

    # make sure the columns match what the model was trained on
    # (one-hot encoding a single row can create/miss columns vs training data)
    df = df.reindex(columns=feature_columns, fill_value=0)

    df[NUMERIC_COLS] = scaler.transform(df[NUMERIC_COLS])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]  # probability of churn (class 1)

    return prediction, probability


def ask(question, options=None):
    while True:
        answer = input(question).strip()
        if options and answer not in options:
            print(f"Please enter one of: {', '.join(options)}")
            continue
        return answer


if __name__ == "__main__":
    print("=== Customer Churn Prediction ===")
    print("Enter the customer's details:\n")

    customer = {
        'gender': ask("Gender (Male/Female): ", ['Male', 'Female']),
        'SeniorCitizen': int(ask("Senior citizen? (1 = yes, 0 = no): ", ['0', '1'])),
        'Partner': ask("Has partner? (Yes/No): ", ['Yes', 'No']),
        'Dependents': ask("Has dependents? (Yes/No): ", ['Yes', 'No']),
        'tenure': int(ask("Tenure in months (e.g. 12): ")),
        'PhoneService': ask("Has phone service? (Yes/No): ", ['Yes', 'No']),
        'MultipleLines': ask("Multiple lines? (Yes/No/No phone service): ",
                              ['Yes', 'No', 'No phone service']),
        'InternetService': ask("Internet service (DSL/Fiber optic/No): ",
                                ['DSL', 'Fiber optic', 'No']),
        'OnlineSecurity': ask("Online security? (Yes/No/No internet service): ",
                               ['Yes', 'No', 'No internet service']),
        'OnlineBackup': ask("Online backup? (Yes/No/No internet service): ",
                             ['Yes', 'No', 'No internet service']),
        'DeviceProtection': ask("Device protection? (Yes/No/No internet service): ",
                                 ['Yes', 'No', 'No internet service']),
        'TechSupport': ask("Tech support? (Yes/No/No internet service): ",
                            ['Yes', 'No', 'No internet service']),
        'StreamingTV': ask("Streaming TV? (Yes/No/No internet service): ",
                            ['Yes', 'No', 'No internet service']),
        'StreamingMovies': ask("Streaming movies? (Yes/No/No internet service): ",
                                ['Yes', 'No', 'No internet service']),
        'Contract': ask("Contract type (Month-to-month/One year/Two year): ",
                         ['Month-to-month', 'One year', 'Two year']),
        'PaperlessBilling': ask("Paperless billing? (Yes/No): ", ['Yes', 'No']),
        'PaymentMethod': ask(
            "Payment method (Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic)): ",
            ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']),
        'MonthlyCharges': float(ask("Monthly charges (e.g. 70.5): ")),
        'TotalCharges': float(ask("Total charges so far (e.g. 850.5): ")),
    }

    pred, prob = predict_churn(customer)

    print("\n" + "=" * 40)
    if pred == 1:
        print(f"Prediction: LIKELY TO CHURN ⚠️")
    else:
        print(f"Prediction: Likely to stay ✅")
    print(f"Churn probability: {prob * 100:.2f}%")
    print("=" * 40)
