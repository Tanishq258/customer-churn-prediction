"""
preprocess.py
--------------
Functions to clean and encode the Telco Customer Churn dataset.

Steps:
1. drop customerID (just an ID, no predictive value)
2. fix TotalCharges - it's stored as text and has 11 blank values
   (turns out these are all new customers with tenure = 0, so it makes
   sense to just fill those with 0)
3. map simple Yes/No columns to 1/0
4. one-hot encode the multi-category columns (Contract, InternetService, etc.)
5. map target column Churn -> 1/0
"""

import pandas as pd

# columns that are just Yes/No (easy to map directly instead of one-hot encoding)
BINARY_COLS = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']

# columns with more than 2 categories - need one-hot encoding
MULTI_CATEGORY_COLS = [
    'gender', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaymentMethod'
]

# All possible values for each multi-category column, taken from the
# original dataset. IMPORTANT: we have to fix these explicitly, because if
# we one-hot encode a dataframe with only 1 row (like a single new customer
# for prediction), pandas only sees ONE value per column and can't create
# the other dummy columns - it would look like the customer defaults to
# every other category. Explicitly setting the categories avoids that bug.
KNOWN_CATEGORIES = {
    'gender': ['Female', 'Male'],
    'MultipleLines': ['No', 'No phone service', 'Yes'],
    'InternetService': ['DSL', 'Fiber optic', 'No'],
    'OnlineSecurity': ['No', 'No internet service', 'Yes'],
    'OnlineBackup': ['No', 'No internet service', 'Yes'],
    'DeviceProtection': ['No', 'No internet service', 'Yes'],
    'TechSupport': ['No', 'No internet service', 'Yes'],
    'StreamingTV': ['No', 'No internet service', 'Yes'],
    'StreamingMovies': ['No', 'No internet service', 'Yes'],
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'PaymentMethod': ['Bank transfer (automatic)', 'Credit card (automatic)',
                       'Electronic check', 'Mailed check'],
}


def clean_data(df):
    df = df.copy()

    # drop ID column, not useful for prediction
    df.drop('customerID', axis=1, inplace=True)

    # TotalCharges has some blank strings for brand new customers (tenure=0)
    # convert to numeric, blanks become NaN, then fill with 0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    return df


def encode_features(df):
    df = df.copy()

    # simple Yes/No -> 1/0
    for col in BINARY_COLS:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

    # fix the categories for each column before one-hot encoding, so we always
    # get the same dummy columns whether we're encoding the full dataset or
    # just a single new customer for prediction
    for col, categories in KNOWN_CATEGORIES.items():
        df[col] = pd.Categorical(df[col], categories=categories)

    # one-hot encode multi-category columns
    df = pd.get_dummies(df, columns=MULTI_CATEGORY_COLS, drop_first=True)

    # target column: Yes/No -> 1/0
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    return df


def load_and_prepare(path='dataset/Telco-Customer-Churn.csv'):
    df = pd.read_csv(path)
    df = clean_data(df)
    df = encode_features(df)
    return df


if __name__ == "__main__":
    df = load_and_prepare()
    print(df.shape)
    print(df.head())
