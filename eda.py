"""
eda.py
-------
Exploratory Data Analysis + business insights.

This is where I look at the data before jumping into modeling - checking
overall churn rate, and which customer segments churn the most. These
insights are just as important as the model itself for a business
audience (that's the whole point of the "business analysis" part of
this project).

Run this to print insights to the console and save a few charts to
screenshots/
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import clean_data

sns.set_style('whitegrid')

df = pd.read_csv('dataset/Telco-Customer-Churn.csv')
df = clean_data(df)

print("=" * 50)
print("BASIC INFO")
print("=" * 50)
print(f"Total customers: {len(df)}")

churn_rate = (df['Churn'] == 'Yes').mean() * 100
print(f"Overall churn rate: {churn_rate:.2f}%")

# ---- revenue at risk ----
monthly_revenue_lost = df.loc[df['Churn'] == 'Yes', 'MonthlyCharges'].sum()
total_monthly_revenue = df['MonthlyCharges'].sum()
print(f"\nMonthly revenue from churned customers: ${monthly_revenue_lost:,.2f}")
print(f"This is {monthly_revenue_lost / total_monthly_revenue * 100:.2f}% of total monthly revenue")

# ---- churn by contract type ----
print("\n" + "=" * 50)
print("CHURN RATE BY CONTRACT TYPE")
print("=" * 50)
contract_churn = df.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
print(contract_churn.round(2))

# ---- churn by tenure ----
print("\n" + "=" * 50)
print("CHURN RATE BY TENURE GROUP")
print("=" * 50)
df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72],
                             labels=['0-12 months', '13-24 months', '25-48 months', '49-72 months'])
tenure_churn = df.groupby('tenure_group', observed=True)['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
print(tenure_churn.round(2))

# ---- churn by internet service ----
print("\n" + "=" * 50)
print("CHURN RATE BY INTERNET SERVICE")
print("=" * 50)
internet_churn = df.groupby('InternetService')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
print(internet_churn.round(2))

# ---- charts ----

# 1. overall churn distribution
plt.figure(figsize=(5, 5))
df['Churn'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#4C72B0', '#DD8452'],
                                     labels=['No Churn', 'Churn'])
plt.title('Customer Churn Distribution')
plt.ylabel('')
plt.tight_layout()
plt.savefig('screenshots/churn_distribution.png')
plt.close()

# 2. churn rate by contract type
plt.figure(figsize=(6, 4))
contract_churn.plot(kind='bar', color='#C44E52')
plt.title('Churn Rate by Contract Type')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('screenshots/churn_by_contract.png')
plt.close()

# 3. churn rate by tenure group
plt.figure(figsize=(6, 4))
tenure_churn.plot(kind='bar', color='#55A868')
plt.title('Churn Rate by Tenure Group')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('screenshots/churn_by_tenure.png')
plt.close()

print("\nSaved charts to screenshots/ folder")

print("\n" + "=" * 50)
print("KEY BUSINESS INSIGHTS")
print("=" * 50)
print("""
1. Month-to-month contract customers churn the most - the company should
   push more customers towards 1-year/2-year contracts, maybe with a discount.
2. Customers in their first 12 months churn a lot more than long-term
   customers - retention efforts should focus on new customers.
3. Fiber optic internet customers seem to churn more than DSL customers -
   worth checking if this is a pricing or service quality issue.
""")
