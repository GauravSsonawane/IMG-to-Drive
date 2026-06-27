"""One-shot script: send the Q1 PD answer to Telegram."""
import asyncio
from telegram_bot import send_message

ANSWER_PART1 = """== Q1: Logistic Regression for PD ==

Given a dataframe of historical default data, fit a logistic regression model to predict PD (Probability of Default).

📌 Feature Engineering to Consider:

1️⃣ Financial Ratios
• Debt-to-Income (DTI) ratio
• Loan-to-Value (LTV) ratio
• Credit utilization rate
• Log-transform skewed features (log(income), log(loan_amount))

2️⃣ Credit History Features
• Number of past defaults / delinquencies
• Average days past due (DPD)
• Time since last delinquency
• Number of credit inquiries (last 6/12 months)

3️⃣ Behavioral / Temporal
• Account age / tenure
• Payment consistency (std dev of payments)
• Trend features (is DTI increasing?)

4️⃣ Categorical Encoding
• WoE (Weight of Evidence) encoding — industry standard for credit scoring
• One-hot or target encode: employment type, loan purpose

5️⃣ Interaction Features
• DTI × credit_score
• LTV × employment_tenure

6️⃣ Binning
• Bin continuous variables (age, income) — helps logistic regression capture non-linear effects"""

ANSWER_PART2 = """📝 Python Code — Logistic Regression for PD:

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report

# Feature Engineering
df['dti'] = df['total_debt'] / df['annual_income']
df['ltv'] = df['loan_amount'] / df['collateral_value']
df['log_income'] = np.log1p(df['annual_income'])
df['credit_util'] = df['credit_used'] / df['credit_limit']
df['dti_x_score'] = df['dti'] * df['credit_score']

features = ['dti', 'ltv', 'log_income', 'credit_util',
            'credit_score', 'num_delinquencies',
            'account_age_months', 'dti_x_score']

X = df[features].fillna(0)
y = df['default']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

model = LogisticRegression(
    penalty='l2', C=1.0,
    class_weight='balanced',
    max_iter=1000, random_state=42)
model.fit(X_train_sc, y_train)

# Predict PD
y_proba = model.predict_proba(X_test_sc)[:, 1]
print(f"AUC-ROC: {roc_auc_score(y_test, y_proba):.4f}")"""

ANSWER_PART3 = """⚡ Key Notes:
• class_weight='balanced' — critical for imbalanced defaults
• WoE encoding — industry standard for credit scorecards (use optbinning library)
• StandardScaler — important for logistic regression
• Evaluate with AUC-ROC and KS statistic, not just accuracy
• Consider VIF (Variance Inflation Factor) to remove multicollinear features"""


async def main():
    print("Sending Q1 answer to Telegram...")
    await send_message(ANSWER_PART1, parse_mode="")
    await asyncio.sleep(0.5)
    await send_message(ANSWER_PART2, parse_mode="")
    await asyncio.sleep(0.5)
    await send_message(ANSWER_PART3, parse_mode="")
    print("[OK] All 3 parts sent!")


if __name__ == "__main__":
    asyncio.run(main())
