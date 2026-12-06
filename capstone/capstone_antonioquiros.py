"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Antonio Quiros
Date:   December 6, 2026

Business Questions:
  1. How does the default rate change as credit scores fall?
  2. Which industries make the bank money, and which lose it?
  3. Do riskier borrowers pay enough extra interest to cover the losses?

AI Disclosure: Used Claude to understand pandas; I wrote the analysis and checked all numbers.
"""

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# Data quality issues observed (M13 comment block):
#  - Column names have spaces/capitals
#  - application_date: mixed formats (01/10/2025, "March 29 2025"), junk (TBD, pending, 00/00/0000, 2025-13-01), blanks
#  - loan_amount and profit stored as text with $ and commas; losses written "-$84,596.43"
#  - industry: case/space variants plus misspellings (Resturants, constrction)
#  - blanks: region (text) and credit_score (number)
#  - duplicate rows
#  - impossible value: employees = 9999 (placeholder)

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicates
# Reason: a repeated row is the same loan entered twice, which would double-count dollars
df = df.drop_duplicates()

# Parse application_date: try each format seen in the file; junk becomes NaT
# Reason: dates feed the time analysis; unparseable ones are kept as NaT, NOT dropped,
# because the loan's amount/status/profit are still valid for non-time questions
def parse_date(s):
    s = str(s).strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%B %d %Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            pass
    return pd.NaT
df["application_date"] = df["application_date"].apply(parse_date)

# Money text -> float (negatives like "-$84,596.43" survive because only $ and , are stripped)
# Reason: cannot sum or average text
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)

# Negative profit is NOT an error: it is real money lost on defaults. KEEP it.
# Reason: removing losses would hide the exact risk this analysis is about

# Industry typos: case/spaces first, then fix misspellings seen in value_counts()
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})
print(df["industry"].value_counts())

# Region blanks -> "Unknown"
# Reason: ~2.5% blank; keeping the loans preserves dollar totals
df["region"] = df["region"].fillna("Unknown")

# Impossible values: employees = 9999 is a placeholder
# Reason: set to NaN rather than drop the row; the loan itself is real
df.loc[df["employees"] == 9999, "employees"] = pd.NA

# credit_score blanks: do NOT fill with the median
# Reason: Q1 and Q3 are about credit score; inventing scores would blur the pattern.
# Those rows are excluded only from score-based analysis (below)
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["defaulted"] = (df["loan_status"] == "Default").astype(int)
bins = [0, 599, 649, 699, 749, 900]
labels = ["<600", "600-649", "650-699", "700-749", "750+"]
df["score_band"] = pd.cut(df["credit_score"], bins=bins, labels=labels)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nStatus counts:")
print(df["loan_status"].value_counts())
print("Overall default rate: %.1f%%" % (df["defaulted"].mean() * 100))
print("Total portfolio profit: $%.0f" % df["profit"].sum())

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# How does the default rate change as credit scores fall?
q1 = df.dropna(subset=["credit_score"]).groupby("score_band", observed=True)["defaulted"].mean() * 100
print("\nDefault rate by score band (%):\n", q1.round(1))

plt.figure(figsize=(8, 5))
plt.bar(q1.index.astype(str), q1.values, color="steelblue")
plt.title("Default Rate by Credit Score Band")
plt.xlabel("Owner Credit Score")
plt.ylabel("Default Rate (% of loans)")
plt.tight_layout()
plt.savefig("charts/q1_default_by_score.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: see printed numbers; state lowest vs highest band and the multiple (e.g., "<600 defaulted at X% vs Y% for 750+").

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which industries make the bank money, and which lose it?
q2 = df.groupby("industry")["profit"].sum().sort_values()
print("\nTotal profit by industry ($):\n", q2.round(0))

plt.figure(figsize=(9, 5))
colors = ["firebrick" if v < 0 else "seagreen" for v in q2.values]
plt.barh(q2.index, q2.values / 1000, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Total Profit by Industry")
plt.xlabel("Total Profit ($ thousands; negative = net loss)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q2_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: state the best and worst industry in dollars.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do riskier borrowers pay enough extra interest to cover the losses?
q3 = df.dropna(subset=["credit_score"]).groupby("score_band", observed=True).agg(
    avg_rate=("interest_rate", "mean"),
    default_rate=("defaulted", lambda s: s.mean() * 100),
    total_profit=("profit", "sum"),
    avg_profit_per_loan=("profit", "mean"),
)
print("\nRisk vs return by score band:\n", q3.round(2))

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(q3.index.astype(str), q3["avg_profit_per_loan"], color=["firebrick" if v < 0 else "seagreen" for v in q3["avg_profit_per_loan"]])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Average Profit per Loan by Credit Score Band")
ax.set_xlabel("Owner Credit Score")
ax.set_ylabel("Average Profit per Loan ($)")
plt.tight_layout()
plt.savefig("charts/q3_profit_per_loan_by_score.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: compare avg interest rate and avg profit per loan for the lowest vs highest band.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
