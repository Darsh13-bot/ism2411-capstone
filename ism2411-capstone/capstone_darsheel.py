"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Darsheel Panchal
Date:   December 2026

Business Questions:
  1. Which industries have the highest default rate and the biggest losses?
  2. How does credit score relate to default rate?
  3. Which region earns the most profit, and is it consistent across industries?
  4. Do longer loan terms default more often?

AI Disclosure: I Used AI to review my code for bugs and to look up
pandas/matplotlib syntax. I wrote the business questions, analysis, and
findings myself.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("charts", exist_ok=True)

# ── 1. LOAD & INSPECT (M13) ───────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

"""
DATA QUALITY ISSUES (M13):
1. Column names have spaces and capitals ("Loan ID", "Application Date").
2. Application Date is text; 30 blanks, possibly some unparseable formats.
3. Region has 128 missing values (and possibly typos).
4. Credit Score has 91 missing values.
5. Loan Amount is text with "$" and commas.
6. Profit is text with "$"; negatives like "-$84,596.43" appear on Default
   loans, so they represent losses.
7. Industry typos: "Resturants", "constrction", and wrong-case variants.
8. 40 exact duplicate rows.
9. Employees has an impossible placeholder of 9999 (mean about 25).
"""

# ── 2. CLEAN (M14) ────────────────────────────────────────────
# Standardize column names. Reason: spaces/capitals cause bugs.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicates. Reason: a loan entered twice inflates every total.
df = df.drop_duplicates()

# Parse dates; bad formats become NaT, then drop them.
# Reason: time-based questions need a valid application date.
# (format="mixed" requires pandas 2.0 or newer)
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
df = df.dropna(subset=["application_date"])

# Money stored as text: strip "$" and "," and convert to float.
# Reason: can't sum or average text. "-$45.00" becomes "-45.00", so
# negatives survive. They are real losses, so we KEEP them.
for col in ["loan_amount", "profit"]:
    df[col] = (
        df[col].astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

# Fix Industry typos: case/spaces first, then the misspellings.
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Region: clean case/spaces, label blanks "Unknown".
# Reason: dropping 128 rows would throw away valid loans.
df["region"] = df["region"].str.strip().str.title().fillna("Unknown")
REGION_FIX = {}  # fill in after the first run, e.g. {"Tampa Bayy": "Tampa Bay"}
df["region"] = df["region"].replace(REGION_FIX)

# Employees == 9999 is a typed placeholder, not a real business: remove.
df = df[df["employees"] != 9999]

# Credit Score: fill missing with the median (91 rows, minimal impact).
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

print("\nClean shape:", df.shape)
print(df["industry"].value_counts())
print(df["region"].value_counts())

# ── Sanity checks: read these in the output on your first run ──
print("\nLoan status values:\n", df["loan_status"].value_counts())
print("\nCredit score range:", df["credit_score"].min(), "to",
      df["credit_score"].max(), "(valid is roughly 300-850)")
print("Duplicate loan IDs remaining:", df["loan_id"].duplicated().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["is_default"] = (df["loan_status"] == "Default").astype(int)

# right=False makes bins left-inclusive, so 650 lands in "650-699".
# The last edge is 851 so a score of 850 lands in "750+".
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 600, 650, 700, 750, 851],
    labels=["<600", "600-649", "650-699", "700-749", "750+"],
    right=False,
)

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTotal profit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))
print("\nOverall default rate: {:.1%}".format(df["is_default"].mean()))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: Which industries have the highest default rate and biggest losses?
q1 = df.groupby("industry").agg(
    default_rate=("is_default", "mean"),
    total_profit=("profit", "sum"),
).sort_values("default_rate", ascending=False)

# Losses = profit on DEFAULTED loans only (total_profit includes good loans).
q1["default_losses"] = df[df["is_default"] == 1].groupby("industry")["profit"].sum()
print("\nQ1:\n", q1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(q1.index, q1["default_rate"] * 100, color="steelblue")
axes[0].set_title("Default Rate by Industry")
axes[0].set_xlabel("Industry")
axes[0].set_ylabel("Default Rate (%)")
axes[0].tick_params(axis="x", rotation=45)
for label in axes[0].get_xticklabels():
    label.set_ha("right")

# Losses are negative profit, so flip the sign to show a positive loss amount.
loss_sorted = (-q1["default_losses"]).sort_values(ascending=False)
axes[1].bar(loss_sorted.index, loss_sorted.values, color="firebrick")
axes[1].set_title("Total Losses on Defaulted Loans by Industry")
axes[1].set_xlabel("Industry")
axes[1].set_ylabel("Total Loss ($)")
axes[1].tick_params(axis="x", rotation=45)
for label in axes[1].get_xticklabels():
    label.set_ha("right")

plt.tight_layout()
plt.savefig("charts/q1_default_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: 
# Restaurants were the riskiest industry, with a default rate of 19.9%
# and approximately $7.9 million in losses from defaulted loans.
# Construction was the second riskiest industry, with only a 13.6%
# default rate and about $4.0 million dollars in losses.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: How does credit score relate to default rate?
q2 = df.groupby("credit_band", observed=True)["is_default"].mean() * 100
print("\nQ2:\n", q2)

plt.figure(figsize=(8, 5))
plt.bar(q2.index.astype(str), q2.values, color="darkorange")
plt.title("Default Rate by Credit Score Band")
plt.xlabel("Credit Score Band")
plt.ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig("charts/q2_default_by_credit.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: 
# Credit score showed a strong relationship with default risk.
# Borrowers with credit scores below 600 defaulted at 27.9%,
# compared with only 3.3% for borrowers with scores above 750.
# Default risk decreased consistently as credit scores increased.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: Which region earns the most profit, and is it consistent by industry?
# Divided by 1000 so heatmap cells stay readable.
q3 = df.pivot_table(index="industry", columns="region",
                    values="profit", aggfunc="sum") / 1000
print("\nQ3 ($ thousands):\n", q3)

plt.figure(figsize=(10, 6))
sns.heatmap(q3, annot=True, fmt=".0f", cmap="RdYlGn", center=0)
plt.title("Total Profit ($ thousands) by Industry and Region")
plt.xlabel("Region")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q3_profit_region_industry.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: 
# Tampa Bay generated the strongest profits overall, particularly
# in Technology, which produced roughly $842,000 in profit.
# Restaurants lost money across nearly every region, with Central
# Florida recording the largest loss at approximately $1.7 million.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Q4: Do longer loan terms default more often?
q4 = df.groupby("term_months")["is_default"].mean() * 100
print("\nQ4:\n", q4)

plt.figure(figsize=(8, 5))
plt.bar(q4.index.astype(str), q4.values, color="seagreen")
plt.title("Default Rate by Loan Term")
plt.xlabel("Loan Term (months)")
plt.ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig("charts/q4_default_by_term.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: 
# Loan term length had only a small impact on default risk.
# The highest default rate occurred among 84-month loans at about
# 11.0%, while 60-month loans had the lowest default rate at about
# 9.3%, a difference of roughly 1.7 percentage points.


# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")