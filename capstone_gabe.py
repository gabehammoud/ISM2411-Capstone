"""
ISM2411 Capstone - Retail Store Sales Analysis
Author: Gabe
Date:

Business Questions:
1.
2.
3.

AI Disclosure:
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1 Load

DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
print("\nDataset information:")
df.info()
print("\nMissing values:")
print(df.isnull().sum())
print("\nDescriptive statistics:")
print(df.describe())
print("\nProduct category counts:")
print(df["Product Category"].value_counts())
print("\nRegion counts:")
print(df["Region"].value_counts())
print("\nCustomer segment counts:")
print(df["Customer Segment"].value_counts())
print("\nDuplicate rows:")
print(df.duplicated().sum())
print("\nInvalid order dates:")
dates = pd.to_datetime(df["Order Date"], format="mixed", errors="coerce")
print(df.loc[dates.isna(), "Order Date"].value_counts())
print("\nNegative unit prices:")
print(df["Unit Price"].str.startswith("-").sum())
print("\nQuantity counts:")
print(df["Quantity Sold"].value_counts().sort_index())

# DATA QUALITY ISSUES
# Column names contain spaces and capital letters.
# 17 rows have missing order dates.
# 24 rows contain invalid order dates.
# 134 rows have missing region values.
# 107 rows have missing quantity values.
# Unit prices are stored as strings with currency symbols.
# 148 rows contain negative unit prices representing returns.
# Product categories contain inconsistent capitalization and spacing.
# Electronix and furnitu re are misspelled product categories.
# There are 40 exact duplicate rows.
# Three rows contain an impossible quantity of 9999.
# 24 rows contain a quantity of zero.

# 2 Clean

# Standardize column names for easier access.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicate rows to prevent double counting.
df = df.drop_duplicates()

# Convert order dates to datetime and handle mixed formats.
df["order_date"] = pd.to_datetime(
    df["order_date"], format="mixed", errors="coerce"
)

# Remove missing and invalid dates because sales cannot
# be assigned to a time period without a valid date.
df = df.dropna(subset=["order_date"])

# Remove currency symbols and convert prices to floats.
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False)
df["unit_price"] = df["unit_price"].astype(float)

# Exclude returns to focus on forward sales revenue.
df = df[df["unit_price"] >= 0]

# Remove impossible quantities that distort statistics.
df = df[df["quantity_sold"] != 9999]

# Fill missing quantities with the median to limit
# the influence of unusually large orders.
df["quantity_sold"] = df["quantity_sold"].fillna(
    df["quantity_sold"].median()
)

# Retain sales with missing regions under Unknown
# rather than discarding their revenue.
df["region"] = df["region"].fillna("Unknown")

# Standardize product category capitalization and spacing.
df["product_category"] = df["product_category"].str.strip().str.title()

# Correct product category misspellings.
df["product_category"] = df["product_category"].replace({
    "Electronix": "Electronics",
    "Furnitu Re": "Furniture"
})

# Verify the cleaned dataset.
print("\nClean shape:", df.shape)
print("\nClean dataset information:")
df.info()
print("\nRemaining missing values:")
print(df.isnull().sum())
print("\nClean descriptive statistics:")
print(df.describe())
print("\nClean product categories:")
print(df["product_category"].value_counts())
print("\nClean region counts:")
print(df["region"].value_counts())
print("\nRemaining duplicate rows:")
print(df.duplicated().sum())