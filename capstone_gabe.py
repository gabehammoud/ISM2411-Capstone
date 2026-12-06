"""
ISM2411 Capstone - Retail Store Sales Analysis
Author: Gabriel Hammoud
Date: December 5 2026

Business Questions:
1. Is there a seasonal pattern in sales? Which months are strongest,
   and by how much above the annual monthly average?
2. How does the Corporate customer segment differ from Consumer
   in average quantity per order line?
3. Did revenue grow or decline quarter over quarter?
   Which quarter had the steepest change?

AI Disclosure:
ChatGPT was used to assist with python and pandas
code, Matplotlib visualizations, debugging, and
verification of outputs.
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

# 3 Derived Columns

# Calculate sales revenue for each order line.
df["revenue"] = df["unit_price"] * df["quantity_sold"]

# Extract month and quarter for time-based analysis.
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter
print("\nDataset with derived columns:")
print(df.head())
print("\nUpdated dataset shape:")
print(df.shape)

# 4 Descriptive Summary

print("\nDescriptive statistics (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# 5 Business Question 1
# Is there a seasonal pattern in sales? Which months are
# strongest, and by how much above the annual monthly average?

monthly_revenue = df.groupby("month")["revenue"].sum()
average_monthly_revenue = monthly_revenue.mean()
percent_difference = (
    (monthly_revenue - average_monthly_revenue)
    / average_monthly_revenue
) * 100
print("\nBusiness Question 1:")
print("\nMonthly revenue:")
print(monthly_revenue.round(2))
print("\nAverage monthly revenue:")
print(round(average_monthly_revenue, 2))
print("\nPercentage difference from monthly average:")
print(percent_difference.round(2))

# Create a line chart of monthly revenue.
plt.figure(figsize=(10, 5))
plt.plot(monthly_revenue.index, monthly_revenue.values,
         marker="o", color="steelblue", linewidth=2)
plt.axhline(average_monthly_revenue, color="red",
            linestyle="--", label="Monthly Average")
plt.title("Monthly Sales Revenue in 2025")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")
plt.xticks(range(1, 13), [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
])
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("charts/monthly_revenue.png", dpi=150,
            bbox_inches="tight")
plt.show()

# Finding: December and November had the highest sales revenue in
# 2025 at $216,243.15 and $214,918.20, respectively, exceeding the
# monthly average of $168,926.53 by 28.01% and 27.23%.

# 6 Business Question 2
# How does the Corporate customer segment differ from
# Consumer in average quantity per order line?

segment_data = df[df["customer_segment"].isin(
    ["Consumer", "Corporate"]
)]
average_quantity = segment_data.groupby(
    "customer_segment"
)["quantity_sold"].mean()
percentage_difference = (
    (average_quantity["Corporate"] - average_quantity["Consumer"])
    / average_quantity["Consumer"]
) * 100
print("\nBusiness Question 2:")
print("\nAverage quantity per order line by customer segment:")
print(average_quantity.round(2))
print("\nCorporate percentage difference from Consumer:")
print(round(percentage_difference, 2))

# Create a bar chart comparing customer segments.
plt.figure(figsize=(8, 5))
bars = plt.bar(
    average_quantity.index,
    average_quantity.values,
    color=["steelblue", "darkorange"]
)
plt.bar_label(bars, fmt="%.2f", padding=3)
plt.title("Average Quantity per Order Line by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Quantity Sold (Units)")
plt.ylim(0, average_quantity.max() * 1.2)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("charts/customer_segment.png", dpi=150,
            bbox_inches="tight")
plt.show()

# Finding: Corporate customers purchased an average of 5.34 units
# per order line compared to 2.56 units for Consumer customers,
# representing a 108.34% higher average quantity.

# 7 Business Question 3 
# Did revenue grow or decline quarter over quarter?
# Which quarter had the steepest change?

quarterly_revenue = df.groupby("quarter")["revenue"].sum()
quarterly_growth = quarterly_revenue.pct_change() * 100
print("\nBusiness Question 3:")
print("\nQuarterly revenue:")
print(quarterly_revenue.round(2))
print("\nQuarter-over-quarter revenue growth (%):")
print(quarterly_growth.round(2))

# Exclude Q1 because there is no previous quarter for comparison.
growth_data = quarterly_growth.dropna()

# Create a bar chart of quarterly revenue growth.
plt.figure(figsize=(8, 5))
colors = [
    "steelblue" if value >= 0 else "firebrick"
    for value in growth_data.values
]
bars = plt.bar(
    ["Q" + str(q) for q in growth_data.index],
    growth_data.values,
    color=colors
)
plt.bar_label(bars, fmt="%.2f%%", padding=3)
plt.title("Quarter-over-Quarter Revenue Growth in 2025")
plt.xlabel("Quarter")
plt.ylabel("Revenue Growth (%)")
plt.axhline(0, color="black", linewidth=1)
plt.grid(axis="y", alpha=0.3)
plt.margins(y=0.15)
plt.tight_layout()
plt.savefig("charts/quarterly_growth.png", dpi=150,
            bbox_inches="tight")
plt.show()

# Finding: Revenue increased by 24.00% in Q2, decreased by
# 1.91% in Q3, and increased by 25.69% in Q4. Q4 experienced
# the steepest change and had the highest quarterly revenue
# at $621,678.03.

# 8 Save Clean Data

# Export the cleaned dataset with all derived columns.
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")