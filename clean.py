
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# STEP 1: LOAD DATASET
# =====================================

df = pd.read_csv("empl.csv")

print("ORIGINAL DATASET")
print(df)

# =====================================
# STEP 2: BEFORE CLEANING SUMMARY
# =====================================

before_rows = len(df)
before_missing = df.isnull().sum().sum()
before_duplicates = df.duplicated().sum()

print("\nBEFORE CLEANING")
print("Rows:", before_rows)
print("Missing Values:", before_missing)
print("Duplicates:", before_duplicates)

# =====================================
# STEP 3: CHECK MISSING VALUES
# =====================================

print("\nMISSING VALUES IN EACH COLUMN")
print(df.isnull().sum())

# =====================================
# STEP 4: HANDLE MISSING VALUES
# =====================================

# Fill missing salary with median
df['salary'] = df['salary'].fillna(
    df['salary'].median()
)

# Fill missing department with mode
if not df['department'].mode().empty:
    df['department'] = df['department'].fillna(
        df['department'].mode()[0]
    )

# Fill missing city with mode
if not df['city'].mode().empty:
    df['city'] = df['city'].fillna(
        df['city'].mode()[0]
    )

# Remove rows with missing ID or name
df = df.dropna(subset=['id', 'name'])

# =====================================
# STEP 5: FIX DATA TYPES
# =====================================

df['id'] = pd.to_numeric(df['id'], errors='coerce')
df['salary'] = pd.to_numeric(df['salary'], errors='coerce')

# Remove rows where ID is invalid
df = df.dropna(subset=['id'])

df['id'] = df['id'].astype(int)

# Standardise text columns
df['name'] = df['name'].str.strip().str.title()
df['department'] = df['department'].str.strip().str.title()
df['city'] = df['city'].str.strip().str.title()

# =====================================
# STEP 6: REMOVE DUPLICATES
# =====================================

print("\nDUPLICATES BEFORE REMOVAL:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("DUPLICATES AFTER REMOVAL:")
print(df.duplicated().sum())

# =====================================
# STEP 7: OUTLIER DETECTION USING IQR
# =====================================

Q1 = df['salary'].quantile(0.25)
Q3 = df['salary'].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nOUTLIER DETECTION")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

outliers = df[
    (df['salary'] < lower_limit) |
    (df['salary'] > upper_limit)
]

print("\nOUTLIERS FOUND:")
print(outliers)

# Keep valid salary values.
# Do not remove genuine salary outliers.

# =====================================
# STEP 8: BOX PLOT
# =====================================

plt.figure(figsize=(8, 4))

sns.boxplot(x=df['salary'])

plt.title("Salary Outlier Detection")
plt.xlabel("Salary")

plt.savefig("salary_boxplot.png")

plt.show()

# =====================================
# STEP 9: AFTER CLEANING SUMMARY
# =====================================

after_rows = len(df)
after_missing = df.isnull().sum().sum()
after_duplicates = df.duplicated().sum()

summary = pd.DataFrame({
    'Metric': [
        'Total Rows',
        'Missing Values',
        'Duplicate Rows'
    ],

    'Before Cleaning': [
        before_rows,
        before_missing,
        before_duplicates
    ],

    'After Cleaning': [
        after_rows,
        after_missing,
        after_duplicates
    ]
})

print("\nBEFORE AND AFTER CLEANING SUMMARY")
print(summary)

# =====================================
# STEP 10: SAVE CLEANED DATASET
# =====================================

df.to_csv("clean_data.csv", index=False)

summary.to_csv("cleaning_summary.csv", index=False)

print("\nCLEANING COMPLETED SUCCESSFULLY!")

print("Cleaned dataset saved as clean_data.csv")
print("Summary saved as cleaning_summary.csv")
print("Box plot saved as salary_boxplot.png")
