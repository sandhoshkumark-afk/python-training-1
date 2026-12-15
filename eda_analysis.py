
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("empl.csv")

print("========== EMPLOYEE DATASET ==========")
print(df)

print("\nDataset Shape:")
print(df.shape)


print("\n========== SUMMARY STATISTICS ==========")

summary = df[['salary']].agg([
    'mean',
    'median',
    'min',
    'max',
    'std'
])

print(summary)

print("\n========== DEPARTMENT ANALYSIS ==========")

department_analysis = df.groupby('department').agg(
    total_employees=('id', 'count'),
    average_salary=('salary', 'mean'),
    maximum_salary=('salary', 'max'),
    minimum_salary=('salary', 'min'),
    total_salary=('salary', 'sum')
)

print(department_analysis)


print("\n========== CITY ANALYSIS ==========")

city_analysis = df.groupby('city').agg(
    total_employees=('id', 'count'),
    average_salary=('salary', 'mean'),
    maximum_salary=('salary', 'max'),
    minimum_salary=('salary', 'min')
)

print(city_analysis)


print("\n========== CORRELATION ANALYSIS ==========")

correlation = df.corr(numeric_only=True)

print(correlation)


corr_pairs = correlation.where(
    np.triu(np.ones(correlation.shape), k=1).astype(bool)
).stack()

top_3 = corr_pairs.abs().sort_values(ascending=False).head(3)

print("\nTOP CORRELATION RELATIONSHIPS:")
print(top_3)

if len(top_3) == 0:
    print("Not enough numeric columns for correlation analysis.")


# Correlation heatmap
plt.figure(figsize=(6, 4))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Employee Data Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()


budget_data = {
    'department': ['Sales', 'HR', 'IT', 'Finance'],
    'budget': [100000, 80000, 200000, 150000]
}

budget_df = pd.DataFrame(budget_data)

print("\n========== DEPARTMENT BUDGET ==========")
print(budget_df)


merged_df = pd.merge(
    df,
    budget_df,
    on='department',
    how='left'
)

print("\n========== MERGED EMPLOYEE DATA ==========")
print(merged_df)

merged_df.to_csv("merged_employee_data.csv", index=False)



print("\n========== BUSINESS QUESTION 1 ==========")

result = df.groupby('department')['salary'].mean()

print(result)

print("Highest Salary Department:", result.idxmax())
print("Average Salary:", result.max())



print("\n========== BUSINESS QUESTION 2 ==========")

result = df.groupby('city')['salary'].mean()

print(result)

print("Highest Salary City:", result.idxmax())
print("Average Salary:", result.max())


print("\n========== BUSINESS QUESTION 3 ==========")

result = df.groupby('department')['id'].count()

print(result)


print("\n========== BUSINESS QUESTION 4 ==========")

highest = df.loc[df['salary'].idxmax()]

print("Employee Name:", highest['name'])
print("Department:", highest['department'])
print("Salary:", highest['salary'])

print("\n========== BUSINESS QUESTION 5 ==========")

total_salary = df['salary'].sum()

print("Total Salary:", total_salary)

summary.to_csv("salary_summary.csv")

department_analysis.to_csv("department_analysis.csv")

city_analysis.to_csv("city_analysis.csv")

print("\n====================================")
print("EDA ANALYSIS COMPLETED SUCCESSFULLY!")
print("====================================")

print("Files Created:")
print("1. salary_summary.csv")
print("2. department_analysis.csv")
print("3. city_analysis.csv")
print("4. merged_employee_data.csv")
print("5. correlation_heatmap.png")
