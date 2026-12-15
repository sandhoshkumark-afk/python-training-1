
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


df = pd.read_csv("empl.csv")

print("EMPLOYEE DATASET")
print(df.head())


output_folder = Path("reports/figures")
output_folder.mkdir(parents=True, exist_ok=True)


sns.set_theme(style="whitegrid")

colors = ["#4472C4", "#ED7D31", "#70AD47", "#A5A5A5"]


department_salary = df.groupby(
    "department"
)["salary"].mean()

plt.figure(figsize=(8, 5))

bars = plt.bar(
    department_salary.index,
    department_salary.values,
    color=colors[:len(department_salary)],
    label="Average Salary"
)

plt.title("Average Salary by Department")
plt.xlabel("Department")
plt.ylabel("Average Salary (INR)")
plt.legend()

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f'{bar.get_height():,.0f}',
        ha='center',
        va='bottom'
    )

plt.figtext(
    0.5, 0.01,
    "Insight: Finance has the highest average salary at INR 90,000.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.07, 1, 1])
plt.savefig(output_folder / "bar_chart.png", dpi=300)
plt.show()
plt.close()


plt.figure(figsize=(8, 5))

plt.hist(
    df["salary"],
    bins=5,
    color="#4472C4",
    edgecolor="black",
    label="Employees"
)

plt.title("Distribution of Employee Salaries")
plt.xlabel("Salary (INR)")
plt.ylabel("Number of Employees")
plt.legend()

plt.figtext(
    0.5, 0.01,
    "Insight: Employee salaries range from INR 30,000 to INR 90,000.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.07, 1, 1])
plt.savefig(output_folder / "histogram.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="id",
    y="salary",
    hue="department",
    palette="Set2",
    s=100
)

plt.title("Employee ID vs Salary")
plt.xlabel("Employee ID (identifier)")
plt.ylabel("Salary (INR)")
plt.legend(title="Department")

plt.figtext(
    0.5, 0.01,
    "Insight: Salaries vary across employees and departments; employee ID is only an identifier.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.07, 1, 1])
plt.savefig(output_folder / "scatter_plot.png", dpi=300)
plt.show()
plt.close()


sorted_salary = df["salary"].sort_values().reset_index(drop=True)

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, len(sorted_salary) + 1),
    sorted_salary,
    marker="o",
    color="#ED7D31",
    linewidth=2,
    label="Salary"
)

plt.title("Employee Salaries (Sorted)")
plt.xlabel("Employee Rank (Lowest to Highest Salary)")
plt.ylabel("Salary (INR)")
plt.legend()

plt.figtext(
    0.5, 0.01,
    "Insight: The lowest salary is INR 30,000 and the highest is INR 90,000.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.07, 1, 1])
plt.savefig(output_folder / "line_chart.png", dpi=300)
plt.show()
plt.close()


plt.figure(figsize=(8, 5))

sns.boxplot(
    x=df["salary"],
    color="#70AD47"
)

plt.title("Employee Salary Box Plot")
plt.xlabel("Salary (INR)")

plt.figtext(
    0.5, 0.01,
    "Insight: No salary values are identified as outliers using the IQR rule.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.07, 1, 1])
plt.savefig(output_folder / "box_plot.png", dpi=300)
plt.show()
plt.close()


print("\n================================")
print("FIVE VISUALISATIONS COMPLETED!")
print("================================")

print("Saved figures:")

print("1. bar_chart.png")
print("2. histogram.png")
print("3. scatter_plot.png")
print("4. line_chart.png")
print("5. box_plot.png")

print("\nAll figures saved in reports/figures/")
