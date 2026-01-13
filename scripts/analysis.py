import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load CSV
df = pd.read_csv("data/data.csv")

# Display basic information
print(df.head())
print(df.info())


# 1. Basic Data Analysis

# Select a numeric column automatically (example: Age-like column)
numeric_columns = df.select_dtypes(include=[np.number]).columns

print("\nNumeric Columns:", numeric_columns)

# Calculate average of the first numeric column
selected_column = numeric_columns[0]
average_value = df[selected_column].mean()

print(f"Average of {selected_column}: {average_value}")


# 2. Bar Chart (Categorical Data)


# Select a categorical column automatically
categorical_columns = df.select_dtypes(include=["object"]).columns

if len(categorical_columns) > 0:
    category_col = categorical_columns[0]
    category_counts = df[category_col].value_counts()

    plt.figure()
    category_counts.plot(kind="bar")
    plt.xlabel(category_col)
    plt.ylabel("Count")
    plt.title(f"Bar Chart of {category_col}")
    plt.show()

# 3. Scatter Plot (Numeric vs Numeric)

if len(numeric_columns) >= 2:
    x_col = numeric_columns[0]
    y_col = numeric_columns[1]

    plt.figure()
    plt.scatter(df[x_col], df[y_col])
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f"{x_col} vs {y_col} Scatter Plot")
    plt.show()

# 4. Heatmap (Correlation Matrix)

correlation_matrix = df[numeric_columns].corr()

plt.figure()
plt.imshow(correlation_matrix)
plt.colorbar()
plt.xticks(range(len(numeric_columns)), numeric_columns, rotation=90)
plt.yticks(range(len(numeric_columns)), numeric_columns)
plt.title("Correlation Heatmap of Healthcare Dataset")
plt.show()