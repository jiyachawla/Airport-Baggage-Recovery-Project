# Step 1: Import pandas and numpy
import pandas as pd
import numpy as np

# Step 2: Load the CSV dataset
file_path = "Airport_Baggage_Recovery_25000.csv"
df = pd.read_csv(file_path)
print("Dataset loaded successfully!\n")

# Step 3: Display the first 5 rows
print("--- First 5 Rows ---")
print(df.head())
print()

# Step 4: Display dataset shape (rows, columns)
print("--- Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print()

# Step 5: Display column names
print("--- Column Names ---")
print(df.columns.tolist())
print()

# Step 6: Display data types of each column
print("--- Data Types ---")
print(df.dtypes)
print()

# Step 7: Check missing values in each column
print("--- Missing Values ---")
print(df.isnull().sum())
print()

# Step 8: Check duplicate BagIDs
print("--- Duplicate BagIDs ---")
duplicate_bag_ids = df["BagID"].duplicated().sum()
print(f"Number of duplicate BagIDs: {duplicate_bag_ids}")
print()

# Step 9: Display basic statistical information
print("--- Basic Statistical Information (Numerical Columns) ---")
print(df.describe())
print()

print("--- Basic Statistical Information (Categorical/Text Columns) ---")
print(df.describe(include=["str", "object"]))
