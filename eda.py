# Step 1: Import pandas, matplotlib, and seaborn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set a clean visual style for all charts
sns.set_theme(style="whitegrid")

# Load the CSV dataset
df = pd.read_csv("Airport_Baggage_Recovery_25000.csv")
print("Dataset loaded successfully! Shape:", df.shape)
print()

# Step 2: Display the target column distribution (BagFoundWithin48Hours)
print("--- Target Column Distribution (BagFoundWithin48Hours) ---")
print(df["BagFoundWithin48Hours"].value_counts())
print("\nPercentage Distribution:")
print((df["BagFoundWithin48Hours"].value_counts(normalize=True) * 100).round(2))

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="BagFoundWithin48Hours")
plt.title("Target Distribution: Bag Found Within 48 Hours")
plt.xlabel("Bag Found Within 48 Hours")
plt.ylabel("Number of Bags")
plt.tight_layout()
plt.show()

# Step 3: Create a count plot for Airport
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Airport")
plt.title("Number of Baggage Claims by Airport")
plt.xlabel("Airport Code")
plt.ylabel("Number of Bags")
plt.tight_layout()
plt.show()

# Step 4: Create a count plot for LastScanStage
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="LastScanStage")
plt.title("Number of Baggage Claims by Last Scan Stage")
plt.xlabel("Last Scan Stage")
plt.ylabel("Number of Bags")
plt.tight_layout()
plt.show()

# Step 5: Create a histogram for ArrivalDelayMinutes
plt.figure(figsize=(8, 5))
sns.histplot(df["ArrivalDelayMinutes"].dropna(), bins=30, kde=True)
plt.title("Distribution of Arrival Delay (Minutes)")
plt.xlabel("Arrival Delay (Minutes)")
plt.ylabel("Number of Bags")
plt.tight_layout()
plt.show()

# Step 6: Create a histogram for ScanGapHours
plt.figure(figsize=(8, 5))
sns.histplot(df["ScanGapHours"].dropna(), bins=30, kde=True)
plt.title("Distribution of Scan Gap (Hours)")
plt.xlabel("Scan Gap (Hours)")
plt.ylabel("Number of Bags")
plt.tight_layout()
plt.show()
