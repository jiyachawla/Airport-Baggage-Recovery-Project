# Step 1: Import required libraries
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Step 2: Load the saved model
model = joblib.load("best_model.joblib")
model_name = type(model.named_steps["classifier"]).__name__
print(f"Loaded Model: {model_name}")

# Step 3: Load cleaned data and get the same test split
df = pd.read_csv("cleaned_baggage_data.csv")
X = df.drop(columns=["BagID", "BagFoundWithin48Hours"])
y = df["BagFoundWithin48Hours"].map({"Yes": 1, "No": 0})

_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 4: Make predictions on the test data
y_pred = model.predict(X_test)

# Step 5: Print Accuracy and Classification Report
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=["Not Found", "Found"]))

# Step 6: Print and plot the Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("--- Confusion Matrix ---")
print(cm)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Found", "Found"]
).plot(cmap="Blues")
plt.title(f"{model_name} - Confusion Matrix")
plt.tight_layout()
plt.show()
