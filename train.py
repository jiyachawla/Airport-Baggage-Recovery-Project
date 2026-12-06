# Step 1: Import required libraries
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# Step 2: Load the cleaned dataset
df = pd.read_csv("cleaned_baggage_data.csv")

# Step 3: Separate features (X) and target (y)
X = df.drop(columns=["BagID", "BagFoundWithin48Hours"])
y = df["BagFoundWithin48Hours"].map({"Yes": 1, "No": 0})

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["str", "object"]).columns

# Step 4: Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training shape:", X_train.shape, "| Testing shape:", X_test.shape)

# Step 5: Build the preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Step 6: Train Logistic Regression
logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])
logistic_model.fit(X_train, y_train)
y_pred_logistic = logistic_model.predict(X_test)
logistic_accuracy = accuracy_score(y_test, y_pred_logistic)

# Step 7: Train Random Forest
random_forest_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    ))
])
random_forest_model.fit(X_train, y_train)
y_pred_rf = random_forest_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, y_pred_rf)

# Step 8: Compare models and save the best one
print("\n--- Model Comparison ---")
print(f"Logistic Regression Accuracy: {logistic_accuracy:.4f}")
print(f"Random Forest Accuracy:       {rf_accuracy:.4f}")

if rf_accuracy > logistic_accuracy:
    best_model = random_forest_model
    best_name = "Random Forest"
else:
    best_model = logistic_model
    best_name = "Logistic Regression"

joblib.dump(best_model, "best_model.joblib")
print(f"\nBest model ({best_name}) saved as 'best_model.joblib'!")

# Step 9: Print detailed testing reports for both models
print("\nTESTING REPORT")

print("\nLOGISTIC REGRESSION REPORT:")
print(classification_report(y_test, y_pred_logistic))

print("RANDOM FOREST REPORT:")
print(classification_report(y_test, y_pred_rf))

# Step 10: Calculate ROC-AUC Score for both models
y_prob_logistic = logistic_model.predict_proba(X_test)[:, 1]
roc_logistic = roc_auc_score(y_test, y_prob_logistic)

y_prob_rf = random_forest_model.predict_proba(X_test)[:, 1]
roc_rf = roc_auc_score(y_test, y_prob_rf)

print("\n===== ROC-AUC SCORE =====")
print(f"Logistic Regression ROC-AUC: {roc_logistic:.4f}")
print(f"Random Forest ROC-AUC:       {roc_rf:.4f}")



import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

fpr_log, tpr_log, _ = roc_curve(y_test, y_prob_logistic)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.figure(figsize=(8, 6))

plt.plot(fpr_log, tpr_log, label="Logistic Regression")
plt.plot(fpr_rf, tpr_rf, label="Random Forest")

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()

# Step 11: Random Forest Feature Importance
feature_names = random_forest_model.named_steps["preprocessor"].get_feature_names_out()
importance = random_forest_model.named_steps["classifier"].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\n===== TOP 10 IMPORTANT FEATURES =====")
print(feature_importance.head(10))

feature_importance.head(10).plot(
    x="Feature",
    y="Importance",
    kind="barh",
    figsize=(10, 6)
)
plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Step 12: Load saved model and test predictions
loaded_model = joblib.load("best_model.joblib")
sample_prediction = loaded_model.predict(X_test.iloc[:5])

print("\n===== SAVED MODEL TEST =====")
print("Predictions:", sample_prediction)
print("Actual:     ", y_test.iloc[:5].values)

