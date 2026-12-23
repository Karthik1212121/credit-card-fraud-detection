import pandas as pd

# Load the dataset
df = pd.read_csv("creditcard.csv")

# Check if the dataset loaded successfully
print("Dataset loaded successfully!")

# Display the first 5 rows
print(df.head())

# Display the dataset size
print("Dataset shape:", df.shape)

# Check for missing values
print("\nMissing values:", df.isnull().sum().sum())

# Count genuine and fraudulent transactions
print("\nTransaction distribution:")
print(df["Class"].value_counts())

# Calculate fraud percentage
fraud_percentage = df["Class"].mean() * 100
print("\nFraud percentage:", round(fraud_percentage, 2), "%")

# Import visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Create transaction distribution graph
plt.figure(figsize=(8, 5))

sns.countplot(x="Class", data=df)

plt.title("Genuine vs Fraudulent Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.xticks([0, 1], ["Genuine", "Fraudulent"])

plt.tight_layout()
plt.savefig("transaction_distribution.png")
plt.show()

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Display features and target shapes
print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

print("\nData preprocessing completed successfully!")

# Import train_test_split
from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display training and testing data sizes
print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nTraining and testing split completed successfully!")

# Import machine learning libraries
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Create the Logistic Regression model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
)

# Train the model
print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Model trained successfully!")

# Predict using testing data
y_pred = model.predict(X_test)

print("Predictions generated successfully!")

# Import model evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Calculate model performance
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Display evaluation results
print("\n===== MODEL PERFORMANCE =====")

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1-Score: {f1 * 100:.2f}%")

# Display detailed classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Genuine", "Fraudulent"]
))

print("\nModel evaluation completed successfully!")

# Import confusion matrix
from sklearn.metrics import confusion_matrix

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Extract confusion matrix values
tn, fp, fn, tp = cm.ravel()

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# Create confusion matrix visualization
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Genuine", "Fraudulent"],
    yticklabels=["Genuine", "Fraudulent"]
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("\nConfusion matrix created successfully!")

# Import Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train Random Forest model
print("\nTraining Random Forest model...")

rf_model.fit(X_train, y_train)

print("Random Forest trained successfully!")

# Generate predictions
rf_pred = rf_model.predict(X_test)

print("Random Forest predictions generated successfully!")

# Evaluate Random Forest model
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)

# Display Random Forest performance
print("\n===== RANDOM FOREST PERFORMANCE =====")

print(f"Accuracy: {rf_accuracy * 100:.2f}%")
print(f"Precision: {rf_precision * 100:.2f}%")
print(f"Recall: {rf_recall * 100:.2f}%")
print(f"F1-Score: {rf_f1 * 100:.2f}%")

# Display classification report
print("\nRandom Forest Classification Report:")

print(classification_report(
    y_test,
    rf_pred,
    target_names=["Genuine", "Fraudulent"]
))

print("\nRandom Forest evaluation completed successfully!")

# Compare both machine learning models
comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
    "Logistic Regression": [
        accuracy * 100,
        precision * 100,
        recall * 100,
        f1 * 100
    ],
    "Random Forest": [
        rf_accuracy * 100,
        rf_precision * 100,
        rf_recall * 100,
        rf_f1 * 100
    ]
})

# Display model comparison
print("\n===== MODEL COMPARISON =====")
print(comparison.round(2).to_string(index=False))

# Create model comparison graph
comparison.set_index("Metric").plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "seagreen"]
)

plt.title("Logistic Regression vs Random Forest")
plt.xlabel("Performance Metrics")
plt.ylabel("Percentage (%)")
plt.ylim(0, 110)
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()

plt.savefig("model_comparison.png", dpi=300)
plt.show()

# Random Forest confusion matrix
rf_cm = confusion_matrix(y_test, rf_pred)

print("\nRandom Forest Confusion Matrix:")
print(rf_cm)

# Create Random Forest confusion matrix graph
plt.figure(figsize=(8, 6))

sns.heatmap(
    rf_cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Genuine", "Fraudulent"],
    yticklabels=["Genuine", "Fraudulent"]
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig("random_forest_confusion_matrix.png", dpi=300)
plt.show()

print("\nModel comparison completed successfully!")

# Import joblib for saving the trained model
import joblib

# Save the Random Forest model
joblib.dump(rf_model, "fraud_detection_model.pkl")

# Save feature column names
joblib.dump(
    X.columns.tolist(),
    "feature_names.pkl"
)

print("\n===== MODEL SAVING =====")

print("Selected Model: Random Forest")

print("Model saved as fraud_detection_model.pkl")

print("Feature names saved as feature_names.pkl")

# Load the saved model for verification
loaded_model = joblib.load(
    "fraud_detection_model.pkl"
)

# Test the saved model
sample_transaction = X_test.iloc[[0]]

sample_prediction = loaded_model.predict(
    sample_transaction
)[0]

print("\nSample Transaction Prediction:")

if sample_prediction == 0:
    print("Genuine Transaction")
else:
    print("Fraudulent Transaction")

print("\nActual Class:", y_test.iloc[0])

print("\nModel saving and verification completed successfully!")