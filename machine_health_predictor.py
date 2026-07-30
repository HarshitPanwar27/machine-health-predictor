"""
==========================================================
 MACHINE HEALTH PREDICTOR (Predictive Maintenance - Simplified)
==========================================================
A beginner-friendly ML project that predicts whether an
industrial machine is likely to FAIL or NOT, based on
sensor readings like temperature, vibration, pressure,
rotational speed, and tool wear.

This is a simplified, classification version of a full
predictive maintenance system - same difficulty level as
a basic loan approval / yes-no prediction project, but
with an ECE / sensor-data flavor.

Pipeline:
1. Generate (or load) sensor dataset
2. Clean & preprocess data
3. Encode categorical columns
4. Split into train/test sets
5. Train a classification model
6. Evaluate performance (accuracy, confusion matrix, report)
7. Show which sensor feature matters most (feature importance)
8. Save results (report + chart) to files

Requirements:
    pip install pandas numpy scikit-learn matplotlib seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# For reproducible results every time you run the script
np.random.seed(42)


# ----------------------------------------------------------
# STEP 1: GENERATE A REALISTIC SYNTHETIC SENSOR DATASET
# ----------------------------------------------------------
# In a real project you would download a dataset from Kaggle
# (search: "Machine Predictive Maintenance Classification
# Dataset"). Here we generate similar data ourselves so the
# script works instantly with no downloads needed.
def generate_sensor_data(n_samples=2000):
    print("Step 1: Generating synthetic sensor dataset...")

    machine_types = np.random.choice(["Low", "Medium", "High"], size=n_samples)

    # Base sensor readings (normal operating ranges)
    temperature = np.random.normal(75, 10, n_samples)          # in Celsius
    vibration = np.random.normal(2.5, 0.8, n_samples)          # in mm/s
    rotational_speed = np.random.normal(1500, 200, n_samples)  # in RPM
    pressure = np.random.normal(100, 15, n_samples)            # in PSI
    tool_wear = np.random.uniform(0, 250, n_samples)           # in minutes

    # Simple physical logic: higher temp/vibration/tool_wear
    # and lower pressure increases failure risk.
    failure_score = (
        (temperature - 75) * 0.04
        + (vibration - 2.5) * 1.5
        + (tool_wear / 250) * 2.0
        - (pressure - 100) * 0.01
        + np.random.normal(0, 1, n_samples)  # random noise
    )

    # Convert score into binary Failure label (0 = No, 1 = Yes)
    failure = (failure_score > 1.5).astype(int)

    df = pd.DataFrame({
        "Machine_Type": machine_types,
        "Temperature_C": temperature.round(2),
        "Vibration_mm_s": vibration.round(2),
        "Rotational_Speed_RPM": rotational_speed.round(0),
        "Pressure_PSI": pressure.round(2),
        "Tool_Wear_min": tool_wear.round(1),
        "Failure": failure,
    })

    # Introduce a few missing values on purpose, like real data
    for col in ["Temperature_C", "Pressure_PSI"]:
        idx = np.random.choice(df.index, size=int(0.02 * n_samples), replace=False)
        df.loc[idx, col] = np.nan

    print(f"  -> Dataset created with {n_samples} rows and {df.shape[1]} columns.\n")
    return df


# ----------------------------------------------------------
# STEP 2: CLEAN THE DATA
# ----------------------------------------------------------
def clean_data(df):
    print("Step 2: Cleaning data (handling missing values)...")
    before = df.isnull().sum().sum()

    # Fill missing numeric values with the column's median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    after = df.isnull().sum().sum()
    print(f"  -> Missing values before: {before}, after: {after}\n")
    return df


# ----------------------------------------------------------
# STEP 3: ENCODE CATEGORICAL COLUMNS
# ----------------------------------------------------------
def encode_data(df):
    print("Step 3: Encoding categorical column 'Machine_Type'...")
    le = LabelEncoder()
    df["Machine_Type_Encoded"] = le.fit_transform(df["Machine_Type"])
    print(f"  -> Mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}\n")
    return df, le


# ----------------------------------------------------------
# STEP 4-6: TRAIN, PREDICT, EVALUATE
# ----------------------------------------------------------
def train_and_evaluate(df):
    print("Step 4: Splitting data into train/test sets...")

    feature_cols = [
        "Machine_Type_Encoded",
        "Temperature_C",
        "Vibration_mm_s",
        "Rotational_Speed_RPM",
        "Pressure_PSI",
        "Tool_Wear_min",
    ]
    X = df[feature_cols]
    y = df["Failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  -> Training samples: {len(X_train)}, Testing samples: {len(X_test)}\n")

    print("Step 5: Training RandomForestClassifier model...")
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    print("  -> Model training complete.\n")

    print("Step 6: Evaluating model performance...")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["No Failure", "Failure"])

    print(f"  -> Accuracy: {acc * 100:.2f}%")
    print("  -> Confusion Matrix:")
    print(cm)
    print("\n  -> Classification Report:")
    print(report)

    return model, X, y_test, y_pred, cm, acc, report, feature_cols


# ----------------------------------------------------------
# STEP 7: FEATURE IMPORTANCE (which sensor matters most)
# ----------------------------------------------------------
def plot_feature_importance(model, feature_cols, save_path):
    print("Step 7: Calculating feature importance...")

    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importances
    }).sort_values("Importance", ascending=False)

    print(feat_df.to_string(index=False))

    plt.figure(figsize=(8, 5))
    sns.barplot(data=feat_df, x="Importance", y="Feature", hue="Feature",
                palette="viridis", legend=False)
    plt.title("Which Sensor Reading Predicts Failure Best?")
    plt.xlabel("Importance Score")
    plt.ylabel("Sensor / Feature")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"  -> Feature importance chart saved to '{save_path}'\n")
    plt.close()

    return feat_df


# ----------------------------------------------------------
# STEP 8: CONFUSION MATRIX PLOT
# ----------------------------------------------------------
def plot_confusion_matrix(cm, save_path):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Failure", "Failure"],
                yticklabels=["No Failure", "Failure"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Step 8: Confusion matrix chart saved to '{save_path}'\n")
    plt.close()


# ----------------------------------------------------------
# STEP 9: SAVE A SIMPLE TEXT REPORT
# ----------------------------------------------------------
def save_report(acc, report, feat_df, save_path):
    with open(save_path, "w") as f:
        f.write("MACHINE HEALTH PREDICTOR - PROJECT REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write("Problem Statement:\n")
        f.write("Predict whether an industrial machine is likely to fail\n")
        f.write("based on sensor readings (temperature, vibration, pressure,\n")
        f.write("rotational speed, and tool wear), enabling proactive\n")
        f.write("maintenance scheduling.\n\n")

        f.write(f"Model Used: Random Forest Classifier\n")
        f.write(f"Test Accuracy: {acc * 100:.2f}%\n\n")

        f.write("Classification Report:\n")
        f.write(report + "\n")

        f.write("Top Features Influencing Failure Prediction:\n")
        f.write(feat_df.to_string(index=False) + "\n\n")

        f.write("Conclusion:\n")
        f.write("The model successfully predicts machine failure using sensor\n")
        f.write("data, identifying the most influential sensor readings. This\n")
        f.write("approach can help schedule proactive maintenance, reducing\n")
        f.write("unexpected downtime in industrial/embedded systems.\n")

    print(f"Step 9: Text report saved to '{save_path}'\n")


# ----------------------------------------------------------
# MAIN PIPELINE
# ----------------------------------------------------------
def main():
    print("=" * 60)
    print(" MACHINE HEALTH PREDICTOR - Predictive Maintenance Project")
    print("=" * 60 + "\n")

    df = generate_sensor_data(n_samples=2000)
    df.to_csv("sensor_data.csv", index=False)
    print("  -> Raw dataset also saved to 'sensor_data.csv'\n")

    df = clean_data(df)
    df, label_encoder = encode_data(df)

    model, X, y_test, y_pred, cm, acc, report, feature_cols = train_and_evaluate(df)

    feat_df = plot_feature_importance(model, feature_cols, "feature_importance.png")
    plot_confusion_matrix(cm, "confusion_matrix.png")
    save_report(acc, report, feat_df, "project_report.txt")

    # Save the trained model + label encoder so the Streamlit app (app.py)
    # can load them later without retraining from scratch.
    joblib.dump(model, "model.pkl")
    joblib.dump(label_encoder, "label_encoder.pkl")
    joblib.dump(feature_cols, "feature_cols.pkl")
    print("Step 10: Trained model saved to 'model.pkl' (for use in app.py)\n")

    print("=" * 60)
    print(" DONE! Check these output files:")
    print("   - sensor_data.csv          (dataset used)")
    print("   - feature_importance.png   (which sensor matters most)")
    print("   - confusion_matrix.png     (model performance visual)")
    print("   - project_report.txt       (summary report)")
    print("   - model.pkl                (trained model, used by app.py)")
    print("=" * 60)


if __name__ == "__main__":
    main()
