

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.data_preprocessing import prepare_datasets


# Project Paths
MODEL_PATH = Path("models/final_cnn.keras")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Cat", "Dog"]


# Load Trained Model
def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model Loaded Successfully!")

    return model


# Get Actual and Predicted Labels
def get_predictions(model, test_ds):

    y_true = []
    y_pred = []

    for images, labels in test_ds:

        predictions = model.predict(images, verbose=0)

        predicted_labels = (predictions >= 0.5).astype(int)

        y_true.extend(labels.numpy().flatten())
        y_pred.extend(predicted_labels.flatten())

    return np.array(y_true), np.array(y_pred)


# Calculate Evaluation Metrics
def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(y_true, y_pred)

    recall = recall_score(y_true, y_pred)

    f1 = f1_score(y_true, y_pred)

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    }

    return metrics


# Generate Classification Report
def generate_classification_report(y_true, y_pred):

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES
    )

    print("\nClassification Report:")
    print(report)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )


# Generate Confusion Matrix
def generate_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("CNN Confusion Matrix")

    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "confusion_matrix.png")

    plt.show()


# Save Evaluation Metrics
def save_metrics(metrics):

    metrics_df = pd.DataFrame(
        [metrics]
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "evaluation_metrics.csv",
        index=False
    )

    print("\nEvaluation Metrics:")

    for name, value in metrics.items():

        print(f"{name}: {value:.4f}")


# Main Evaluation Pipeline
def evaluate_model():

    print("Loading Test Dataset...")

    train_ds, val_ds, test_ds = prepare_datasets()

    print("\nLoading CNN Model...")

    model = load_trained_model()

    print("\nEvaluating Test Dataset...")

    test_loss, test_accuracy, test_precision, test_recall = (
        model.evaluate(test_ds, verbose=1)
    )

    print("\nGetting Predictions...")

    y_true, y_pred = get_predictions(model, test_ds)

    metrics = calculate_metrics(y_true, y_pred)

    print("\nGenerating Reports...")

    generate_classification_report(y_true, y_pred)

    generate_confusion_matrix(y_true, y_pred)

    save_metrics(metrics)

    print("\nMODEL EVALUATION COMPLETED!")


if __name__ == "__main__":

    evaluate_model()
