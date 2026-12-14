
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# Project Paths
HISTORY_PATH = Path("outputs/training_history.csv")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_training_history():

    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"Training history not found: {HISTORY_PATH}"
        )

    history = pd.read_csv(HISTORY_PATH)

    # Accuracy Graph
    plt.figure(figsize=(9, 5))

    plt.plot(
        history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "accuracy_graph.png"
    )

    plt.show()

    # Loss Graph
    plt.figure(figsize=(9, 5))

    plt.plot(
        history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history["val_loss"],
        label="Validation Loss"
    )

    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "loss_graph.png"
    )

    plt.show()

    print("Training graphs saved successfully!")


if __name__ == "__main__":

    plot_training_history()
