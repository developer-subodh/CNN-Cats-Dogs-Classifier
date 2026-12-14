

import tensorflow as tf

from pathlib import Path

from keras import layers, models

from keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from src.data_preprocessing import prepare_datasets


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

IMAGE_SIZE = (128, 128)

EPOCHS = 20

MODEL_DIR = Path("models")

OUTPUT_DIR = Path("outputs")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# FUNCTION 1: BUILD CNN MODEL
# ==========================================

def build_cnn_model():

    model = models.Sequential([

        layers.Input(shape=(128, 128, 3)),

        # First convolution block
        layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(pool_size=(2, 2)),

        # Second convolution block
        layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(pool_size=(2, 2)),

        # Third convolution block
        layers.Conv2D(
            128,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(pool_size=(2, 2)),

        # Feature extraction output
        layers.GlobalAveragePooling2D(),

        # Classification layers
        layers.Dense(
            128,
            activation="relu"
        ),

        layers.Dropout(0.3),

        # Binary classification
        layers.Dense(
            1,
            activation="sigmoid"
        )

    ])

    return model


# ==========================================
# FUNCTION 2: COMPILE MODEL
# ==========================================

def compile_model(model):

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="binary_crossentropy",

        metrics=[
            "accuracy",

            tf.keras.metrics.Precision(
                name="precision"
            ),

            tf.keras.metrics.Recall(
                name="recall"
            )
        ]
    )

    return model


# ==========================================
# FUNCTION 3: CREATE CALLBACKS
# ==========================================

def get_callbacks():

    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            min_lr=0.00001
        ),

        ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_cnn.keras"),
            monitor="val_loss",
            save_best_only=True
        )

    ]

    return callbacks


# ==========================================
# FUNCTION 4: TRAIN MODEL
# ==========================================

def train_model(
    model,
    train_ds,
    val_ds,
    initial_epoch=0,
    total_epoch=20
):
    
    history = model.fit(

        train_ds,

        validation_data=val_ds,

        initial_epoch=initial_epoch,

        epochs=total_epoch,


        callbacks=get_callbacks(),

    )

    return history


# ==========================================
# FUNCTION 5: SAVE TRAINING HISTORY
# ==========================================

def save_training_history(history):

    import pandas as pd

    history_df = pd.DataFrame(history.history)

    history_df.to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False
    )

    print("Training history saved.")


# ==========================================
# FUNCTION 6: COMPLETE TRAINING PIPELINE
# ==========================================

def run_training():

    print("\nLoading preprocessed datasets...")

    train_ds, val_ds, test_ds = prepare_datasets()

    print("\nBuilding CNN model...")

    model = build_cnn_model()

    print("\nCompiling CNN model...")

    model = compile_model(model)

    model.summary()

    print("\nStarting CNN training...")

    history = train_model(
        model,
        train_ds,
        val_ds
    )

    # Save final model
    model.save(
        MODEL_DIR / "final_cnn.keras"
    )

    print("\nFinal model saved.")

    # Save training history
    save_training_history(history)

    print("\nCNN TRAINING COMPLETED!")

    return model, history


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    model, history = run_training()
