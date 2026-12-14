

import tensorflow as tf
from pathlib import Path


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROCESSED_DIR = Path("data/processed")

IMAGE_SIZE = (180, 180)
BATCH_SIZE = 32
SEED = 42

CLASSES = ["Cat", "Dog"]


# ==========================================
# FUNCTION 1: LOAD DATASET
# ==========================================

def load_dataset(
    directory,
    shuffle=True
):
    """
    Load images from directory using TensorFlow.
    """

    dataset = tf.keras.utils.image_dataset_from_directory(

        directory,

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        label_mode="binary",

        class_names=CLASSES,

        shuffle=shuffle,

        seed=SEED
    )

    return dataset


# ==========================================
# FUNCTION 2: NORMALIZE DATASET
# ==========================================

def normalize_dataset(dataset):
    """
    Normalize image pixel values from 0-255 to 0-1.
    """

    normalization_layer = tf.keras.layers.Rescaling(
        1.0 / 255
    )

    dataset = dataset.map(
        lambda images, labels: (
            normalization_layer(images),
            labels
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset


# ==========================================
# FUNCTION 3: DATA AUGMENTATION
# ==========================================

def augment_training_data(dataset):
    """
    Apply random transformations only to training images.
    """

    augmentation_layer = tf.keras.Sequential([

        tf.keras.layers.RandomFlip(
            "horizontal"
        ),

        tf.keras.layers.RandomRotation(
            0.1
        ),

        tf.keras.layers.RandomZoom(
            0.1
        )

    ])

    dataset = dataset.map(

        lambda images, labels: (
            augmentation_layer(images, training=True),
            labels
        ),

        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset


# ==========================================
# FUNCTION 4: OPTIMIZE DATASET
# ==========================================

def optimize_dataset(dataset, training=False):
    """
    Optimize dataset loading using prefetch.
    """

    if not training:
        dataset = dataset.cache()

    dataset = dataset.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    return dataset


# ==========================================
# FUNCTION 5: LOAD AND PREPROCESS ALL DATA
# ==========================================

def prepare_datasets():

    train_dir = PROCESSED_DIR / "train"
    val_dir = PROCESSED_DIR / "validation"
    test_dir = PROCESSED_DIR / "test"

    # Load datasets
    train_ds = load_dataset(train_dir, shuffle=True)

    val_ds = load_dataset(val_dir, shuffle=False)

    test_ds = load_dataset(test_dir, shuffle=False)

    # Normalize images
    train_ds = normalize_dataset(train_ds)

    val_ds = normalize_dataset(val_ds)

    test_ds = normalize_dataset(test_ds)

    # Augment training images only
    train_ds = augment_training_data(train_ds)

    # Optimize datasets
    train_ds = optimize_dataset(
        train_ds,
        training=True
    )

    val_ds = optimize_dataset(val_ds)

    test_ds = optimize_dataset(test_ds)

    return train_ds, val_ds, test_ds


# ==========================================
# FUNCTION 6: VERIFY DATASET
# ==========================================

def verify_dataset(dataset):

    for images, labels in dataset.take(1):

        print("\n========== DATASET VERIFICATION ==========")

        print("Image Shape:", images.shape)

        print("Label Shape:", labels.shape)

        print("Minimum Pixel Value:", float(tf.reduce_min(images)))

        print("Maximum Pixel Value:", float(tf.reduce_max(images)))

        print("Data Type:", images.dtype)

        print("==========================================")

        break


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    train_ds, val_ds, test_ds = prepare_datasets()

    print("\nTraining Dataset:")
    verify_dataset(train_ds)

    print("\nValidation Dataset:")
    verify_dataset(val_ds)

    print("\nTesting Dataset:")
    verify_dataset(test_ds)

    print("\nPreprocessing Completed Successfully!")
