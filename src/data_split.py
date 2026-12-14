


from pathlib import Path
import shutil

from sklearn.model_selection import train_test_split


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

CLEAN_DIR = Path("data/clean")
PROCESSED_DIR = Path("data/processed")

CLASSES = ["Cat", "Dog"]

RANDOM_STATE = 42

TRAIN_SIZE = 0.80
VALIDATION_SIZE = 0.10
TEST_SIZE = 0.10


# ==========================================
# FUNCTION 1: LOAD IMAGE PATHS AND LABELS
# ==========================================

def load_image_paths(clean_dir=CLEAN_DIR, classes=CLASSES):
    """
    Collect cleaned image paths and their labels.
    """

    image_paths = []
    labels = []

    clean_dir = Path(clean_dir)

    for class_name in classes:

        class_dir = clean_dir / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Directory not found: {class_dir}"
            )

        for image_path in class_dir.glob("*.jpg"):

            image_paths.append(image_path)
            labels.append(class_name)

    if not image_paths:
        raise ValueError("No images found in clean dataset.")

    return image_paths, labels


# ==========================================
# FUNCTION 2: SPLIT DATASET
# ==========================================

def split_dataset(image_paths, labels):
    """
    Split dataset into train, validation and test.
    Uses stratified splitting to preserve class ratios.
    """

    # First split: 80% train, 20% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths,
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    # Second split: 10% validation, 10% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    datasets = {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test)
    }

    return datasets


# ==========================================
# FUNCTION 3: SAVE SPLIT DATASETS
# ==========================================

def save_datasets(datasets, output_dir=PROCESSED_DIR):
    """
    Copy split images into their respective folders.
    """

    output_dir = Path(output_dir)

    # Remove old processed dataset
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for split_name, (paths, labels) in datasets.items():

        for image_path, label in zip(paths, labels):

            target_dir = output_dir / split_name / label

            target_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy2(
                image_path,
                target_dir / image_path.name
            )

        print(f"{split_name.upper()} dataset saved.")


# ==========================================
# FUNCTION 4: GENERATE SPLIT REPORT
# ==========================================

def generate_split_report(datasets):
    """
    Generate class-wise dataset distribution report.
    """

    print("\n========== DATA SPLIT REPORT ==========")

    for split_name, (paths, labels) in datasets.items():

        cat_count = labels.count("Cat")
        dog_count = labels.count("Dog")

        print(f"\n{split_name.upper()}")
        print("Total Images:", len(paths))
        print("Cat Images:", cat_count)
        print("Dog Images:", dog_count)

    print("\n=======================================")


# ==========================================
# FUNCTION 5: COMPLETE DATA PIPELINE
# ==========================================

def prepare_dataset():

    image_paths, labels = load_image_paths()

    datasets = split_dataset(
        image_paths,
        labels
    )

    save_datasets(datasets)

    generate_split_report(datasets)

    return datasets


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    prepare_dataset()

