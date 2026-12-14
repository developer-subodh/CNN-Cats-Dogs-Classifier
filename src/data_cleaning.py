

from pathlib import Path
from PIL import Image
import shutil


# ==========================================
# PROJECT CONFIGURATION
# ==========================================


from pathlib import Path

# Automatically identify project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Project directories
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "PetImages"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"

CLASSES = ["Cat", "Dog"]

# RAW_DIR = Path("data/raw/PetImages")
# CLEAN_DIR = Path("data/clean")

# CLASSES = ["Cat", "Dog"]


# ==========================================
# FUNCTION 1: VALIDATE IMAGE
# ==========================================

def is_valid_image(image_path):
    """
    Check whether an image is valid and readable.
    """

    try:
        with Image.open(image_path) as img:
            img.verify()

        return True

    except Exception:
        return False


# ==========================================
# FUNCTION 2: CONVERT IMAGE TO RGB
# ==========================================

def convert_to_rgb(image_path, output_path):
    """
    Convert a valid image into RGB format
    and save it as JPEG.
    """

    try:
        with Image.open(image_path) as img:

            img.load()

            rgb_image = img.convert("RGB")

            rgb_image.save(
                output_path,
                format="JPEG",
                quality=95
            )

        return True

    except Exception:
        return False


# ==========================================
# FUNCTION 3: CLEAN DATASET
# ==========================================

def clean_dataset(
    raw_dir=RAW_DIR,
    clean_dir=CLEAN_DIR,
    classes=CLASSES
):
    """
    Clean complete image dataset.

    Steps:
    1. Read raw images
    2. Validate images
    3. Skip corrupted files
    4. Convert valid images to RGB
    5. Save cleaned images
    """

    raw_dir = Path(raw_dir)
    clean_dir = Path(clean_dir)

    # Remove previous cleaned data to avoid stale files
    if clean_dir.exists():

        try:
            shutil.rmtree(clean_dir)

        except OSError as error:
            raise RuntimeError(
                f"Unable to delete clean directory: {error}"
        )
    total_files = 0
    valid_images = 0
    invalid_files = 0
    converted_images = 0

    for class_name in classes:

        source_dir = raw_dir / class_name
        target_dir = clean_dir / class_name

        if not source_dir.exists():
            raise FileNotFoundError(
                f"Source directory not found: {source_dir}"
            )

        target_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for image_path in source_dir.iterdir():

            # Ignore folders and non-image files
            if not image_path.is_file():
                continue

            total_files += 1

            # Validate image
            if not is_valid_image(image_path):

                invalid_files += 1
                print(f"Skipped invalid file: {image_path.name}")
                continue

            # Create standardized output filename
            output_path = target_dir / (
                image_path.stem + ".jpg"
            )

            # Convert image into RGB
            success = convert_to_rgb(
                image_path,
                output_path
            )

            if success:

                valid_images += 1

                if image_path.suffix.lower() != ".jpg":
                    converted_images += 1

            else:

                invalid_files += 1

        print(f"{class_name} cleaning completed.")

    # Return cleaning report
    report = {
        "total_files": total_files,
        "valid_images": valid_images,
        "invalid_files": invalid_files,
        "converted_images": converted_images
    }

    return report


# ==========================================
# FUNCTION 4: DISPLAY CLEANING REPORT
# ==========================================

def get_cleaning_report(report):
    """
    Display dataset cleaning summary.
    """

    print("\n========== CLEANING REPORT ==========")

    print("Total Files       :", report["total_files"])
    print("Valid Images      :", report["valid_images"])
    print("Invalid Files     :", report["invalid_files"])
    print("Converted Images  :", report["converted_images"])

    print("=====================================")


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    report = clean_dataset()

    get_cleaning_report(report)
