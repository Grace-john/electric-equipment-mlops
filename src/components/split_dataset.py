from pathlib import Path
import random
import shutil


RAW_DIR = Path("data/raw/electronic-component-dataset")
PROCESSED_DIR = Path("data/processed")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def split_dataset():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_DIR}")

    if TRAIN_RATIO + VAL_RATIO + TEST_RATIO != 1.0:
        raise ValueError("Train, validation and test ratios must add up to 1.0")

    random.seed(RANDOM_SEED)

    class_dirs = sorted(
        directory for directory in RAW_DIR.iterdir()
        if directory.is_dir()
    )

    print(f"Found {len(class_dirs)} classes.")

    total_train = 0
    total_val = 0
    total_test = 0

    for class_dir in class_dirs:

        images = [
            file
            for file in class_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        random.shuffle(images)

        total = len(images)

        train_end = int(total * TRAIN_RATIO)
        val_end = train_end + int(total * VAL_RATIO)

        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]

        splits = {
            "train": train_images,
            "validation": val_images,
            "test": test_images,
        }

        for split_name, split_images in splits.items():

            destination = PROCESSED_DIR / split_name / class_dir.name
            destination.mkdir(parents=True, exist_ok=True)

            for image in split_images:
                shutil.copy2(
                    image,
                    destination / image.name
                )

        total_train += len(train_images)
        total_val += len(val_images)
        total_test += len(test_images)

        print(
            f"{class_dir.name}: "
            f"train={len(train_images)}, "
            f"validation={len(val_images)}, "
            f"test={len(test_images)}"
        )

    print("\n" + "=" * 50)
    print("DATASET SPLIT COMPLETE")
    print("=" * 50)
    print(f"Training images:   {total_train}")
    print(f"Validation images: {total_val}")
    print(f"Test images:       {total_test}")
    print(f"Total images:      {total_train + total_val + total_test}")


if __name__ == "__main__":
    split_dataset()