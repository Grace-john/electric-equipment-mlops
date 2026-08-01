from pathlib import Path
from PIL import Image

# Dataset location
DATASET_DIR = Path("data/raw/electronic-component-dataset")

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def validate_dataset():
    if not DATASET_DIR.exists():
        print(f"Dataset not found: {DATASET_DIR}")
        return

    class_dirs = sorted(
        [directory for directory in DATASET_DIR.iterdir() if directory.is_dir()]
    )

    print(f"Number of classes: {len(class_dirs)}")
    print("-" * 50)

    total_images = 0
    corrupted_images = []

    for class_dir in class_dirs:
        image_files = [
            file
            for file in class_dir.rglob("*")
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"{class_dir.name}: {len(image_files)} images")

        total_images += len(image_files)

        # Check whether images can actually be opened
        for image_file in image_files:
            try:
                with Image.open(image_file) as image:
                    image.verify()
            except Exception:
                corrupted_images.append(image_file)

    print("-" * 50)
    print(f"Total images: {total_images}")
    print(f"Corrupted images: {len(corrupted_images)}")

    if corrupted_images:
        print("\nCorrupted files:")
        for image in corrupted_images:
            print(image)


if __name__ == "__main__":
    validate_dataset()