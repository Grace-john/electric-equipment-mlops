from pathlib import Path
from PIL import Image

RAW_DIR = Path("data/raw/electronic-component-dataset")
CLEAN_DIR = Path("data/processed/clean")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

cleaned = 0
failed = 0

for image_path in RAW_DIR.rglob("*"):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    # Preserve the class name
    relative_path = image_path.relative_to(RAW_DIR)

    # The dataset has structure:
    # class/class/image.jpg
    # We want:
    # clean/class/image.jpg
    parts = relative_path.parts

    if len(parts) < 2:
        continue

    class_name = parts[0]
    output_dir = CLEAN_DIR / class_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{image_path.stem}.jpg"

    try:
        with Image.open(image_path) as image:

            # Convert grayscale/RGBA/etc. to standard RGB
            image = image.convert("RGB")

            # Verify the image
            image.verify()

        # Re-open after verify()
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image.save(output_path, "JPEG", quality=95)

        cleaned += 1

    except Exception as e:
        failed += 1
        print(f"FAILED: {image_path}")
        print(f"Reason: {e}")

print("=" * 60)
print("DATASET CLEANING COMPLETE")
print("=" * 60)
print(f"Successfully cleaned: {cleaned}")
print(f"Failed images:        {failed}")
print(f"Total processed:      {cleaned + failed}")
print("=" * 60)