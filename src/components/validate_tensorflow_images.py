from pathlib import Path
import tensorflow as tf

DATASET_DIR = Path("data/processed")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

bad_files = []
total = 0

for image_path in DATASET_DIR.rglob("*"):
    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    total += 1

    try:
        image_bytes = tf.io.read_file(str(image_path))

        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False
        )

        # Force TensorFlow to actually evaluate the image
        _ = image.numpy()

    except Exception as e:
        bad_files.append((image_path, str(e)))


# ADD THESE LINES AT THE END
print("=" * 60)
print(f"Total raw images checked: {total}")
print(f"TensorFlow-invalid images: {len(bad_files)}")
print("=" * 60)

if bad_files:
    print(f"First 5 problematic files:")
    for path, error in bad_files[:5]:
        print(path)