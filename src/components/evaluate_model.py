from pathlib import Path
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

TEST_DIR = Path("data/processed/test")
MODEL_PATH = Path("models/electronic_component_model.keras")
CLASS_NAMES_PATH = Path("models/class_names.json")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32


# --------------------------------------------------
# Load model
# --------------------------------------------------

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# --------------------------------------------------
# Load class names
# --------------------------------------------------

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = json.load(file)

print(f"Number of classes: {len(class_names)}")


# --------------------------------------------------
# Load test dataset
# --------------------------------------------------

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

print(f"Test images: {len(test_dataset.file_paths)}")


# --------------------------------------------------
# Evaluate loss and accuracy
# --------------------------------------------------

test_loss, test_accuracy = model.evaluate(test_dataset, verbose=1)

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


# --------------------------------------------------
# Generate predictions
# --------------------------------------------------

y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)


# --------------------------------------------------
# Accuracy
# --------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)

print("\nCalculated Accuracy:")
print(f"{accuracy * 100:.2f}%")


# --------------------------------------------------
# Classification report
# --------------------------------------------------

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
)


# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_true, y_pred)

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)