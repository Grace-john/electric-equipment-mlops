from pathlib import Path
import json

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


# --------------------------------------------------
# Configuration
# --------------------------------------------------

TRAIN_DIR = Path("data/processed/train")
VAL_DIR = Path("data/processed/validation")

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "electronic_component_model.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# --------------------------------------------------
# Get class names
# --------------------------------------------------

class_names = train_dataset.class_names
num_classes = len(class_names)

print("\nClasses:")
for index, class_name in enumerate(class_names):
    print(index, class_name)

print(f"\nNumber of classes: {num_classes}")


# --------------------------------------------------
# Improve input pipeline performance
# --------------------------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
validation_dataset = validation_dataset.prefetch(AUTOTUNE)


# --------------------------------------------------
# Data augmentation
# --------------------------------------------------

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])


# --------------------------------------------------
# MobileNetV2 base model
# --------------------------------------------------

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)


base_model.trainable = True
# Freeze the early layers and fine-tune only the later layers
for layer in base_model.layers[:-30]:
    layer.trainable = False


# --------------------------------------------------
# Build model
# --------------------------------------------------

inputs = layers.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

# MobileNetV2 expects inputs scaled to [-1, 1]
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.2)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)


# --------------------------------------------------
# Compile
# --------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)


# --------------------------------------------------
# Train
# --------------------------------------------------

model.summary()

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=[
    tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)
    ]
)


# --------------------------------------------------
# Save model
# --------------------------------------------------

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model.save(MODEL_PATH)

print(f"\nModel saved to: {MODEL_PATH}")


# --------------------------------------------------
# Save class names
# --------------------------------------------------

CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

with open(CLASS_NAMES_PATH, "w") as file:
    json.dump(class_names, file, indent=4)

print(f"Class names saved to: {CLASS_NAMES_PATH}")