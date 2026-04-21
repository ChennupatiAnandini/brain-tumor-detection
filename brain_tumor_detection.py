"""
Brain Tumor Detection using Convolutional Neural Network (CNN)
Dataset: Brain MRI Images for Brain Tumor Detection
         https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS      = 20
DATA_DIR    = "data/"          # expects data/yes/ and data/no/ subfolders
MODEL_PATH  = "brain_tumor_model.h5"

# ─────────────────────────────────────────────
# 2. DATA LOADING & AUGMENTATION
# ─────────────────────────────────────────────
def build_data_generators(data_dir):
    """Load images, apply augmentation, split into train/validation sets."""

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        validation_split=0.2        # 80% train, 20% validation
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",        # tumor (yes=1) or no tumor (no=0)
        subset="training",
        seed=42
    )

    val_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        seed=42
    )

    return train_gen, val_gen


# ─────────────────────────────────────────────
# 3. MODEL ARCHITECTURE
# ─────────────────────────────────────────────
def build_model():
    """
    CNN architecture:
      - 3 convolutional blocks (Conv2D → BatchNorm → MaxPool → Dropout)
      - Flatten → Dense → Dropout → Binary output
    """
    model = keras.Sequential([

        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      input_shape=(*IMG_SIZE, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid")   # binary output
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ─────────────────────────────────────────────
# 4. TRAINING
# ─────────────────────────────────────────────
def train(model, train_gen, val_gen):
    """Train with early stopping and learning rate reduction on plateau."""

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy", save_best_only=True
        )
    ]

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks
    )

    return history


# ─────────────────────────────────────────────
# 5. EVALUATION & PLOTS
# ─────────────────────────────────────────────
def plot_history(history):
    """Plot training vs validation accuracy and loss."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"],    label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
    axes[0].set_title("Accuracy over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"],    label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Loss over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.show()
    print("Plot saved to training_history.png")


def predict_single_image(model, image_path):
    """Run inference on a single MRI image."""

    img = keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
    img_array = keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    label = "TUMOR DETECTED" if prediction >= 0.5 else "NO TUMOR"
    confidence = prediction if prediction >= 0.5 else 1 - prediction

    print(f"Prediction : {label}")
    print(f"Confidence : {confidence * 100:.1f}%")
    return label, confidence


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Brain Tumor Detection ===\n")

    # Build data generators
    train_gen, val_gen = build_data_generators(DATA_DIR)
    print(f"Training samples   : {train_gen.samples}")
    print(f"Validation samples : {val_gen.samples}")
    print(f"Classes            : {train_gen.class_indices}\n")

    # Build and summarise model
    model = build_model()
    model.summary()

    # Train
    print("\nStarting training...\n")
    history = train(model, train_gen, val_gen)

    # Evaluate
    val_loss, val_accuracy = model.evaluate(val_gen)
    print(f"\nValidation Accuracy : {val_accuracy * 100:.2f}%")
    print(f"Validation Loss     : {val_loss:.4f}")

    # Plot
    plot_history(history)
    print(f"\nModel saved to {MODEL_PATH}")
