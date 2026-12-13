import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist

SEED = 42
MODEL_PATH = os.path.join("models", "digit_recognizer_model.keras")


def build_model() -> tf.keras.Model:
    return models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        # Light augmentation: real uploads are never perfectly centred or upright.
        layers.RandomRotation(0.08, seed=SEED),
        layers.RandomTranslation(0.1, 0.1, seed=SEED),
        layers.RandomZoom(0.1, seed=SEED),
        layers.Conv2D(32, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])


def train_digit_model(epochs: int = 20):
    tf.keras.utils.set_random_seed(SEED)

    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = (x_train / 255.0).astype("float32")[..., None]
    x_test = (x_test / 255.0).astype("float32")[..., None]

    # Hold out a validation set from TRAINING data. The previous version used
    # the test set as validation_data, so the reported "test accuracy" had
    # already been looked at during training.
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(x_train))
    val_idx, tr_idx = idx[:6000], idx[6000:]
    x_val, y_val = x_train[val_idx], y_train[val_idx]
    x_tr, y_tr = x_train[tr_idx], y_train[tr_idx]

    model = build_model()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    print(f"Training (up to {epochs} epochs, early stopping on validation accuracy)...")
    history = model.fit(x_tr, y_tr, epochs=epochs, batch_size=128,
                        validation_data=(x_val, y_val), callbacks=callbacks)

    # Touch the test set exactly once, at the end.
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"\nFinal test accuracy (untouched test set): {test_acc:.4f}")

    with open("results.json", "w") as f:
        json.dump({"test_accuracy": round(float(test_acc), 4),
                   "test_loss": round(float(test_loss), 4),
                   "epochs_run": len(history.history["loss"])}, f, indent=2)

    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("Accuracy")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.title("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_metrics.png")
    print("Training plots saved as 'training_metrics.png'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the MNIST digit recognizer")
    parser.add_argument("--epochs", type=int, default=20)
    train_digit_model(parser.parse_args().epochs)
