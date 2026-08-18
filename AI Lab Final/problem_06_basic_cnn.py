"""
Problem 6: Basic CNN Architecture
Dataset: Fashion-MNIST
Framework: TensorFlow / Keras

Tasks covered:
1. Build a CNN with convolution, pooling, and dense layers.
2. Train on Fashion-MNIST.
3. Compare CNN performance with an MLP.

Run:
    python problem_06_basic_cnn.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D


def build_cnn():
    model = Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mlp():
    model = Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_accuracy_plot(history, output_path):
    plt.figure()
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Basic CNN Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train and compare CNN and MLP.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--mlp-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    tf.random.set_seed(42)

    print("Loading Fashion-MNIST...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train[..., None]
    x_test = x_test[..., None]

    cnn = build_cnn()
    print("\nCNN Architecture:")
    cnn.summary()

    cnn_history = cnn.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.2,
        verbose=1,
    )

    cnn_loss, cnn_accuracy = cnn.evaluate(x_test, y_test, verbose=0)

    print("\nTraining MLP for comparison...")
    mlp = build_mlp()
    mlp.fit(
        x_train,
        y_train,
        epochs=args.mlp_epochs,
        batch_size=args.batch_size,
        validation_split=0.2,
        verbose=1,
    )
    mlp_loss, mlp_accuracy = mlp.evaluate(x_test, y_test, verbose=0)

    print("\nFinal Comparison")
    print("-" * 40)
    print(f"CNN Test Loss      : {cnn_loss:.4f}")
    print(f"CNN Test Accuracy  : {cnn_accuracy:.4f}")
    print(f"MLP Test Loss      : {mlp_loss:.4f}")
    print(f"MLP Test Accuracy  : {mlp_accuracy:.4f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_accuracy_plot(cnn_history, output_dir / "problem_06_cnn_accuracy.png")
    cnn.save(output_dir / "problem_06_cnn_model.keras")
    mlp.save(output_dir / "problem_06_mlp_comparison_model.keras")

    print(f"\nFiles saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
