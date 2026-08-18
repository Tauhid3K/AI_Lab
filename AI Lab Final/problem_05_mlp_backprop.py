"""
Problem 5: Multilayer Perceptron (MLP) with Backpropagation
Dataset: MNIST
Framework: TensorFlow / Keras

Run:
    python problem_05_mlp_backprop.py

Optional:
    python problem_05_mlp_backprop.py --epochs 5 --batch-size 64
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Flatten


def build_model():
    model = Sequential([
        tf.keras.Input(shape=(28, 28)),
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


def save_training_plots(history, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MLP Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "problem_05_loss.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("MLP Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "problem_05_accuracy.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train an MLP on MNIST.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    tf.random.set_seed(42)

    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    print("Training samples:", x_train.shape[0])
    print("Testing samples :", x_test.shape[0])

    model = build_model()
    model.summary()

    print("\nTraining MLP. Backpropagation is performed automatically by TensorFlow.")
    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.2,
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    print(f"\nTest Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_accuracy:.4f}")

    output_dir = Path(args.output_dir)
    save_training_plots(history, output_dir)
    model.save(output_dir / "problem_05_mlp_model.keras")

    print(f"\nPlots and model saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
