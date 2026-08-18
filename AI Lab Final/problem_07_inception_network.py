"""
Problem 7: Advanced CNN - Inception Network
Dataset: Fashion-MNIST
Framework: TensorFlow / Keras

Tasks covered:
1. Construct Inception modules with multiple convolution filter sizes.
2. Analyze model size and accuracy.
3. Visualize feature maps.

Run:
    python problem_07_inception_network.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Concatenate,
    Conv2D,
    Dense,
    Flatten,
    Input,
    MaxPooling2D,
)


def inception_module(x, name):
    branch1 = Conv2D(
        32, (1, 1), padding="same", activation="relu", name=f"{name}_1x1"
    )(x)

    branch2 = Conv2D(
        32, (1, 1), padding="same", activation="relu", name=f"{name}_3x3_reduce"
    )(x)
    branch2 = Conv2D(
        64, (3, 3), padding="same", activation="relu", name=f"{name}_3x3"
    )(branch2)

    branch3 = Conv2D(
        16, (1, 1), padding="same", activation="relu", name=f"{name}_5x5_reduce"
    )(x)
    branch3 = Conv2D(
        32, (5, 5), padding="same", activation="relu", name=f"{name}_5x5"
    )(branch3)

    branch4 = MaxPooling2D(
        (3, 3), strides=(1, 1), padding="same", name=f"{name}_pool"
    )(x)
    branch4 = Conv2D(
        32, (1, 1), padding="same", activation="relu", name=f"{name}_pool_proj"
    )(branch4)

    return Concatenate(name=f"{name}_concat")(
        [branch1, branch2, branch3, branch4]
    )


def build_model():
    inputs = Input(shape=(28, 28, 1), name="input_image")

    x = Conv2D(
        32, (3, 3), padding="same", activation="relu", name="initial_conv"
    )(inputs)

    x = inception_module(x, "inception_1")
    x = MaxPooling2D((2, 2), name="pool_1")(x)

    x = inception_module(x, "inception_2")
    x = MaxPooling2D((2, 2), name="pool_2")(x)

    x = Flatten()(x)
    x = Dense(128, activation="relu")(x)
    outputs = Dense(10, activation="softmax")(x)

    model = Model(inputs, outputs, name="SimpleInceptionNetwork")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def visualize_feature_maps(model, sample, output_path):
    feature_model = Model(
        inputs=model.input,
        outputs=model.get_layer("initial_conv").output,
    )

    feature_maps = feature_model.predict(sample, verbose=0)
    number_to_show = min(8, feature_maps.shape[-1])

    plt.figure(figsize=(12, 6))
    for i in range(number_to_show):
        plt.subplot(2, 4, i + 1)
        plt.imshow(feature_maps[0, :, :, i], cmap="gray")
        plt.title(f"Map {i + 1}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train an Inception-style CNN.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    tf.random.set_seed(42)

    print("Loading Fashion-MNIST...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train[..., None]
    x_test = x_test[..., None]

    model = build_model()
    model.summary()

    print(f"\nTotal trainable/non-trainable parameters: {model.count_params():,}")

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
    output_dir.mkdir(parents=True, exist_ok=True)

    visualize_feature_maps(
        model,
        x_test[:1],
        output_dir / "problem_07_feature_maps.png",
    )

    plt.figure()
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Inception Network Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "problem_07_accuracy.png", dpi=150)
    plt.close()

    model.save(output_dir / "problem_07_inception_model.keras")

    print(f"\nFeature maps, plot, and model saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
