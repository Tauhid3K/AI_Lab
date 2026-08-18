"""
Problem 8: Simple RNN for Sequential Data
Task: Character-level text generation
Framework: TensorFlow / Keras

Run:
    python problem_08_simple_rnn.py

Optional:
    python problem_08_simple_rnn.py --epochs 100 --generate-length 120
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN


DEFAULT_TEXT = """
machine learning is interesting.
deep learning is powerful.
artificial intelligence is changing the world.
recurrent neural networks can learn sequences.
"""


def prepare_data(text, sequence_length):
    chars = sorted(set(text))
    char_to_index = {char: i for i, char in enumerate(chars)}
    index_to_char = {i: char for i, char in enumerate(chars)}

    x_sequences = []
    y_targets = []

    for i in range(len(text) - sequence_length):
        sequence = text[i : i + sequence_length]
        target = text[i + sequence_length]

        x_sequences.append([char_to_index[c] for c in sequence])
        y_targets.append(char_to_index[target])

    x = np.array(x_sequences)
    y = np.array(y_targets)

    x = tf.keras.utils.to_categorical(x, num_classes=len(chars))

    return x, y, chars, char_to_index, index_to_char


def build_model(sequence_length, vocab_size):
    model = Sequential([
        tf.keras.Input(shape=(sequence_length, vocab_size)),
        SimpleRNN(64),
        Dense(vocab_size, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def generate_text(
    model,
    seed,
    generate_length,
    sequence_length,
    vocab_size,
    char_to_index,
    index_to_char,
):
    generated = seed
    current = seed

    for _ in range(generate_length):
        encoded = [char_to_index[c] for c in current]
        encoded = tf.keras.utils.to_categorical(encoded, num_classes=vocab_size)
        encoded = np.expand_dims(encoded, axis=0)

        prediction = model.predict(encoded, verbose=0)[0]
        next_index = int(np.argmax(prediction))
        next_char = index_to_char[next_index]

        generated += next_char
        current = current[1:] + next_char

    return generated


def main():
    parser = argparse.ArgumentParser(description="Character-level Simple RNN.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--sequence-length", type=int, default=10)
    parser.add_argument("--generate-length", type=int, default=100)
    parser.add_argument("--seed", default="machine le")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    tf.random.set_seed(42)
    np.random.seed(42)

    text = DEFAULT_TEXT.lower()
    sequence_length = args.sequence_length

    x, y, chars, char_to_index, index_to_char = prepare_data(
        text, sequence_length
    )

    if len(args.seed) != sequence_length:
        raise ValueError(
            f"Seed must contain exactly {sequence_length} characters. "
            f"Current seed length is {len(args.seed)}."
        )

    unknown = [c for c in args.seed if c not in char_to_index]
    if unknown:
        raise ValueError(f"Seed contains characters not in training text: {unknown}")

    print("Unique characters:", len(chars))
    print("Training sequences:", len(x))

    model = build_model(sequence_length, len(chars))
    model.summary()

    history = model.fit(
        x,
        y,
        epochs=args.epochs,
        verbose=1,
    )

    generated = generate_text(
        model=model,
        seed=args.seed,
        generate_length=args.generate_length,
        sequence_length=sequence_length,
        vocab_size=len(chars),
        char_to_index=char_to_index,
        index_to_char=index_to_char,
    )

    print("\nGenerated text:")
    print("-" * 60)
    print(generated)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(history.history["loss"])
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Simple RNN Training Loss")
    plt.tight_layout()
    plt.savefig(output_dir / "problem_08_rnn_loss.png", dpi=150)
    plt.close()

    (output_dir / "problem_08_generated_text.txt").write_text(
        generated,
        encoding="utf-8",
    )
    model.save(output_dir / "problem_08_simple_rnn_model.keras")

    print(f"\nOutputs saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
