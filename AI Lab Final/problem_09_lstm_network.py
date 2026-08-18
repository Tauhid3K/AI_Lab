"""
Problem 9: Long Short-Term Memory (LSTM) Network
Task: IMDB sentiment classification and comparison with Simple RNN
Framework: TensorFlow / Keras

Run:
    python problem_09_lstm_network.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, SimpleRNN


def build_lstm(vocab_size, max_length):
    model = Sequential([
        tf.keras.Input(shape=(max_length,)),
        Embedding(input_dim=vocab_size, output_dim=64),
        LSTM(64),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_simple_rnn(vocab_size, max_length):
    model = Sequential([
        tf.keras.Input(shape=(max_length,)),
        Embedding(input_dim=vocab_size, output_dim=64),
        SimpleRNN(64),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Compare LSTM and Simple RNN on IMDB sentiment data."
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    tf.random.set_seed(42)

    print("Loading IMDB dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(
        num_words=args.vocab_size
    )

    x_train = tf.keras.utils.pad_sequences(
        x_train,
        maxlen=args.max_length,
    )
    x_test = tf.keras.utils.pad_sequences(
        x_test,
        maxlen=args.max_length,
    )

    print("\nTraining LSTM model...")
    lstm_model = build_lstm(args.vocab_size, args.max_length)
    lstm_model.summary()

    lstm_history = lstm_model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.2,
        verbose=1,
    )

    lstm_loss, lstm_accuracy = lstm_model.evaluate(
        x_test,
        y_test,
        verbose=0,
    )

    print("\nTraining Simple RNN model for comparison...")
    rnn_model = build_simple_rnn(args.vocab_size, args.max_length)

    rnn_history = rnn_model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.2,
        verbose=1,
    )

    rnn_loss, rnn_accuracy = rnn_model.evaluate(
        x_test,
        y_test,
        verbose=0,
    )

    print("\nFinal Comparison")
    print("-" * 45)
    print(f"LSTM Test Loss       : {lstm_loss:.4f}")
    print(f"LSTM Test Accuracy   : {lstm_accuracy:.4f}")
    print(f"Simple RNN Test Loss : {rnn_loss:.4f}")
    print(f"Simple RNN Accuracy  : {rnn_accuracy:.4f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(lstm_history.history["val_accuracy"], label="LSTM Validation Accuracy")
    plt.plot(rnn_history.history["val_accuracy"], label="RNN Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("LSTM vs Simple RNN")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "problem_09_lstm_vs_rnn.png", dpi=150)
    plt.close()

    lstm_model.save(output_dir / "problem_09_lstm_model.keras")
    rnn_model.save(output_dir / "problem_09_rnn_comparison_model.keras")

    print(f"\nOutputs saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
