"""
Problem 10: AI-Based Real-World Project
Project: Student Performance Prediction
Algorithm: Random Forest Classifier

Run:
    python problem_10_ai_project.py

Optional prediction:
    python problem_10_ai_project.py --study-hours 5 --attendance 85 \
        --previous-marks 70 --assignment-score 75 --sleep-hours 7
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def create_dataset():
    data = {
        "StudyHours": [2, 5, 1, 6, 4, 7, 3, 8, 2, 6, 1, 5, 4, 7, 3, 8, 6, 2, 5, 7],
        "Attendance": [60, 80, 50, 90, 75, 95, 65, 92, 55, 85, 45, 78, 70, 96, 68, 94, 82, 58, 76, 91],
        "PreviousMarks": [45, 65, 35, 80, 60, 85, 50, 90, 40, 75, 30, 67, 58, 88, 52, 92, 73, 42, 64, 86],
        "AssignmentScore": [50, 70, 40, 85, 65, 90, 55, 92, 45, 80, 35, 70, 62, 90, 58, 95, 78, 48, 69, 88],
        "SleepHours": [5, 7, 4, 7, 6, 8, 6, 7, 5, 7, 4, 6, 6, 8, 5, 7, 6, 5, 7, 8],
        "Result": [0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1],
    }
    return pd.DataFrame(data)


def train_model(df):
    x = df.drop("Result", axis=1)
    y = df["Result"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)

    print("Model Evaluation")
    print("-" * 40)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Fail", "Pass"],
            zero_division=0,
        )
    )

    return model


def predict_student(
    model,
    study_hours,
    attendance,
    previous_marks,
    assignment_score,
    sleep_hours,
):
    student = pd.DataFrame(
        {
            "StudyHours": [study_hours],
            "Attendance": [attendance],
            "PreviousMarks": [previous_marks],
            "AssignmentScore": [assignment_score],
            "SleepHours": [sleep_hours],
        }
    )

    prediction = int(model.predict(student)[0])
    probabilities = model.predict_proba(student)[0]

    label = "PASS" if prediction == 1 else "AT RISK OF FAILING"

    print("\nStudent Prediction")
    print("-" * 40)
    print(f"Prediction       : {label}")
    print(f"Probability Fail : {probabilities[0]:.4f}")
    print(f"Probability Pass : {probabilities[1]:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="AI-based Student Performance Prediction project."
    )
    parser.add_argument("--study-hours", type=float, default=5)
    parser.add_argument("--attendance", type=float, default=85)
    parser.add_argument("--previous-marks", type=float, default=70)
    parser.add_argument("--assignment-score", type=float, default=75)
    parser.add_argument("--sleep-hours", type=float, default=7)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    df = create_dataset()

    print("Dataset:")
    print(df.to_string(index=False))
    print()

    model = train_model(df)

    predict_student(
        model,
        study_hours=args.study_hours,
        attendance=args.attendance,
        previous_marks=args.previous_marks,
        assignment_score=args.assignment_score,
        sleep_hours=args.sleep_hours,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_dir / "problem_10_student_data.csv", index=False)
    joblib.dump(model, output_dir / "problem_10_random_forest.joblib")

    print(f"\nDataset and trained model saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
