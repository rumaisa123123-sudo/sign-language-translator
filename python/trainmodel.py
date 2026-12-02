"""
MODULE 2 - STEPS 2, 3, 4: LOOK AT THE DATA, TRAIN, TEST, SAVE
=============================================================
What this program does:
  1. Reads every CSV in data/landmarks/ (letters.csv, letters_amina.csv, ...).
  2. Shows how many samples each letter has.
  3. Turns the 21 points into "features" the model can learn from.
  4. Trains a Random Forest model and tests it on data it has never seen.
  5. Saves a confusion matrix picture into ../results/ and the model into models/.

How to run:   python train_model.py
"""

import glob
import os

import joblib
import matplotlib
matplotlib.use("Agg")                      # draw pictures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(SCRIPT_FOLDER, "data", "landmarks")
MODEL_PATH = os.path.join(SCRIPT_FOLDER, "models", "letter_model.joblib")
RESULTS_FOLDER = os.path.join(SCRIPT_FOLDER, "..", "results")


def normalize_hand(points):
    """
    points = list of 63 numbers (x0,y0,z0, x1,y1,z1, ... x20,y20,z20).

    Problem: the same sign gives different numbers if your hand is in a
    different place or closer to the camera.
    Fix 1: subtract the wrist (point 0) so the wrist is always at (0,0,0).
    Fix 2: divide by the biggest number so the hand size doesn't matter.
    """
    p = np.array(points, dtype=float).reshape(21, 3)
    p = p - p[0]
    biggest = np.max(np.abs(p))
    if biggest > 0:
        p = p / biggest
    return p.flatten()


def load_data():
    files = glob.glob(os.path.join(DATA_FOLDER, "*.csv"))
    if not files:
        print("No CSV files found in", DATA_FOLDER)
        print("Run capture_dataset.py first and save some letters.")
        return None
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"Loaded {len(table)} samples from {len(files)} file(s).")
    return table


def main():
    table = load_data()
    if table is None:
        return

    # ---- Step 2: look at the data
    counts = table["label"].value_counts().sort_index()
    print("\nSamples per letter:")
    print(counts.to_string())
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    counts.plot(kind="bar", title="Samples per letter", xlabel="Letter", ylabel="Samples")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, "samples_per_letter.png"))
    plt.close()

    too_few = counts[counts < 10]
    if len(too_few) > 0:
        print("\nWarning: these letters have under 10 samples:", ", ".join(too_few.index))

    # ---- Step 3: features and labels
    point_columns = [c for c in table.columns if c != "label"]
    X = np.array([normalize_hand(row) for row in table[point_columns].values])
    y = table["label"].values

    if len(set(y)) < 2:
        print("\nNeed at least 2 different letters to train. Record more letters first.")
        return

    # Keep 20% of the data hidden for testing (a fair exam for the model)
    can_stratify = counts.min() >= 2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if can_stratify else None
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # ---- Step 4: test it
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nTrained on {len(X_train)} samples, tested on {len(X_test)} samples.")
    print(f"Accuracy: {accuracy * 100:.1f}%")

    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix (accuracy {accuracy * 100:.1f}%)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, "confusion_matrix.png"))
    plt.close()

    # ---- Save the model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("\nModel saved to:", MODEL_PATH)
    print("Pictures saved in:", os.path.abspath(RESULTS_FOLDER))


if __name__ == "__main__":
    main()