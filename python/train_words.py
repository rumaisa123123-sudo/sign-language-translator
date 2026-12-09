"""
TRAIN THE WORD / PHRASE MODEL
Reads data/words/<word>/*.npy (from collect_words.py and videos_to_words.py),
trains a Random Forest, prints the accuracy, saves a confusion matrix picture
in ../results/ and the model in models/word_model.joblib.
Run:  python train_words.py
"""

import glob
import os
from collections import Counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(SCRIPT_FOLDER, "data", "words")
MODEL_PATH = os.path.join(SCRIPT_FOLDER, "models", "word_model.joblib")
RESULTS_FOLDER = os.path.join(SCRIPT_FOLDER, "..", "results")


def main():
    X, y = [], []
    for path in glob.glob(os.path.join(DATA_FOLDER, "*", "*.npy")):
        X.append(np.load(path).flatten())
        y.append(os.path.basename(os.path.dirname(path)).strip().lower())

    if len(set(y)) < 2:
        print("Record at least 2 different words first.")
        return

    counts = Counter(y)
    print("Samples per word:", dict(sorted(counts.items())))
    few = [w for w, c in counts.items() if c < 10]
    if few:
        print("Warning: under 10 samples (record more):", ", ".join(sorted(few)))
    X, y = np.array(X), np.array(y)

    # Keep some data hidden for a fair test. The test part must have at least
    # one sample of every word, so we make it big enough.
    n_words = len(counts)
    test_size = max(0.2, n_words / len(y))
    if counts.most_common()[-1][1] < 2 or test_size > 0.5:
        print("\nNot enough samples to test fairly (need 2+ per word, ideally 20+).")
        print("Training on everything so you still get a model, but no accuracy score.")
        model = RandomForestClassifier(n_estimators=300, random_state=42).fit(X, y)
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y)
        model = RandomForestClassifier(n_estimators=300, random_state=42)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        print(f"\nTrained on {len(X_train)}, tested on {len(X_test)}.")
        print(f"Accuracy: {accuracy * 100:.1f}%")

        os.makedirs(RESULTS_FOLDER, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 8))
        ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, cmap="Blues",
                                                colorbar=False, xticks_rotation=45)
        ax.set_title(f"Words - confusion matrix (accuracy {accuracy * 100:.1f}%)")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_FOLDER, "words_confusion_matrix.png"))
        plt.close()

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Saved to", MODEL_PATH)


if __name__ == "__main__":
    main()