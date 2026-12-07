import glob
import os
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(SCRIPT_FOLDER, "data", "words")
MODEL_PATH = os.path.join(SCRIPT_FOLDER, "models", "word_model.joblib")

X, y = [], []
for path in glob.glob(os.path.join(DATA_FOLDER, "*", "*.npy")):
    X.append(np.load(path).flatten())
    y.append(os.path.basename(os.path.dirname(path)))

if len(set(y)) < 2:
    raise SystemExit("Record at least 2 different words first.")

print("Samples per word:", dict(Counter(y)))
X, y = np.array(X), np.array(y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)
print(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)) * 100:.1f}%")

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(model, MODEL_PATH)
print("Saved to", MODEL_PATH)