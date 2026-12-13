"""
LIVE WORD / PHRASE PREDICTION FROM THE WEBCAM
=============================================
Run train_words.py first (it makes models/word_model.joblib).
Then:   python predict_words.py

SPACE = record one sign (short countdown, then 30 frames), then the word is predicted
B     = remove the last word (writes "back")
C     = clear everything (writes "clear")
ESC   = quit

Each accepted word is written as one line to shared/word_results.txt for the C# program.
"""

import os
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

import hand_capture as hc
from words_common import FRAMES, frame_features

MODEL_PATH = os.path.join(hc.SCRIPT_FOLDER, "models", "word_model.joblib")
RESULTS_FILE = os.path.join(hc.SCRIPT_FOLDER, "..", "shared", "word_results.txt")
MIN_HAND_FRAMES = 8      # same rule as collect_words.py
MIN_CONFIDENCE = 0.40    # below this the program says "not sure" and saves nothing


def send(line):
    """Write one line for the C# program."""
    with open(RESULTS_FILE, "a") as f:
        f.write(line + "\n")


def main():
    if not os.path.exists(MODEL_PATH):
        print("No word model found. Run train_words.py first.")
        return
    model = joblib.load(MODEL_PATH)

    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("Could not open the webcam.")
        return
    if not hc.download_model_if_needed():
        capture.release()
        return
    landmarker = hc.make_landmarker()

    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    open(RESULTS_FILE, "w").close()          # start with an empty file each run

    start_time = time.time()
    last_timestamp = -1
    countdown = 0
    recording = False
    buffer = []
    sentence = []
    message = "SPACE=sign  B=back  C=clear  ESC=quit"

    print("Running. SPACE = record a sign. ESC = quit.")
    while True:
        got_frame, frame = capture.read()
        if not got_frame:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(int((time.time() - start_time) * 1000), last_timestamp + 1)
        last_timestamp = timestamp
        result = landmarker.detect_for_video(mp_image, timestamp)
        for hand in result.hand_landmarks:
            hc.draw_hand(frame, hand)

        if countdown > 0:
            countdown -= 1
            message = "GET READY..."
            if countdown == 0:
                recording = True
                buffer = []
        elif recording:
            buffer.append(frame_features(result.hand_landmarks))
            message = f"SIGN NOW {len(buffer)}/{FRAMES}"
            if len(buffer) == FRAMES:
                recording = False
                hand_frames = sum(1 for f in buffer if f.any())
                if hand_frames < MIN_HAND_FRAMES:
                    message = "Hand not visible. Try again."
                else:
                    features = np.array(buffer).flatten().reshape(1, -1)
                    probabilities = model.predict_proba(features)[0]
                    best = int(np.argmax(probabilities))
                    word = model.classes_[best]
                    confidence = probabilities[best]
                    if confidence < MIN_CONFIDENCE:
                        message = f"Not sure ({confidence * 100:.0f}%). Try again."
                    else:
                        sentence.append(word)
                        send(word)
                        message = f"Word: {word} ({confidence * 100:.0f}%)"
                        print("Word:", word, f"({confidence * 100:.0f}%)", "  Sentence:", " ".join(sentence))

        cv2.putText(frame, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Text: " + " ".join(sentence), (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Live word prediction", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if not recording and countdown == 0:
            if key == ord(" "):
                countdown = 20
            elif key == ord("b") and sentence:
                sentence.pop()
                send("back")
            elif key == ord("c"):
                sentence = []
                send("clear")

    capture.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()