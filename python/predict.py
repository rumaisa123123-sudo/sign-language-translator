"""
MODULE 2 - LIVE DEMO: SHOW THE PREDICTED LETTER ON THE CAMERA
=============================================================
Run trainmodel.py first (it makes models/letter_model.joblib).
Then:   python predict.py
Show a letter sign to the camera. The program writes what it thinks you signed.
Each accepted letter is also written to shared/results.txt for the C# program.
Press ESC to quit.

A letter is only printed when the model gives the same answer for several
frames in a row, so it doesn't jump around.
"""

import os
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

import hand_capture as hc
from trainmodel import MODEL_PATH, normalize_hand

STABLE_FRAMES = 10   # same answer this many frames in a row = accepted
RESULTS_FILE = os.path.join(hc.SCRIPT_FOLDER, "..", "shared", "results.txt")   # NEW


def main():
    if not os.path.exists(MODEL_PATH):
        print("No model found. Run trainmodel.py first.")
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

    start_time = time.time()
    last_timestamp = -1
    last_guess = None
    same_count = 0
    accepted = ""
    sentence = ""

    open(RESULTS_FILE, "w").close()   # NEW: start with an empty file each run
    print("Running. Show a letter. ESC = quit.")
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

        guess = None
        if result.hand_landmarks:
            hand_points = result.hand_landmarks[0]
            hc.draw_hand(frame, hand_points)
            numbers = []
            for p in hand_points:
                numbers += [p.x, p.y, p.z]
            features = normalize_hand(numbers).reshape(1, -1)
            guess = model.predict(features)[0]

        # Accept a letter only when it stays the same for a few frames
        if guess is not None and guess == last_guess:
            same_count += 1
        else:
            same_count = 1 if guess is not None else 0
        last_guess = guess
        if guess is not None and same_count == STABLE_FRAMES:
            accepted = guess
            sentence += guess
            print("Letter:", guess, "  Text so far:", sentence)
            with open(RESULTS_FILE, "a") as f:     # NEW: send the letter to C#
                f.write(str(guess).lower() + "\n")

        cv2.putText(frame, f"Guess: {guess if guess else '-'}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
        cv2.putText(frame, f"Text: {sentence}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Live letter prediction", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    capture.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()