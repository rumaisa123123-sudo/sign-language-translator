"""
RECORD WORDS / PHRASES FROM THE WEBCAM
SPACE = record one example (after a short countdown), N = next word, P = previous, ESC = quit.
Each example is saved as a small .npy file in data/words/<word>/.
"""
import os
import time

import cv2
import mediapipe as mp
import numpy as np

import hand_capture as hc
from words_common import FRAMES, frame_features

<<<<<<< HEAD
WORDS = ["hello", "how", "you", "nice", "meet"]
=======
WORDS = ["hello", "how", "you", "nice", "meet", "thank you", "yes", "no", "please", "my name"]
WORDS = [w.strip().lower() for w in WORDS]   # no stray spaces or capitals in folder names
MIN_HAND_FRAMES = 8                          # a recording with fewer hand frames is thrown away
>>>>>>> d5047e65b1a7f43eaa2dd3f91b12ebbdd92832d7
PREFIX = "yourname"          # each teammate changes this to their own name
DATA_FOLDER = os.path.join(hc.SCRIPT_FOLDER, "data", "words")


def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("Could not open the webcam.")
        return
    if not hc.download_model_if_needed():
        capture.release()
        return
    landmarker = hc.make_landmarker()

    saved_count = {}
    for w in WORDS:
        os.makedirs(os.path.join(DATA_FOLDER, w), exist_ok=True)
        saved_count[w] = len([f for f in os.listdir(os.path.join(DATA_FOLDER, w)) if f.endswith(".npy")])

    start_time = time.time()
    last_timestamp = -1
    index = 0
    countdown = 0
    recording = False
    buffer = []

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

        word = WORDS[index]
        folder = os.path.join(DATA_FOLDER, word)

        if countdown > 0:
            countdown -= 1
            msg = "GET READY..."
            if countdown == 0:
                recording = True
                buffer = []
        elif recording:
            buffer.append(frame_features(result.hand_landmarks))
            msg = f"RECORDING {len(buffer)}/{FRAMES}"
            if len(buffer) == FRAMES:
                recording = False
                hand_frames = sum(1 for f in buffer if f.any())
                if hand_frames < MIN_HAND_FRAMES:
                    print("Not saved: your hand was not visible. Try again.")
                else:
                    name = f"{PREFIX}_{int(time.time() * 1000)}.npy"   # a new name every time
                    np.save(os.path.join(folder, name), np.array(buffer))
                    saved_count[word] = saved_count.get(word, 0) + 1
        else:
            msg = "SPACE=record  N=next  P=previous  ESC=quit"

        cv2.putText(frame, f"Word: {word.upper()}  saved: {saved_count[word]}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, msg, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Module 2 - Record words", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if not recording and countdown == 0:
            if key == ord(" "):
                countdown = 20
            elif key == ord("n"):
                index = (index + 1) % len(WORDS)
            elif key == ord("p"):
                index = (index - 1) % len(WORDS)

    capture.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()