import os
import time

import cv2
import mediapipe as mp
import numpy as np

import hand_capture as hc
from words_common import FRAMES, frame_features

WORDS = ["hello", "how", "you", "nice", "meet" , "Thank you" ,"Yes " , "No" , "Please" , "My name" ]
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

    for w in WORDS:
        os.makedirs(os.path.join(DATA_FOLDER, w), exist_ok=True)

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
                n = len(os.listdir(folder))
                np.save(os.path.join(folder, f"{PREFIX}_{n}.npy"), np.array(buffer))
                recording = False
        else:
            msg = "SPACE=record  N=next  P=previous  ESC=quit"

        cv2.putText(frame, f"Word: {word.upper()}  saved: {len(os.listdir(folder))}",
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