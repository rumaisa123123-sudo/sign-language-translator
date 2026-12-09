"""
TURN VIDEO FILES INTO TRAINING EXAMPLES (same format as collect_words.py)
=========================================================================
Put videos in folders named after the word or phrase:
    data/videos/hello/clip1.mp4
    data/videos/thank you/clip1.mp4
Run:  python videos_to_words.py
Each video becomes ONE example saved in data/words/<word>/ (so train_words.py
trains on webcam recordings and videos together).

Tips:
  - Trim the video so it only holds the sign (no long waiting before/after).
  - The whole video is squeezed to 30 frames, so ONE sign per video.
"""

import os

import cv2
import mediapipe as mp
import numpy as np

import hand_capture as hc
from words_common import FRAMES, frame_features

VIDEO_FOLDER = os.path.join(hc.SCRIPT_FOLDER, "data", "videos")
DATA_FOLDER = os.path.join(hc.SCRIPT_FOLDER, "data", "words")
VIDEO_TYPES = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MIN_HAND_FRAMES = 8


def features_from_video(path):
    """Run MediaPipe on every frame; return a (frames, 132) array."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        return np.zeros((0, 132))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    landmarker = hc.make_landmarker()
    rows, number, last = [], 0, -1
    while True:
        got_frame, frame = capture.read()
        if not got_frame:
            break
        frame = cv2.flip(frame, 1)   # mirror it, exactly like the webcam recordings
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(int(number * 1000 / fps), last + 1)
        last = timestamp
        result = landmarker.detect_for_video(mp_image, timestamp)
        rows.append(frame_features(result.hand_landmarks))
        number += 1
    capture.release()
    landmarker.close()
    return np.array(rows)


def squeeze_to_frames(rows):
    positions = np.linspace(0, len(rows) - 1, FRAMES).round().astype(int)
    return rows[positions]


def main():
    if not os.path.isdir(VIDEO_FOLDER):
        print("Folder not found:", VIDEO_FOLDER)
        print("Make it and add folders like data/videos/hello/clip1.mp4")
        return
    if not hc.download_model_if_needed():
        return
    saved, skipped = {}, 0
    for word in sorted(os.listdir(VIDEO_FOLDER)):
        folder = os.path.join(VIDEO_FOLDER, word)
        if not os.path.isdir(folder):
            continue
        label = word.strip().lower()
        out_folder = os.path.join(DATA_FOLDER, label)
        os.makedirs(out_folder, exist_ok=True)
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(VIDEO_TYPES):
                continue
            out_path = os.path.join(out_folder, f"video_{os.path.splitext(name)[0]}.npy")
            if os.path.exists(out_path):
                continue                      # already done, skip
            print(f"Reading {label} / {name} ...")
            rows = features_from_video(os.path.join(folder, name))
            if len(rows) == 0 or sum(1 for r in rows if r.any()) < MIN_HAND_FRAMES:
                print("   no hand found, skipped")
                skipped += 1
                continue
            np.save(out_path, squeeze_to_frames(rows))
            saved[label] = saved.get(label, 0) + 1
    print("\nDone. Saved:", saved if saved else "nothing", " Skipped:", skipped)


if __name__ == "__main__":
    main()