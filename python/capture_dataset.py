"""
MODULE 2 - STEP 1: BUILD YOUR OWN DATASET
=========================================
Show a sign to the camera, then tell the program which letter it is.
Each saved sample = the 21 hand points + the label (the letter).

Keys:
  A to Z   -> save ONE sample for that letter (hold the key to save many)
  SPACE    -> auto-save mode ON/OFF (saves the last letter you pressed, again and again)
  ESC      -> quit   (Q is a letter in the alphabet, so it can't quit)

Tips for a good dataset:
  - 100+ samples for every letter
  - move your hand a little (closer, farther, tilted) while saving
  - ask your teammates to record too (different hands = a better model)

The label can be ANY text, not only letters. Later you can reuse this idea
for words or phrases, so nothing here is locked to the alphabet.
"""

import csv
import os
import time

import cv2
import mediapipe as mp

# We reuse the working parts of Module 1
import hand_capture as hc

DATA_FOLDER = os.path.join(hc.SCRIPT_FOLDER, "data", "landmarks")
DATASET_PATH = os.path.join(DATA_FOLDER, "letters.csv")
AUTO_SAVE_EVERY = 3        # in auto mode, save every 3rd frame
ALLOWED_LABELS = "abcdefghijklmnopqrstuvwxyz"


def dataset_header():
    header = ["label"]
    for i in range(21):
        header += [f"x{i}", f"y{i}", f"z{i}"]
    return header


def sample_row(label, hand_points):
    row = [label.upper()]
    for p in hand_points:
        row += [round(p.x, 5), round(p.y, 5), round(p.z, 5)]
    return row


def count_existing_samples():
    """Read the file (if it exists) and count samples per label."""
    counts = {}
    if os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row:
                    counts[row[0]] = counts.get(row[0], 0) + 1
    return counts


def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("Could not open the webcam. Check that no other app is using it.")
        return
    if not hc.download_model_if_needed():
        capture.release()
        return
    landmarker = hc.make_landmarker()

    os.makedirs(DATA_FOLDER, exist_ok=True)
    counts = count_existing_samples()
    is_new_file = not os.path.exists(DATASET_PATH) or os.path.getsize(DATASET_PATH) == 0
    csv_file = open(DATASET_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    if is_new_file:
        writer.writerow(dataset_header())

    start_time = time.time()
    last_timestamp = -1
    frame_number = 0
    current_label = None
    auto_mode = False
    print("Running. Press A-Z to save a letter, SPACE for auto mode, ESC to quit.")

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

        hand_points = None
        if result.hand_landmarks:
            hand_points = result.hand_landmarks[0]   # use the first hand only
            hc.draw_hand(frame, hand_points)

        def save(label):
            writer.writerow(sample_row(label, hand_points))
            counts[label.upper()] = counts.get(label.upper(), 0) + 1

        # Keys
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            ch = chr(key).lower() if key < 128 else ""
            if key == 27:                       # ESC also quits
                break
            if ch == " ":
                auto_mode = not auto_mode
            elif ch in ALLOWED_LABELS:
                current_label = ch
                if hand_points is not None:
                    save(ch)

        if auto_mode and current_label and hand_points is not None:
            if frame_number % AUTO_SAVE_EVERY == 0:
                save(current_label)

        # Text on the screen
        mode_text = "AUTO-SAVE ON" if auto_mode else "auto-save off (SPACE)"
        cv2.putText(frame, f"Letter: {current_label.upper() if current_label else '-'}   {mode_text}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        total = sum(counts.values())
        mine = counts.get(current_label.upper(), 0) if current_label else 0
        cv2.putText(frame, f"This letter: {mine}   Total: {total}   ESC = quit",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if hand_points is None:
            cv2.putText(frame, "No hand found", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow("Module 2 - Build dataset", frame)
        frame_number += 1

    capture.release()
    landmarker.close()
    csv_file.close()
    cv2.destroyAllWindows()
    print("Saved to", DATASET_PATH)
    for label in sorted(counts):
        print(f"  {label}: {counts[label]}")


if __name__ == "__main__":
    main()