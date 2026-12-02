"""
MODULE 1: HAND CAPTURE
======================
What this program does:
  1. Opens your webcam (or a video file).
  2. Finds your hand with MediaPipe and draws the 21 points on it.
  3. Press SPACE to start/stop saving the points into hand_points.csv.
  4. Press Q to quit.

How to run:
  python hand_capture.py             -> uses your webcam
  python hand_capture.py clip.mp4    -> uses a video file instead

The 21 points (numbered 0 to 20):
  0 = wrist
  1-4 = thumb          (4 = thumb tip)
  5-8 = index finger   (8 = index tip)
  9-12 = middle finger (12 = middle tip)
  13-16 = ring finger  (16 = ring tip)
  17-20 = little finger (20 = little tip)

Each point has x, y, z:
  x = left to right across the picture (0 to 1)
  y = top to bottom of the picture (0 to 1)
  z = how far the point is from the camera (small numbers)
"""

import csv
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_FOLDER, "hand_landmarker.task")
CSV_PATH = os.path.join(SCRIPT_FOLDER, "hand_points.csv")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Which points are joined by a line (the "bones" of the hand)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # little finger
    (0, 17),                                 # palm edge
]


# ---------------------------------------------------------------
# Step 1: get the MediaPipe model file (downloaded once)
# ---------------------------------------------------------------
def download_model_if_needed():
    """MediaPipe needs a small model file. Download it the first time."""
    if os.path.exists(MODEL_PATH):
        return True
    print("Downloading the hand model (about 8 MB), please wait...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as error:
        print("Could not download the model:", error)
        print("Please download this file by hand:")
        print("  " + MODEL_URL)
        print("and save it in the same folder as this script, named:")
        print("  hand_landmarker.task")
        return False
    print("Model downloaded.")
    return True


# ---------------------------------------------------------------
# Step 2: create the hand detector
# ---------------------------------------------------------------
def make_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,  # we feed it video frames
        num_hands=2,                            # look for up to 2 hands
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


# ---------------------------------------------------------------
# Step 3: draw the 21 points and lines on the picture
# ---------------------------------------------------------------
def draw_hand(frame, hand_points):
    height, width = frame.shape[:2]

    # MediaPipe gives x and y between 0 and 1.
    # Multiply by the picture size to get pixel positions.
    pixels = [(int(p.x * width), int(p.y * height)) for p in hand_points]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, pixels[start], pixels[end], (0, 255, 0), 2)

    for x, y in pixels:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


# ---------------------------------------------------------------
# Step 4: the CSV file (one row = one hand in one frame)
# ---------------------------------------------------------------
def csv_header():
    header = ["frame", "hand"]
    for i in range(21):
        header += [f"x{i}", f"y{i}", f"z{i}"]
    return header


def hand_to_row(frame_number, hand_name, hand_points):
    row = [frame_number, hand_name]
    for p in hand_points:
        row += [round(p.x, 5), round(p.y, 5), round(p.z, 5)]
    return row


# ---------------------------------------------------------------
# Main program
# ---------------------------------------------------------------
def main():
    # Webcam (0) or a video file given on the command line
    using_webcam = len(sys.argv) < 2
    source = 0 if using_webcam else sys.argv[1]

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print("Could not open the webcam or video:", source)
        print("Check that no other app is using the camera.")
        return

    if not download_model_if_needed():
        capture.release()
        return
    landmarker = make_landmarker()

    # Open the CSV file. Add a header only if the file is new.
    is_new_file = (not os.path.exists(CSV_PATH)) or os.path.getsize(CSV_PATH) == 0
    csv_file = open(CSV_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    if is_new_file:
        writer.writerow(csv_header())

    video_fps = capture.get(cv2.CAP_PROP_FPS) or 30
    start_time = time.time()
    last_timestamp = -1
    frame_number = 0
    saved_rows = 0
    recording = False

    print("Running. SPACE = start/stop saving, Q = quit.")

    while True:
        got_frame, frame = capture.read()
        if not got_frame:
            break  # video ended or camera stopped

        if using_webcam:
            frame = cv2.flip(frame, 1)  # mirror it, like a selfie

        # MediaPipe wants RGB colours, but OpenCV gives BGR
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # MediaPipe needs a time (in milliseconds) that always goes up
        if using_webcam:
            timestamp = int((time.time() - start_time) * 1000)
        else:
            timestamp = int(frame_number * 1000 / video_fps)
        timestamp = max(timestamp, last_timestamp + 1)
        last_timestamp = timestamp

        # Ask MediaPipe: where are the hands in this frame?
        result = landmarker.detect_for_video(mp_image, timestamp)

        # result.hand_landmarks = a list of hands, each with 21 points
        # result.handedness     = "Left" or "Right" for each hand
        for hand_points, hand_info in zip(result.hand_landmarks, result.handedness):
            draw_hand(frame, hand_points)
            if recording:
                hand_name = hand_info[0].category_name
                writer.writerow(hand_to_row(frame_number, hand_name, hand_points))
                saved_rows += 1

        # Text on the screen
        if recording:
            status = "RECORDING - SPACE to stop"
            colour = (0, 0, 255)
        else:
            status = "SPACE = start saving, Q = quit"
            colour = (255, 255, 255)
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        info = f"Hands: {len(result.hand_landmarks)}   Rows saved: {saved_rows}"
        cv2.putText(frame, info, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Module 1 - Hand capture", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            recording = not recording

        frame_number += 1

    # Clean up
    capture.release()
    landmarker.close()
    csv_file.close()
    cv2.destroyAllWindows()
    print(f"Done. {saved_rows} rows saved to {CSV_PATH}")


if __name__ == "__main__":
    main()
