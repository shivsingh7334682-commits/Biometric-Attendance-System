"""
Face Recognition System
-----------------------
Detects and recognizes faces from:
  - A static image
  - A live webcam feed

Usage:
  python face_recognizer.py --mode image  --input test.jpg
  python face_recognizer.py --mode webcam
"""

import argparse
import os
import pickle

import cv2
import face_recognition
import numpy as np


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_encodings(encodings_path: str = "encodings.pkl"):
    """Load known-face encodings saved by encode_faces.py."""
    if not os.path.exists(encodings_path):
        raise FileNotFoundError(
            f"Encodings file '{encodings_path}' not found. "
            "Run encode_faces.py first."
        )
    with open(encodings_path, "rb") as f:
        data = pickle.load(f)
    print(f"[INFO] Loaded {len(data['names'])} face encoding(s).")
    return data["encodings"], data["names"]


def recognize_faces(rgb_frame, known_encodings, known_names, tolerance=0.5):
    """
    Detect and identify all faces in *rgb_frame*.

    Returns
    -------
    list of (top, right, bottom, left, name) tuples
    """
    boxes     = face_recognition.face_locations(rgb_frame, model="hog")
    encodings = face_recognition.face_encodings(rgb_frame, boxes)

    results = []
    for encoding, box in zip(encodings, boxes):
        matches   = face_recognition.compare_faces(known_encodings, encoding,
                                                   tolerance=tolerance)
        distances = face_recognition.face_distance(known_encodings, encoding)
        name = "Unknown"
        if True in matches:
            best_idx = int(np.argmin(distances))
            if matches[best_idx]:
                name = known_names[best_idx]
        results.append((*box, name))
    return results


def draw_results(frame, results):
    """Draw bounding boxes and name labels on *frame* (BGR)."""
    for top, right, bottom, left, name in results:
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        # Bounding box
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Label background
        cv2.rectangle(frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)

        # Name text
        cv2.putText(
            frame, name,
            (left + 6, bottom - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (255, 255, 255), 2
        )
    return frame


# ── Modes ─────────────────────────────────────────────────────────────────────

def process_image(input_path: str, known_encodings, known_names,
                  output_path="output.jpg", tolerance=0.5):
    """Run recognition on a single image file and save the annotated result."""
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError(f"Could not read image: {input_path}")

    rgb      = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results  = recognize_faces(rgb, known_encodings, known_names, tolerance)
    annotated = draw_results(image, results)

    cv2.imwrite(output_path, annotated)
    print(f"[INFO] Recognized {len(results)} face(s). Saved to '{output_path}'.")

    cv2.imshow("Face Recognition", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_webcam(known_encodings, known_names, tolerance=0.5):
    """Run real-time face recognition from the default webcam."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("[INFO] Webcam started. Press 'q' to quit.")

    PROCESS_EVERY = 2       # analyze every Nth frame for speed
    frame_count   = 0
    last_results  = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % PROCESS_EVERY == 0:
            # Shrink frame for faster processing
            small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            raw   = recognize_faces(rgb, known_encodings, known_names, tolerance)

            # Scale bounding boxes back to original resolution
            last_results = [
                (top * 2, right * 2, bottom * 2, left * 2, name)
                for top, right, bottom, left, name in raw
            ]

        display = draw_results(frame.copy(), last_results)
        cv2.imshow("Face Recognition  [q = quit]", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Face Recognition System")
    parser.add_argument("--mode",      choices=["image", "webcam"], default="webcam")
    parser.add_argument("--input",     default="",           help="Input image path (image mode only)")
    parser.add_argument("--output",    default="output.jpg", help="Path to save annotated image")
    parser.add_argument("--encodings", default="encodings.pkl")
    parser.add_argument("--tolerance", type=float, default=0.5,
                        help="Lower = stricter matching (default 0.5)")
    args = parser.parse_args()

    known_encodings, known_names = load_encodings(args.encodings)

    if args.mode == "image":
        if not args.input:
            parser.error("--input is required in image mode.")
        process_image(args.input, known_encodings, known_names,
                      args.output, args.tolerance)
    else:
        process_webcam(known_encodings, known_names, args.tolerance)


if __name__ == "__main__":
    main()
