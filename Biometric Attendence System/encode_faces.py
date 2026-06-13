"""
Face Encoder
------------
Scans the *dataset/* folder, computes a 128-d face embedding for every image,
and saves the results to *encodings.pkl*.

Expected folder layout
----------------------
dataset/
    Alice/
        photo1.jpg
        photo2.jpg
    Bob/
        photo1.jpg
    ...

Usage
-----
  python encode_faces.py
  python encode_faces.py --dataset my_photos --encodings my_encodings.pkl
"""

import argparse
import os
import pickle
from pathlib import Path

import cv2
import face_recognition

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def build_image_paths(dataset_dir: str):
    """
    Recursively collect (image_path, person_name) pairs.
    Person name is the immediate parent folder name.
    """
    pairs = []
    for dirpath, _, filenames in os.walk(dataset_dir):
        for fname in filenames:
            if Path(fname).suffix.lower() in SUPPORTED_EXTENSIONS:
                full_path   = os.path.join(dirpath, fname)
                person_name = os.path.basename(dirpath)
                pairs.append((full_path, person_name))
    return pairs


def encode_faces(dataset_dir: str, encodings_path: str, detection_model: str = "hog"):
    """
    Encode all faces found in *dataset_dir* and save to a pickle file.

    Parameters
    ----------
    detection_model : "hog"  — fast, CPU-friendly
                      "cnn"  — more accurate, requires GPU
    """
    pairs = build_image_paths(dataset_dir)
    if not pairs:
        print(f"[WARNING] No images found in '{dataset_dir}'.")
        return

    print(f"[INFO] Processing {len(pairs)} image(s) ...")

    all_encodings = []
    all_names     = []
    skipped       = 0

    for i, (img_path, name) in enumerate(pairs, 1):
        print(f"  [{i}/{len(pairs)}] {name}  ←  {img_path}")

        image = cv2.imread(img_path)
        if image is None:
            print(f"    [SKIP] Could not read image.")
            skipped += 1
            continue

        rgb       = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes     = face_recognition.face_locations(rgb, model=detection_model)
        encodings = face_recognition.face_encodings(rgb, boxes)

        if not encodings:
            print(f"    [SKIP] No face detected.")
            skipped += 1
            continue

        # Use only the first detected face per image
        all_encodings.append(encodings[0])
        all_names.append(name)

    if not all_encodings:
        print("[ERROR] No valid face encodings generated. Check your dataset.")
        return

    data = {"encodings": all_encodings, "names": all_names}
    with open(encodings_path, "wb") as f:
        pickle.dump(data, f)

    unique_people = len(set(all_names))
    print(
        f"\n[DONE] Encoded {len(all_encodings)} face(s) across "
        f"{unique_people} person(s). "
        f"Skipped {skipped} image(s). "
        f"Saved → '{encodings_path}'"
    )


def main():
    parser = argparse.ArgumentParser(description="Encode known faces for recognition")
    parser.add_argument("--dataset",         default="dataset",       help="Root folder of labelled images")
    parser.add_argument("--encodings",        default="encodings.pkl", help="Output pickle file")
    parser.add_argument("--detection-model",  choices=["hog", "cnn"], default="hog",
                        help="'hog' = fast/CPU  |  'cnn' = accurate/GPU")
    args = parser.parse_args()

    if not os.path.isdir(args.dataset):
        print(f"[ERROR] Dataset folder '{args.dataset}' does not exist.")
        print("Create it and add sub-folders named after each person.")
        return

    encode_faces(args.dataset, args.encodings, args.detection_model)


if __name__ == "__main__":
    main()
