"""
Attendance System — Face Recognition
-------------------------------------
Detects and recognizes faces from a live webcam feed,
then automatically logs attendance to a CSV file.

Usage:
  python attendance_system.py
  python attendance_system.py --encodings encodings.pkl --output attendance.csv
"""

import argparse
import csv
import os
import pickle
from datetime import datetime

import cv2
import face_recognition
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────

PROCESS_EVERY = 3        # Process every Nth frame for better performance
FRAME_SCALE   = 0.25     # Shrink frame before processing (faster detection)
TOLERANCE     = 0.5      # Face matching threshold (lower = stricter)
COOLDOWN_SEC  = 5        # Seconds before the same person can be marked again
SMOOTHING_ALPHA = 0.2    # Exponential smoothing factor for bounding boxes (0..1). Lower = smoother
SMOOTHING_MISSING_FRAMES = 20  # Keep last box for this many frames if temporarily missing
CSV_HEADERS   = ["Name", "Date", "Time", "Status"]


# ── Helper Functions ──────────────────────────────────────────────────────────

def load_encodings(path: str):
    """Load known face encodings from a pickle file."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Encodings file '{path}' not found. "
            "Please run encode_faces.py first."
        )
    with open(path, "rb") as f:
        data = pickle.load(f)
    print(f"[INFO] Loaded {len(data['names'])} face encoding(s).")
    return data["encodings"], data["names"]


def init_csv(csv_path: str):
    """Create the CSV file with headers if it does not exist."""
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADERS)
        print(f"[INFO] Attendance file created → '{csv_path}'")


def mark_attendance(name: str, csv_path: str, already_marked: dict) -> str:
    """
    Attempt to write an attendance record for `name`.

    Returns a status string:
      - 'marked'  : a new CSV entry was written
      - 'already' : the person already has an entry for today (no write)
      - 'cooldown': skipped due to cooldown window
    """
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    # Skip if the person was marked within the cooldown window
    last_time = already_marked.get(name)
    if last_time and (now - last_time).total_seconds() < COOLDOWN_SEC:
        return "cooldown"

    # If there's already an entry for this name for today's date, don't write again
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                # Expecting CSV_HEADERS: [Name, Date, Time, Status]
                try:
                    row_name, row_date = row[0], row[1]
                except IndexError:
                    continue
                if row_name == name and row_date == date:
                    # mark as seen to avoid repeated cooldown skips
                    already_marked[name] = now
                    print(f"  [VERIFIED] {name} — already recorded for {date}")
                    return "already"

    # Write new attendance entry
    already_marked[name] = now
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, date, time, "Present"])

    print(f"  [MARKED] {name} — {date} {time}")
    return "marked"


def recognize_faces(rgb_small, known_encodings, known_names):
    """Detect and identify all faces in a (small) RGB frame."""
    boxes     = face_recognition.face_locations(rgb_small, model="hog")
    encodings = face_recognition.face_encodings(rgb_small, boxes)

    results = []
    for enc, box in zip(encodings, boxes):
        matches   = face_recognition.compare_faces(known_encodings, enc, tolerance=TOLERANCE)
        distances = face_recognition.face_distance(known_encodings, enc)
        name      = "Unknown"
        if True in matches:
            best = int(np.argmin(distances))
            if matches[best]:
                name = known_names[best]
        results.append((*box, name))
    return results


def draw_ui(frame, results, marked_today: set, attendance_count: int, csv_path: str):
    """Draw bounding boxes, name labels, and a status bar on the frame."""

    # Draw face boxes and labels
    for top, right, bottom, left, name in results:
        is_known  = name != "Unknown"
        is_marked = name in marked_today
        color     = (0, 220, 80) if is_marked else (0, 140, 255) if is_known else (0, 0, 220)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        label   = f"{name}  [Present]" if is_marked else name
        label_y = top - 10 if top > 30 else bottom + 25
        cv2.rectangle(frame, (left, label_y - 22), (right, label_y + 4), color, cv2.FILLED)
        cv2.putText(frame, label, (left + 5, label_y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # Top status bar
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    now_str = datetime.now().strftime("%d %b %Y  |  %H:%M:%S")
    cv2.putText(frame, "ATTENDANCE SYSTEM", (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 80), 2)
    cv2.putText(frame, now_str, (12, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(frame, f"Present: {attendance_count}  |  Log: {csv_path}",
                (w - 340, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1)
    cv2.putText(frame, "Press 'q' to quit  |  's' to save screenshot",
                (w - 340, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1)

    return frame


# ── Main Loop ─────────────────────────────────────────────────────────────────

def run_attendance(encodings_path: str, csv_path: str):
    """Main loop: read webcam frames, recognize faces, log attendance."""
    known_encodings, known_names = load_encodings(encodings_path)
    init_csv(csv_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Is the camera connected?")

    print("\n[INFO] Attendance system running. Press 'q' to quit.\n")

    frame_count    = 0
    last_results   = []
    already_marked = {}     # name → datetime  (cooldown tracking)
    marked_today   = set()  # names marked in this session
    tracks = {}              # id -> {box, center, name, missing}
    next_track_id = 1
    screenshots    = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Process every Nth frame only
        if frame_count % PROCESS_EVERY == 0:
            small = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            raw   = recognize_faces(rgb, known_encodings, known_names)

            # Scale bounding boxes back to original frame size
            scale = int(1 / FRAME_SCALE)

            # Build current detections in original frame coords
            detections = []  # list of (name, (t,r,b,l), cx, cy)
            for top, right, bottom, left, name in raw:
                t = int(top * scale)
                r = int(right * scale)
                b = int(bottom * scale)
                l = int(left * scale)
                cx = int((l + r) / 2)
                cy = int((t + b) / 2)
                detections.append((name, (t, r, b, l), cx, cy))

            # Associate detections to existing tracks by nearest centroid
            matched_tracks = set()
            used_dets = set()
            dist_threshold = 160  # pixels for centroid matching
            alpha = SMOOTHING_ALPHA

            for tid, tr in list(tracks.items()):
                tr['matched'] = False

            for di, (name, box, cx, cy) in enumerate(detections):
                best_tid = None
                best_dist = None
                for tid, tr in tracks.items():
                    tcx, tcy = tr['center']
                    d = ((tcx - cx) ** 2 + (tcy - cy) ** 2) ** 0.5
                    if best_dist is None or d < best_dist:
                        best_dist = d
                        best_tid = tid

                if best_dist is not None and best_dist < dist_threshold:
                    # match to best_tid
                    tr = tracks[best_tid]
                    old_box = tr['box']
                    new_box = (
                        int(alpha * box[0] + (1 - alpha) * old_box[0]),
                        int(alpha * box[1] + (1 - alpha) * old_box[1]),
                        int(alpha * box[2] + (1 - alpha) * old_box[2]),
                        int(alpha * box[3] + (1 - alpha) * old_box[3]),
                    )
                    tr['box'] = new_box
                    tr['center'] = (int((new_box[3] + new_box[1]) / 2), int((new_box[0] + new_box[2]) / 2))
                    tr['name'] = name
                    tr['missing'] = 0
                    tr['matched'] = True
                    matched_tracks.add(best_tid)
                    used_dets.add(di)

            # Create new tracks for unmatched detections
            for di, (name, box, cx, cy) in enumerate(detections):
                if di in used_dets:
                    continue
                tid = next_track_id
                next_track_id += 1
                tracks[tid] = {
                    'box': box,
                    'center': (cx, cy),
                    'name': name,
                    'missing': 0,
                    'matched': True,
                }

            # Increment missing counters and remove stale tracks
            for tid in list(tracks.keys()):
                if not tracks[tid].get('matched', False):
                    tracks[tid]['missing'] += 1
                # clear matched flag for next round
                tracks[tid].pop('matched', None)
                if tracks[tid]['missing'] > SMOOTHING_MISSING_FRAMES:
                    del tracks[tid]

            # Produce last_results from current active tracks
            last_results = []
            for tid, tr in tracks.items():
                t, r, b, l = tr['box']
                last_results.append((t, r, b, l, tr.get('name', 'Unknown')))

            # Mark attendance for every recognized face
            for *_, name in last_results:
                if name == "Unknown":
                    continue

                status = mark_attendance(name, csv_path, already_marked)
                # If newly marked or already present for today, show as present
                if status in ("marked", "already"):
                    marked_today.add(name)

        # Render UI
        display = draw_ui(frame.copy(), last_results,
                          marked_today, len(marked_today), csv_path)
        cv2.imshow("Attendance System  [q = quit | s = screenshot]", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            screenshots += 1
            ss_path = f"screenshot_{screenshots}.jpg"
            cv2.imwrite(ss_path, display)
            print(f"[INFO] Screenshot saved → {ss_path}")

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n[DONE] Session ended.")
    print(f"  → Present today ({len(marked_today)}): {', '.join(marked_today) or 'None'}")
    print(f"  → Full log saved: '{csv_path}'")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Face Recognition Attendance System")
    parser.add_argument("--encodings", default="encodings.pkl",  help="Path to encodings file")
    parser.add_argument("--output",    default="attendance.csv", help="Path to output CSV file")
    parser.add_argument("--tolerance", type=float, default=0.5,  help="Matching tolerance (default 0.5)")
    args = parser.parse_args()

    global TOLERANCE
    TOLERANCE = args.tolerance

    run_attendance(args.encodings, args.output)


if __name__ == "__main__":
    main()
