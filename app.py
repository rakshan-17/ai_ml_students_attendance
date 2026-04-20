"""
VELS AI Attendance System - Pro Edition
Multi-face scanning, threaded, Flask web dashboard
"""

import cv2
import pickle
import numpy as np
import os
import csv
import threading
import time
import base64
import json
from datetime import datetime, timedelta
from flask import Flask, render_template, Response, jsonify, request
from collections import defaultdict

# ──────────────────────────────────────────────
# FACE ENGINE SELECTOR
# Tries InsightFace (fastest) → face_recognition (fallback)
# ──────────────────────────────────────────────
FACE_ENGINE = None

try:
    import insightface
    from insightface.app import FaceAnalysis
    _insight_app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
    _insight_app.prepare(ctx_id=0, det_size=(640, 640))
    FACE_ENGINE = "insightface"
    print("[ENGINE] Using InsightFace (fast, accurate)")
except Exception as e:
    print(f"[ENGINE] InsightFace not available ({e}), falling back to face_recognition")
    try:
        import face_recognition as fr
        FACE_ENGINE = "face_recognition"
        print("[ENGINE] Using face_recognition (dlib)")
    except Exception as e2:
        print(f"[ENGINE] face_recognition also not available ({e2})")
        FACE_ENGINE = None

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
ENCODINGS_PATH = "encodings/face_encodings.pkl"
ATTENDANCE_DIR = "attendance"
DATASET_PATH   = "dataset"

CLASS_SCHEDULE = [
    ("Period 1", "09:30", "10:20"),
    ("Period 2", "10:20", "11:10"),
    ("Period 3", "11:10", "12:00"),
    ("Lunch",    "12:00", "12:30"),
    ("Period 4", "12:30", "13:20"),
    ("Period 5", "13:20", "14:10"),
    ("Period 6", "14:10", "15:00"),
]

ATTENDANCE_WINDOW_MINUTES = 10   # first 10 mins → Present
LATE_WINDOW_MINUTES       = 30   # 10–30 mins → Late
SIMILARITY_THRESHOLD      = 0.45  # InsightFace cosine similarity threshold
FR_TOLERANCE              = 0.5   # face_recognition distance threshold

os.makedirs(ATTENDANCE_DIR, exist_ok=True)
os.makedirs(DATASET_PATH,   exist_ok=True)

# ──────────────────────────────────────────────
# STATE (shared across threads)
# ──────────────────────────────────────────────
class State:
    lock = threading.Lock()

    # Camera
    cap             = None
    running         = False
    latest_frame    = None   # raw BGR numpy array
    annotated_jpeg  = None   # JPEG bytes for MJPEG stream

    # Recognition results
    detected_faces  = []     # list of {"name": str, "status": str, "box": [...]}
    present_now     = set()  # names visible in current frame

    # Attendance ledger: {period: {name: {"status": str, "time": str}}}
    attendance      = defaultdict(dict)
    marked_names    = defaultdict(set)  # period → set of names already saved

    # Stats
    total_students  = 0
    known_encodings = []
    known_names     = []

state = State()

# ──────────────────────────────────────────────
# LOAD ENCODINGS
# ──────────────────────────────────────────────
def load_encodings():
    if not os.path.exists(ENCODINGS_PATH):
        print("[WARN] No encodings file found. Run encode_faces.py first.")
        return [], []
    with open(ENCODINGS_PATH, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, tuple):
        enc, names = data
    elif isinstance(data, dict):
        enc, names = data["encodings"], data["names"]
    else:
        return [], []
    print(f"[INFO] Loaded {len(names)} face encodings")
    return enc, names

state.known_encodings, state.known_names = load_encodings()
state.total_students = len(set(state.known_names))

# ──────────────────────────────────────────────
# PERIOD HELPERS
# ──────────────────────────────────────────────
def parse_time(t_str):
    return datetime.strptime(t_str, "%H:%M").time()

def get_current_period():
    now = datetime.now()
    for name, start_s, end_s in CLASS_SCHEDULE:
        start_dt = datetime.combine(now.date(), parse_time(start_s))
        end_dt   = datetime.combine(now.date(), parse_time(end_s))
        if start_dt <= now <= end_dt:
            return name, start_dt
    return None, None

def get_attendance_status(start_dt):
    """Return 'Present', 'Late', or None based on how far into the period we are."""
    mins_elapsed = (datetime.now() - start_dt).total_seconds() / 60
    if mins_elapsed <= ATTENDANCE_WINDOW_MINUTES:
        return "Present"
    elif mins_elapsed <= LATE_WINDOW_MINUTES:
        return "Late"
    return None  # too late, attendance closed

# ──────────────────────────────────────────────
# FACE RECOGNITION HELPERS
# ──────────────────────────────────────────────
def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def recognize_insightface(frame_rgb):
    """Returns list of (name, confidence, box) tuples"""
    results = []
    if not state.known_encodings:
        return results

    faces = _insight_app.get(frame_rgb)
    for face in faces:
        emb = face.embedding / (np.linalg.norm(face.embedding) + 1e-9)
        best_name  = "Unknown"
        best_score = 0.0

        for i, known_emb in enumerate(state.known_encodings):
            known_norm = known_emb / (np.linalg.norm(known_emb) + 1e-9)
            sim = cosine_similarity(emb, known_norm)
            if sim > best_score:
                best_score = sim
                best_name  = state.known_names[i] if sim >= SIMILARITY_THRESHOLD else "Unknown"

        box = face.bbox.astype(int).tolist()
        results.append((best_name, round(best_score, 2), box))
    return results

def recognize_face_recognition(frame_rgb):
    """Returns list of (name, confidence, box) tuples"""
    results = []
    if not state.known_encodings:
        return results

    # Scale down for speed
    small = cv2.resize(frame_rgb, (0, 0), fx=0.5, fy=0.5)
    locs  = fr.face_locations(small, model="hog", number_of_times_to_upsample=1)
    encs  = fr.face_encodings(small, locs)

    for enc, loc in zip(encs, locs):
        distances = fr.face_distance(state.known_encodings, enc)
        if len(distances) == 0:
            continue
        best_idx   = int(np.argmin(distances))
        best_dist  = distances[best_idx]
        confidence = round(1 - best_dist, 2)
        name       = state.known_names[best_idx] if best_dist <= FR_TOLERANCE else "Unknown"

        # Scale box back up
        top, right, bottom, left = [v * 2 for v in loc]
        box = [left, top, right, bottom]
        results.append((name, confidence, box))
    return results

# ──────────────────────────────────────────────
# ATTENDANCE CSV
# ──────────────────────────────────────────────
def save_attendance_row(period, name, status):
    today = datetime.now().strftime("%Y-%m-%d")
    path  = os.path.join(ATTENDANCE_DIR, f"attendance_{today}.csv")
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["Name", "Period", "Status", "Time"])
        writer.writerow([name, period, status, datetime.now().strftime("%H:%M:%S")])

# ──────────────────────────────────────────────
# FRAME ANNOTATION
# ──────────────────────────────────────────────
def draw_overlay(frame, faces, period_label, status_label, stats):
    h, w = frame.shape[:2]

    # Semi-transparent dark bar at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Top bar text
    cv2.putText(frame, f"VELS AI Attendance",
                (10, 22), cv2.FONT_HERSHEY_DUPLEX, 0.65, (100, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Period: {period_label}  |  {status_label}",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, datetime.now().strftime("%H:%M:%S"),
                (w - 100, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 180), 1, cv2.LINE_AA)

    # Per-face boxes
    for name, conf, box in faces:
        x1, y1, x2, y2 = box
        color  = (0, 220, 100)  if name != "Unknown" else (0, 80, 255)
        label  = f"{name}  {int(conf*100)}%" if name != "Unknown" else "Unknown"

        # Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # Bottom stats bar
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 40), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame,
                f"Detected: {stats['detected']}  |  Present: {stats['present']}  |  Total Students: {stats['total']}",
                (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

    return frame

# ──────────────────────────────────────────────
# CAMERA THREAD
# ──────────────────────────────────────────────
FRAME_SKIP = 2   # process every Nth frame for recognition

def camera_thread():
    frame_count = 0
    last_results = []

    while state.running:
        ret, frame = state.cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame_count += 1
        period_name, period_start = get_current_period()
        period_label = period_name or "No Active Period"
        status_label = "Attendance Open" if period_name else "Closed"

        # Run recognition every FRAME_SKIP frames
        if frame_count % FRAME_SKIP == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                if FACE_ENGINE == "insightface":
                    raw = recognize_insightface(rgb)
                elif FACE_ENGINE == "face_recognition":
                    raw = recognize_face_recognition(rgb)
                else:
                    raw = []
                last_results = raw
            except Exception as e:
                print(f"[WARN] Recognition error: {e}")
                last_results = []

        # Mark attendance
        present_now = set()
        if period_name and period_start:
            att_status = get_attendance_status(period_start)
            if att_status:
                status_label = f"Window: {att_status}"
                for name, conf, box in last_results:
                    if name != "Unknown":
                        present_now.add(name)
                        key = (period_name, name)
                        # Mark in memory
                        if name not in state.attendance[period_name]:
                            state.attendance[period_name][name] = {
                                "status": att_status,
                                "time": datetime.now().strftime("%H:%M:%S")
                            }
                        # Save to CSV once
                        if name not in state.marked_names[period_name]:
                            state.marked_names[period_name].add(name)
                            save_attendance_row(period_name, name, att_status)
                            print(f"[MARK] {name} → {att_status} ({period_name})")
            else:
                status_label = "Attendance Closed"

        # Build face list for overlay
        faces_for_draw = last_results

        stats = {
            "detected": len(last_results),
            "present":  len([n for n, c, b in last_results if n != "Unknown"]),
            "total":    state.total_students
        }

        annotated = draw_overlay(frame.copy(), faces_for_draw, period_label, status_label, stats)

        # Encode JPEG
        _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])

        with state.lock:
            state.latest_frame   = frame
            state.annotated_jpeg = jpeg.tobytes()
            state.present_now    = present_now
            state.detected_faces = [
                {"name": n, "conf": c, "box": b} for n, c, b in last_results
            ]

    # Cleanup
    if state.cap:
        state.cap.release()
    state.cap = None
    print("[INFO] Camera thread stopped")


def start_camera(index=0):
    if state.running:
        return False, "Already running"
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return False, "Cannot open camera"
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # reduce buffer lag
    state.cap     = cap
    state.running = True
    t = threading.Thread(target=camera_thread, daemon=True)
    t.start()
    return True, "Camera started"

def stop_camera():
    state.running = False

# ──────────────────────────────────────────────
# FLASK APP
# ──────────────────────────────────────────────
app = Flask(__name__)

def gen_frames():
    """MJPEG generator"""
    BLANK = None
    while True:
        with state.lock:
            jpeg = state.annotated_jpeg
        if jpeg:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        else:
            # Send blank frame placeholder
            if BLANK is None:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "Camera not started",
                            (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (80,80,80), 2)
                _, buf = cv2.imencode(".jpg", blank)
                BLANK = buf.tobytes()
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + BLANK + b"\r\n")
        time.sleep(0.033)  # ~30fps cap

@app.route("/")
def index():
    return render_template("index.html",
                           schedule=CLASS_SCHEDULE,
                           engine=FACE_ENGINE or "None",
                           total=state.total_students)

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/status")
def api_status():
    period_name, period_start = get_current_period()
    att_status = None
    mins_in = 0
    if period_name and period_start:
        mins_in    = (datetime.now() - period_start).total_seconds() / 60
        att_status = get_attendance_status(period_start)

    with state.lock:
        faces = list(state.detected_faces)
        present = list(state.present_now)

    return jsonify({
        "period":       period_name,
        "att_status":   att_status,
        "mins_in":      round(mins_in, 1),
        "faces":        faces,
        "present_now":  present,
        "total":        state.total_students,
        "cam_running":  state.running,
        "engine":       FACE_ENGINE,
    })

@app.route("/api/attendance")
def api_attendance():
    today = datetime.now().strftime("%Y-%m-%d")
    path  = os.path.join(ATTENDANCE_DIR, f"attendance_{today}.csv")
    rows  = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    return jsonify(rows)

@app.route("/api/camera/start", methods=["POST"])
def api_start():
    idx = request.json.get("index", 0) if request.json else 0
    ok, msg = start_camera(int(idx))
    return jsonify({"ok": ok, "msg": msg})

@app.route("/api/camera/stop", methods=["POST"])
def api_stop():
    stop_camera()
    return jsonify({"ok": True})

@app.route("/api/reload_encodings", methods=["POST"])
def api_reload():
    enc, names = load_encodings()
    with state.lock:
        state.known_encodings = enc
        state.known_names     = names
        state.total_students  = len(set(names))
    return jsonify({"ok": True, "count": len(names)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
