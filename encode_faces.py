"""
encode_faces.py  — VELS AI Attendance Pro
Run this once to build / refresh the face encodings file.

Usage:
    python encode_faces.py

Dataset folder structure:
    dataset/
        John_Doe/
            img1.jpg
            img2.jpg
        Jane_Smith/
            img1.jpg
"""

import os
import pickle
import numpy as np

DATASET_PATH   = "dataset"
ENCODINGS_PATH = "encodings/face_encodings.pkl"
os.makedirs("encodings", exist_ok=True)

# ── Auto-select engine ──────────────────────────────────────────────────
FACE_ENGINE = None

try:
    import insightface
    from insightface.app import FaceAnalysis
    _app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
    _app.prepare(ctx_id=0, det_size=(640, 640))
    FACE_ENGINE = "insightface"
    print("[ENGINE] InsightFace loaded")
except Exception as e:
    print(f"[ENGINE] InsightFace not available ({e})")
    try:
        import face_recognition as fr
        FACE_ENGINE = "face_recognition"
        print("[ENGINE] face_recognition (dlib) loaded")
    except Exception as e2:
        print(f"[ENGINE] face_recognition not available ({e2})")

if FACE_ENGINE is None:
    raise RuntimeError("No face recognition engine available. Install insightface or face_recognition.")

# ── Encode ──────────────────────────────────────────────────────────────
known_encodings = []
known_names     = []
total_imgs  = 0
failed_imgs = 0

import cv2

for student in sorted(os.listdir(DATASET_PATH)):
    student_path = os.path.join(DATASET_PATH, student)
    if not os.path.isdir(student_path):
        continue

    imgs = [f for f in os.listdir(student_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    print(f"  [{student}] {len(imgs)} images")

    for img_name in imgs:
        img_path = os.path.join(student_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"    [SKIP] Cannot read {img_path}")
            failed_imgs += 1
            continue

        total_imgs += 1

        if FACE_ENGINE == "insightface":
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            faces = _app.get(rgb)
            if not faces:
                print(f"    [WARN] No face in {img_name}")
                failed_imgs += 1
                continue
            # Use the largest face
            faces.sort(key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
            emb = faces[0].embedding
            known_encodings.append(emb)
            known_names.append(student)

        elif FACE_ENGINE == "face_recognition":
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encs = fr.face_encodings(rgb)
            if not encs:
                print(f"    [WARN] No face in {img_name}")
                failed_imgs += 1
                continue
            known_encodings.append(encs[0])
            known_names.append(student)

print(f"\n[DONE] Encoded {len(known_names)}/{total_imgs} faces, {failed_imgs} failed")

with open(ENCODINGS_PATH, "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print(f"[SAVED] {ENCODINGS_PATH}")
print(f"[STUDENTS] {sorted(set(known_names))}")
