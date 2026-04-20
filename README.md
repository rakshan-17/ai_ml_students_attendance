# VELS AI Attendance System — Pro Edition
**Multi-Face · Real-Time · Web Dashboard**

Built by Rakshan — Upgraded from the original AI_ML_Student_attendance project.

---

## 🚀 What's New vs Original

| Feature | Original | Pro Edition |
|---|---|---|
| Face Engine | face_recognition (dlib) — slow | **InsightFace (ONNX)** — 3–5× faster |
| Max faces/frame | 1–3 (glitchy) | **10+ simultaneously** |
| UI | OpenCV window (raw) | **Flask web dashboard** |
| Attendance window | Present only | **Present + Late** |
| Frame processing | Every frame (laggy) | **Threaded + frame-skip** |
| Export | CSV file only | **Live dashboard + CSV download** |
| Camera buffer | Default (glitchy) | **Buffer=1 (no lag)** |

---

## 📁 Project Structure

```
attendance_pro/
├── app.py               ← Main Flask server
├── encode_faces.py      ← Encode student faces
├── requirements.txt
├── dataset/             ← Add student photos here
│   ├── Student_Name/
│   │   ├── photo1.jpg
│   │   └── photo2.jpg
│   └── ...
├── encodings/
│   └── face_encodings.pkl   ← Auto-generated
├── attendance/
│   └── attendance_YYYY-MM-DD.csv
└── templates/
    └── index.html
```

---

## ⚙️ Setup

### 1. Install dependencies

```bash
pip install flask opencv-python numpy insightface onnxruntime
```

> **Windows note**: If `insightface` fails to install, use:
> ```bash
> pip install insightface --no-build-isolation
> ```
> Or fall back to `face_recognition` (slower):
> ```bash
> pip install cmake dlib face_recognition
> ```
> The system auto-detects which engine is available.

### 2. Add student photos

Create one folder per student inside `dataset/`:
```
dataset/
    Rakshan_S/
        photo1.jpg
        photo2.jpg     ← more photos = better accuracy
    Dhansukh_K/
        photo1.jpg
```
- **3–5 photos per student** recommended
- Photos should be clear face shots, different angles/lighting

### 3. Encode faces

```bash
python encode_faces.py
```
Re-run this whenever you add new students.

### 4. Run the system

```bash
python app.py
```
Open browser → `http://localhost:5000`

---

## 🎯 How It Works

1. **Place the laptop/camera** facing the class at an angle that captures all students
2. Click **Start Camera** in the dashboard
3. During the **first 10 minutes** of each period → students are marked **Present**
4. From **10–30 minutes** → students are marked **Late**
5. After 30 minutes → attendance window closes
6. All markings are saved to `attendance/attendance_YYYY-MM-DD.csv`

---

## ⚡ Performance Tips

- Use **InsightFace** (default) — much faster than dlib
- Camera at **1280×720** works best for multi-face detection
- Make sure class room has decent lighting
- `FRAME_SKIP = 2` in `app.py` — processes every 2nd frame (reduce for accuracy, increase for speed)
- Adjust `SIMILARITY_THRESHOLD` in `app.py` (default 0.45) — lower = more lenient matching

---

## 📊 Attendance CSV Format

```
Name,Period,Status,Time
Rakshan_S,Period 1,Present,09:32:14
Dhansukh_K,Period 1,Late,09:47:03
```

---

## 🛠️ Config (app.py)

```python
ATTENDANCE_WINDOW_MINUTES = 10   # first 10 mins → Present
LATE_WINDOW_MINUTES       = 30   # 10–30 mins → Late
SIMILARITY_THRESHOLD      = 0.45 # InsightFace match threshold
FRAME_SKIP                = 2    # process every Nth frame
```

Adjust `CLASS_SCHEDULE` to match VELS timetable.
