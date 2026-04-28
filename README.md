# DeepTrace — AI Deepfake Detection System

A web-based deepfake detection application built with Django and PyTorch. Upload any video and the system analyzes facial frames using a Vision Transformer (ViT) model to determine whether the video is real or AI-manipulated.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.9, Django 3.2 |
| ML Model | ViT (Vision Transformer) via Hugging Face Transformers |
| Face Detection | face_recognition (dlib) |
| Video Processing | OpenCV |
| Frontend | HTML5, CSS3, Vanilla JS |

---

## Features

- Drag-and-drop video upload (MP4, AVI, MKV, WebM, MOV)
- Automatic face detection and frame extraction
- Per-frame deepfake classification averaged across the sequence
- Confidence score with real vs fake probability bars
- Live face-detection overlay during video playback
- Responsive DeepTrace UI with dark/warm theme

---

## Project Structure

```
deepfake_app/
├── ml_app/
│   ├── views.py          # Core logic: frame extraction, inference, results
│   ├── forms.py          # Video upload form
│   ├── urls.py           # App URL routes
│   └── templates/        # index, predict, 404, error pages
├── project_settings/     # Django settings, wsgi, urls
├── static/
│   ├── css/deeptrace.css # Main stylesheet
│   ├── js/               # jQuery, face-api.js
│   └── json/             # face-api model weights
├── templates/            # base.html (shared layout)
├── uploaded_videos/      # Stores uploaded video files
├── uploaded_images/      # Stores extracted frame images
└── requirements.txt
```

---

## Setup & Installation

### Prerequisites
- Python 3.9
- Windows: Visual C++ Build Tools OR pre-built dlib wheel (see below)
- 4 GB RAM minimum
- Internet connection on first run (model auto-downloads ~300 MB)

### Step 1 — Create virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 2 — Install dlib (Windows only)

dlib requires C++ compilation. Use the pre-built wheel to skip that:

1. Download `dlib-19.24.1-cp39-cp39-win_amd64.whl` from:  
   `https://github.com/z-mahmud22/Dlib_Windows_Python3.x/releases`

2. Install it:
```powershell
pip install path\to\dlib-19.24.1-cp39-cp39-win_amd64.whl
```

### Step 3 — Install all dependencies

```powershell
pip install -r requirements.txt
```

### Step 4 — Run migrations

```powershell
python manage.py migrate
```

### Step 5 — Start the server

```powershell
python manage.py runserver
```

Open `http://127.0.0.1:8000` in your browser.

> **First run:** The ViT deepfake detection model will auto-download from Hugging Face (~300 MB). This only happens once and is cached locally after that.

---

## How It Works

1. User uploads a video through the web interface
2. OpenCV extracts frames evenly across the video length
3. `face_recognition` detects and crops face regions from each frame
4. Each face crop is passed through the ViT classifier
5. Probabilities are averaged across all frames
6. Result (REAL / FAKE) and confidence score are displayed
7. `face-api.js` draws a live bounding box overlay on video playback

---

## ML Model

The system uses **`prithivMLmods/Deep-Fake-Detector-v2-Model`** from Hugging Face:

- Architecture: Vision Transformer (ViT) — `google/vit-base-patch16-224-in21k`
- Training data: 56,000 real + deepfake face images
- Accuracy: ~92% on validation set
- Output: Binary classification — `Realism` (real) or `Deepfake` (fake)

The model downloads and caches automatically via the `transformers` library on first use.

---

## Requirements

```
Django==3.2
torch
torchvision
transformers
face_recognition
opencv-python
Pillow
numpy
```

---

## Notes

- Results are probabilistic assessments, not legal evidence
- Detection accuracy depends on video quality and face visibility
- Videos with no detectable faces cannot be analyzed
- Max upload size: 100 MB