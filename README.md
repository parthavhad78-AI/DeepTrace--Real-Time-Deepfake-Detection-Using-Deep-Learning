# DeepTrace — AI Deepfake Detection Platform

A full-stack web application that detects deepfakes in both images and videos using a 3-model Vision Transformer (ViT) ensemble. Built with Django and PyTorch.

---

## 🎯 What It Does

Upload any image or video and DeepTrace will:
- Detect and crop the face region automatically
- Run it through 3 independently trained ViT models
- Combine their predictions using weighted ensemble learning
- Return a verdict — **REAL**, **FAKE**, or **UNCERTAIN**
- Show a per-model breakdown of individual predictions
- Guide the user on what to do if a deepfake is found

---

## 🖥️ Screenshots

| Video Detection | Image Detection | Results Page |
|---|---|---|
| Upload a video, set frame count | Upload any photo | Verdict with confidence bars |

---

## 🧠 How It Works

### Image Detection
1. User uploads an image
2. `face_recognition` detects and crops the face region
3. Cropped face is passed through the 3-model ViT ensemble
4. Weighted average of predictions gives the final verdict

### Video Detection
1. User uploads a video and sets sequence length (recommended: 25)
2. OpenCV extracts frames evenly across the video
3. `face_recognition` crops the face from each frame
4. All face crops are analyzed by the ensemble
5. Predictions are averaged across all frames for the final verdict

---

## 🤖 The 3-Model Ensemble

| Model | Weight | Strength |
|---|---|---|
| `prithivMLmods/Deep-Fake-Detector-v2-Model` | 25% | GAN & diffusion generated faces |
| `dima806/deepfake_vs_real_image_detection` | 50% | Face-swap deepfakes (highest accuracy) |
| `Wvolf/ViT_Deepfake_Detection` | 25% | Broad diverse training set |

All 3 models use **ViT-B/16 (Vision Transformer Base)** architecture loaded via HuggingFace Transformers.

### Verdict System
- **REAL** — models agree the face is authentic with high confidence
- **FAKE** — models agree the face has been manipulated
- **UNCERTAIN** — models disagree or confidence is below 75%

---

## 🛠️ Tech Stack

### Frontend
- HTML, CSS, JavaScript (vanilla — no frameworks)
- Google Fonts: Fraunces, DM Sans, DM Mono
- jQuery

### Backend
| Technology | Role |
|---|---|
| Django 3.2 | Web framework, routing, session management |
| PyTorch | Neural network computation engine |
| HuggingFace Transformers | Loading and running pre-trained ViT models |
| face_recognition / dlib | Face detection and cropping |
| OpenCV (cv2) | Video frame extraction |
| Pillow (PIL) | Image reading, conversion, and saving |
| SQLite | Default Django database |

---

## 📁 Project Structure

```
deepfake_app/
├── ml_app/
│   ├── views.py              # All detection logic, ensemble, face cropping
│   ├── forms.py              # Image and video upload forms
│   ├── urls.py               # URL routing
│   └── templates/
│       ├── index.html        # Video detection page
│       ├── predict.html      # Video results page
│       ├── image_index.html  # Image detection page
│       └── image_predict.html# Image results page
├── project_settings/         # Django configuration
├── templates/
│   └── base.html             # Shared navbar and footer
├── static/
│   └── css/deeptrace.css     # All application styling
├── uploaded_images/          # Saved face crops from images
├── uploaded_videos/          # Saved uploaded videos
├── manage.py
└── requirements.txt
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8+
- pip
- Git

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/deepfake_app.git
cd deepfake_app
```

### 2. Create and activate virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note for Windows:** `face_recognition` requires cmake and dlib. If installation fails run:
> ```bash
> pip install cmake
> pip install dlib
> pip install face_recognition
> ```

### 4. Create required folders
```bash
mkdir uploaded_images
mkdir uploaded_videos
```

### 5. Run the server
```bash
python manage.py runserver
```

### 6. Open in browser
```
http://127.0.0.1:8000/         → Video Detection
http://127.0.0.1:8000/image/   → Image Detection
```

> **First run:** The app will automatically download the 3 HuggingFace models (~900 MB total). Keep your internet connection active until you see all 3 models loaded in the terminal. After that it works fully offline.

---

## 📦 Requirements

```
django==3.2
torch
torchvision
transformers
face_recognition
opencv-python
Pillow
numpy
```

---

## 🎬 Recommended Sequence Length (Video)

| Video Length | Recommended Frames |
|---|---|
| Under 15 seconds | 10 – 20 |
| 15 – 30 seconds | 20 – 30 |
| 30 – 60 seconds | 30 – 40 |
| 1 minute+ | 50 – 60 |

> Higher is not always better. Too many frames just repeats similar faces and slows down analysis without improving accuracy.

---

## ⚠️ Limitations

- Models were trained 2–3 years ago — very recent AI-generated images (latest Stable Diffusion, Midjourney) may not always be detected
- Face-swap deepfakes are detected more reliably than fully AI-synthesized faces
- If no face is detected, the system analyzes the full image which reduces accuracy
- Results are probabilistic assessments, not legal evidence

---

## 👥 Built By

This project was built as part of a practical academic examination in Applied Machine Learning.

---

## 📄 License

This project is for educational purposes only. Not intended for commercial use.
