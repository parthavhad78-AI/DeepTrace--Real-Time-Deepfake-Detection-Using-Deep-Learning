from django.shortcuts import render, redirect
from django.conf import settings
import os
import cv2
import numpy as np
import face_recognition
import shutil
import time
from PIL import Image as pImage
from .forms import VideoUploadForm, ImageUploadForm

# ── Ensemble of 3 Hugging Face deepfake detection models ──────────────────
import torch
from transformers import (
    ViTForImageClassification, ViTImageProcessor,
    AutoFeatureExtractor, AutoModelForImageClassification,
    AutoImageProcessor,
)

# Model registry: (hf_repo, weight_in_ensemble)
# dima806        — 99.3% accuracy, best on face-swap deepfakes (highest weight)
# prithivMLmods  — 92.1% accuracy, good on GAN/diffusion fakes
# Wvolf          — 98.7% accuracy, broad training set (correct ID uses underscores)
ENSEMBLE_MODELS = [
    ("prithivMLmods/Deep-Fake-Detector-v2-Model",  0.25),
    ("dima806/deepfake_vs_real_image_detection",   0.50),
    ("Wvolf/ViT_Deepfake_Detection",               0.25),
]

_ensemble = None   # list of (model, processor, real_idx, fake_idx, weight)


def _resolve_indices(model):
    """Return (real_idx, fake_idx) regardless of how id2label is named."""
    id2label = {v.lower(): k for k, v in model.config.id2label.items()}
    real_idx = id2label.get('real', id2label.get('realism', id2label.get('original', 0)))
    fake_idx = id2label.get('fake', id2label.get('deepfake', id2label.get('tampered', 1)))
    return int(real_idx), int(fake_idx)


def get_ensemble():
    global _ensemble
    if _ensemble is not None:
        return _ensemble

    _ensemble = []
    for repo, weight in ENSEMBLE_MODELS:
        print(f"<=== | Loading model: {repo} | ===>")
        try:
            # AutoImageProcessor handles ViT, SigLIP, and all other architectures
            try:
                processor = AutoImageProcessor.from_pretrained(repo)
            except Exception:
                processor = AutoFeatureExtractor.from_pretrained(repo)

            # AutoModelForImageClassification handles all architectures
            model = AutoModelForImageClassification.from_pretrained(repo)

            model.eval()
            real_idx, fake_idx = _resolve_indices(model)
            _ensemble.append((model, processor, real_idx, fake_idx, weight))
            print(f"<=== | Loaded: {repo} (real_idx={real_idx}, fake_idx={fake_idx}) | ===>")
        except Exception as e:
            print(f"<=== | FAILED to load {repo}: {e} | ===>")

    if not _ensemble:
        raise RuntimeError("No ensemble models could be loaded.")
    return _ensemble


# ── Template names ────────────────────────────────────────────────────────
index_template_name   = 'index.html'
predict_template_name = 'predict.html'
about_template_name   = 'about.html'


# ── Allowed video extensions ───────────────────────────────────────────────
ALLOWED_VIDEO_EXTENSIONS = {'mp4','gif','webm','avi','3gp','wmv','flv','mkv','mov'}

def allowed_video_file(filename):
    return filename.rsplit('.', 1)[-1].lower() in ALLOWED_VIDEO_EXTENSIONS


# ── Allowed image extensions ───────────────────────────────────────────────
ALLOWED_IMAGE_EXTENSIONS = {'jpg','jpeg','png','webp','bmp','tiff','tif'}

def allowed_image_file(filename):
    return filename.rsplit('.', 1)[-1].lower() in ALLOWED_IMAGE_EXTENSIONS


# ── Ensemble prediction ───────────────────────────────────────────────────
def predict_frames(frames):
    """
    Run all loaded ensemble models on each frame, weighted-average the
    softmax probabilities, and return the final verdict.

    Returns:
        label        : "REAL" or "FAKE"
        confidence   : 0-100 float (winning class probability)
        model_results: list of dicts  [{name, label, real_pct, fake_pct}, ...]
    """
    ensemble = get_ensemble()

    # Weighted sum accumulators
    total_weight = sum(w for _, _, _, _, w in ensemble)
    weighted_real = 0.0
    weighted_fake = 0.0
    model_results = []

    for model, processor, real_idx, fake_idx, weight in ensemble:
        repo_name = model.config._name_or_path if hasattr(model.config, '_name_or_path') else "model"
        short_name = repo_name.split('/')[-1]

        frame_probs = []
        for frame in frames:
            pil_img = pImage.fromarray(frame).convert("RGB")
            inputs  = processor(images=pil_img, return_tensors="pt")
            with torch.no_grad():
                logits = model(**inputs).logits
                probs  = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()
                if isinstance(probs, float):   # edge case: single-class output
                    probs = [probs, 1.0 - probs]
            frame_probs.append(probs)

        avg      = np.mean(frame_probs, axis=0)
        real_p   = float(avg[real_idx])
        fake_p   = float(avg[fake_idx])

        weighted_real += real_p * weight
        weighted_fake += fake_p * weight

        m_label = "REAL" if real_p >= fake_p else "FAKE"
        model_results.append({
            'name':     short_name,
            'label':    m_label,
            'real_pct': round(real_p * 100, 1),
            'fake_pct': round(fake_p * 100, 1),
        })

    final_real = weighted_real / total_weight
    final_fake = weighted_fake / total_weight

    # Count how many models voted each way
    real_votes = sum(1 for r in model_results if r['label'] == 'REAL')
    fake_votes = len(model_results) - real_votes

    # UNCERTAIN: models split OR winning margin < 15 percentage points
    margin = abs(final_real - final_fake) * 100
    if real_votes != len(model_results) and fake_votes != len(model_results) and margin < 15:
        # Models are split — call it UNCERTAIN, report the leaning side
        leaning = "REAL" if final_real >= final_fake else "FAKE"
        return "UNCERTAIN", round(max(final_real, final_fake) * 100, 1), model_results, leaning

    if final_real >= final_fake:
        return "REAL", round(final_real * 100, 1), model_results, "REAL"
    else:
        return "FAKE", round(final_fake * 100, 1), model_results, "FAKE"


# ── Views ─────────────────────────────────────────────────────────────────
def index(request):
    if request.method == 'GET':
        video_upload_form = VideoUploadForm()
        for key in ('file_name', 'preprocessed_images', 'faces_cropped_images'):
            request.session.pop(key, None)
        return render(request, index_template_name, {"form": video_upload_form})

    video_upload_form = VideoUploadForm(request.POST, request.FILES)
    if video_upload_form.is_valid():
        video_file      = video_upload_form.cleaned_data['upload_video_file']
        sequence_length = video_upload_form.cleaned_data['sequence_length']

        if video_file.content_type.split('/')[0] in settings.CONTENT_TYPES:
            if video_file.size > int(settings.MAX_UPLOAD_SIZE):
                video_upload_form.add_error("upload_video_file", "Maximum file size 100 MB")
                return render(request, index_template_name, {"form": video_upload_form})

        if sequence_length <= 0:
            video_upload_form.add_error("sequence_length", "Sequence Length must be greater than 0")
            return render(request, index_template_name, {"form": video_upload_form})

        if not allowed_video_file(video_file.name):
            video_upload_form.add_error("upload_video_file", "Only video files are allowed")
            return render(request, index_template_name, {"form": video_upload_form})

        video_file_ext  = video_file.name.split('.')[-1]
        saved_name      = 'uploaded_file_' + str(int(time.time())) + '.' + video_file_ext
        save_path       = os.path.join(settings.PROJECT_DIR, 'uploaded_videos', saved_name)

        with open(save_path, 'wb') as vf:
            shutil.copyfileobj(video_file, vf)

        request.session['file_name']       = save_path
        request.session['sequence_length'] = sequence_length
        return redirect('ml_app:predict')

    return render(request, index_template_name, {"form": video_upload_form})


def predict_page(request):
    if request.method != "GET":
        return redirect("ml_app:home")
    if 'file_name' not in request.session:
        return redirect("ml_app:home")

    video_file      = request.session['file_name']
    sequence_length = request.session.get('sequence_length', 20)
    video_file_name = os.path.basename(video_file)
    video_file_stem = os.path.splitext(video_file_name)[0]

    # ── Extract frames ────────────────────────────────────────────────────
    cap    = cv2.VideoCapture(video_file)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return render(request, predict_template_name, {"no_faces": True})

    print(f"Total frames in video: {len(frames)}")

    # Sample `sequence_length` frames evenly
    indices = np.linspace(0, len(frames) - 1, min(sequence_length, len(frames)), dtype=int)
    sampled = [frames[i] for i in indices]

    preprocessed_images  = []
    faces_cropped_images = []
    face_rgb_frames      = []   # for model inference
    padding = 40

    for idx, frame in enumerate(sampled):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Save preprocessed frame
        img_name  = f"{video_file_stem}_preprocessed_{idx+1}.png"
        img_path  = os.path.join(settings.PROJECT_DIR, 'uploaded_images', img_name)
        pImage.fromarray(rgb, 'RGB').save(img_path)
        preprocessed_images.append(img_name)

        # Detect & crop face
        locs = face_recognition.face_locations(rgb)
        if not locs:
            face_rgb_frames.append(rgb)   # use full frame if no face found
            continue

        top, right, bottom, left = locs[0]
        top2    = max(top    - padding, 0)
        bottom2 = min(bottom + padding, rgb.shape[0])
        left2   = max(left   - padding, 0)
        right2  = min(right  + padding, rgb.shape[1])
        face_crop = rgb[top2:bottom2, left2:right2]

        face_name = f"{video_file_stem}_cropped_faces_{idx+1}.png"
        face_path = os.path.join(settings.PROJECT_DIR, 'uploaded_images', face_name)
        pImage.fromarray(face_crop, 'RGB').save(face_path)
        faces_cropped_images.append(face_name)
        face_rgb_frames.append(face_crop)

    if not faces_cropped_images:
        return render(request, predict_template_name, {"no_faces": True})

    # ── Run inference ─────────────────────────────────────────────────────
    try:
        output, confidence, model_results, leaning = predict_frames(face_rgb_frames)
        print(f"Prediction: {output}  Confidence: {confidence}%  Leaning: {leaning}")
    except Exception as e:
        print(f"Inference error: {e}")
        return render(request, 'cuda_full.html')

    context = {
        'preprocessed_images':  preprocessed_images,
        'faces_cropped_images': faces_cropped_images,
        'original_video':       video_file_name,
        'output':               output,
        'leaning':              leaning,
        'confidence':           confidence,
        'model_results':        model_results,
    }
    return render(request, predict_template_name, context)


def about(request):
    return render(request, about_template_name)

def handler404(request, exception):
    return render(request, '404.html', status=404)

def cuda_full(request):
    return render(request, 'cuda_full.html')


# ── Image deepfake detection ───────────────────────────────────────────────

def image_index(request):
    """Landing page for image deepfake detection."""
    if request.method == 'GET':
        image_upload_form = ImageUploadForm()
        request.session.pop('image_file_name', None)
        return render(request, 'image_index.html', {'form': image_upload_form})

    image_upload_form = ImageUploadForm(request.POST, request.FILES)
    if image_upload_form.is_valid():
        image_file = image_upload_form.cleaned_data['upload_image_file']

        if not allowed_image_file(image_file.name):
            image_upload_form.add_error('upload_image_file', 'Only image files are allowed (JPG, PNG, WEBP, BMP, TIFF)')
            return render(request, 'image_index.html', {'form': image_upload_form})

        if image_file.size > int(settings.MAX_UPLOAD_SIZE):
            image_upload_form.add_error('upload_image_file', 'Maximum file size 100 MB')
            return render(request, 'image_index.html', {'form': image_upload_form})

        image_file_ext  = image_file.name.rsplit('.', 1)[-1].lower()
        saved_name      = 'uploaded_image_' + str(int(time.time())) + '.' + image_file_ext
        save_path       = os.path.join(settings.PROJECT_DIR, 'uploaded_images', saved_name)

        with open(save_path, 'wb') as f:
            shutil.copyfileobj(image_file, f)

        request.session['image_file_name'] = save_path
        return redirect('ml_app:image_predict')

    return render(request, 'image_index.html', {'form': image_upload_form})


def image_predict_page(request):
    """Run deepfake inference on the uploaded image and show results."""
    if request.method != 'GET':
        return redirect('ml_app:image_home')
    if 'image_file_name' not in request.session:
        return redirect('ml_app:image_home')

    image_path      = request.session['image_file_name']
    image_file_name = os.path.basename(image_path)

    # ── Load image ────────────────────────────────────────────────────────
    try:
        img_pil = pImage.open(image_path).convert('RGB')
        img_np  = np.array(img_pil)
    except Exception as e:
        print(f"Image load error: {e}")
        return render(request, 'image_predict.html', {'error': 'Could not open the uploaded image.'})

    # ── Detect face & crop ────────────────────────────────────────────────
    padding = 40
    locs    = face_recognition.face_locations(img_np)

    face_crop_name   = None
    face_rgb_frames  = []

    if locs:
        top, right, bottom, left = locs[0]
        top2    = max(top    - padding, 0)
        bottom2 = min(bottom + padding, img_np.shape[0])
        left2   = max(left   - padding, 0)
        right2  = min(right  + padding, img_np.shape[1])
        face_crop = img_np[top2:bottom2, left2:right2]

        stem          = os.path.splitext(image_file_name)[0]
        face_crop_name = stem + '_face_crop.png'
        face_crop_path = os.path.join(settings.PROJECT_DIR, 'uploaded_images', face_crop_name)
        pImage.fromarray(face_crop, 'RGB').save(face_crop_path)
        face_rgb_frames.append(face_crop)
    else:
        # No face found — run model on full image
        face_rgb_frames.append(img_np)

    # ── Run inference ─────────────────────────────────────────────────────
    try:
        output, confidence, model_results, leaning = predict_frames(face_rgb_frames)
        print(f"Image Prediction: {output}  Confidence: {confidence}%  Leaning: {leaning}")
    except Exception as e:
        print(f"Image inference error: {e}")
        return render(request, 'cuda_full.html')

    context = {
        'original_image':  image_file_name,
        'face_crop_image': face_crop_name,
        'face_detected':   bool(locs),
        'output':          output,
        'leaning':         leaning,
        'confidence':      confidence,
        'model_results':   model_results,
    }
    return render(request, 'image_predict.html', context)

