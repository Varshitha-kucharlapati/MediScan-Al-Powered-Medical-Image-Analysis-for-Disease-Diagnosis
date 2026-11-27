# MediScan – AI-Powered Medical Image Analysis for Disease Diagnosis

An independent educational computer-vision prototype for eye-image classification. The title describes a research goal, not a clinically validated diagnostic product.

## Features
- Responsive image-analysis workspace, local preview and basic technical image checks.
- FastAPI endpoints with JPEG/PNG validation and upload-size restrictions.
- PyTorch CNN training pipeline for cataract, diabetic retinopathy, glaucoma and normal image classes.
- Validation accuracy, per-class recall, macro recall and confusion matrix during training.
- Experimental class-score visualization when locally trained weights are available.
- No persistent image storage, patient accounts, or bundled medical images.

## Run locally (Windows PowerShell)

Use Python 3.11 or 3.12. Open a terminal in the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn mediscan.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs.

**Without a trained model, the app performs only image checks and does not invent predictions.**

## Train your own model

Obtain a dataset you have permission to use. Prepare de-identified images, consistent image modalities, and reliable labels. Split by patient, not by image, before training to prevent leakage. Do not upload private medical images to GitHub.

```text
data/
  train/
    cataract/
    diabetic_retinopathy/
    glaucoma/
    normal/
  val/
    cataract/
    diabetic_retinopathy/
    glaucoma/
    normal/
```

Each folder needs authorized JPEG or PNG images. Keep a separate untouched patient-level test set for evaluation; the supplied script evaluates validation data only.

```powershell
python -m mediscan.train --data data --epochs 15
```

The script saves the best validation macro-recall checkpoint to `models/eye_cnn.pt` and metadata to `models/metadata.json`. Refresh the web page after training. Model scores are uncalibrated and should not be interpreted as disease probabilities. No clinical performance or accuracy is claimed.

## Architecture

Browser → FastAPI upload validation → Pillow image preprocessing → PyTorch CNN (if trained) → JSON results → browser visualization.

## Tests

```powershell
python -m pip install pytest httpx
python -m pytest -q
```

## Project maintainer

**Varshitha** — repository owner and maintainer.

This repository contains an independent implementation of an eye-image classification prototype. No third-party project source files, private data, or pretrained model weights are bundled. Contributions and experimental results should be documented as they are completed.

## Limitations

Educational use only; not a medical device. Image validation does not establish that an upload is a suitable eye image. The classifier has no out-of-distribution detector and cannot diagnose or rule out disease. No trained weights or dataset are provided. This local prototype is not suitable for public deployment or patient workflows; production would require authentication, rate limits, security review, privacy compliance and independent clinical validation.
