# VERIS: Deepfake Detection

A Flask web app that classifies uploaded face images as REAL or FAKE using a fine-tuned ResNet-50.

**Live demo:** https://deepfake-detection-platform.onrender.com/

## Features
- Transfer learning from an ImageNet-pretrained ResNet-50
- Image upload, with real and fake confidence scores
- Web interface

## Tech Stack
Python, PyTorch, OpenCV, Flask, scikit-learn

## Run Locally
```bash
git lfs install
git clone https://github.com/Siddu294/deepfake-detection-platform
cd deepfake-detection-platform
pip install torch torchvision
pip install -r requirements.txt
flask --app src.app run
```

## Limitations
- The live demo is intended for images only.
- Images are classified on the full frame, without face cropping.
- Results may not generalize to deepfake methods outside the training data.
