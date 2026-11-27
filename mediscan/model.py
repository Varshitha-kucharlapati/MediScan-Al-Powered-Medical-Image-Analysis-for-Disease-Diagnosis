from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

CLASSES = ('cataract', 'diabetic_retinopathy', 'glaucoma', 'normal')
SIZE = 128

class EyeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, len(CLASSES)))
    def forward(self, x):
        return self.head(self.features(x))

def preprocess(image):
    image = ImageOps.exif_transpose(image).convert('RGB')
    image = ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())

def load_model(directory):
    directory = Path(directory)
    meta = json.loads((directory / 'metadata.json').read_text())
    if meta.get('classes') != list(CLASSES) or meta.get('image_size') != SIZE or meta.get('architecture') != 'EyeCNN-v1':
        raise ValueError('Incompatible checkpoint metadata')
    model = EyeCNN()
    model.load_state_dict(torch.load(directory / 'eye_cnn.pt', map_location='cpu', weights_only=True))
    return model.eval()

def predict(model, image):
    with torch.inference_mode():
        scores = torch.softmax(model(preprocess(image).unsqueeze(0)), dim=1)[0].tolist()
    return [{'label': label, 'score': score} for label, score in zip(CLASSES, scores)]
