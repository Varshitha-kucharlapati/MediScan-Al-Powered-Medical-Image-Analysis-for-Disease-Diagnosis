from io import BytesIO
from pathlib import Path
import warnings
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError
from .model import load_model, predict

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 8 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000
app = FastAPI(title='MediScan – AI-Powered Medical Image Analysis for Disease Diagnosis')
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')

def get_model():
    try:
        return load_model(ROOT / 'models')
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return None

@app.get('/')
def home():
    return FileResponse(ROOT / 'static' / 'index.html')

@app.get('/api/status')
def status():
    return {'model_ready': get_model() is not None, 'educational_only': True}

def decode_image(raw):
    if not raw or len(raw) > MAX_BYTES:
        raise HTTPException(413, 'Upload a non-empty image no larger than 8 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as original:
                if original.format not in ('JPEG', 'PNG'):
                    raise ValueError('Unsupported format')
                if getattr(original, 'n_frames', 1) != 1:
                    raise ValueError('Multi-frame images are not supported')
                image = ImageOps.exif_transpose(original).convert('RGB')
                image.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(400, 'Invalid image. Use a valid single-frame JPEG or PNG under 20 megapixels.')
    if min(image.size) < 64:
        raise HTTPException(400, 'Image dimensions must be at least 64 × 64 pixels.')
    return image

@app.post('/api/analyze')
async def analyze(file: UploadFile = File(...)):
    try:
        raw = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    image = decode_image(raw)
    brightness = ImageStat.Stat(ImageOps.grayscale(image)).mean[0]
    result = {'width': image.width, 'height': image.height, 'brightness': round(brightness, 1),
              'quality_note': 'Very dark or bright image; review capture quality.' if brightness < 35 or brightness > 220 else 'Basic brightness check passed; image suitability is not established.',
              'scores': None, 'message': 'No trained model available. Only technical image checks were performed.'}
    model = get_model()
    if model is not None:
        result['scores'] = predict(model, image)
        result['message'] = 'Experimental model scores, not a diagnosis or calibrated disease probability.'
    return result
