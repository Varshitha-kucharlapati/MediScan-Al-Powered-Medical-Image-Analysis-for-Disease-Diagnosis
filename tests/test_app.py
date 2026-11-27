from io import BytesIO
from fastapi.testclient import TestClient
from PIL import Image
from mediscan.app import app
from mediscan.model import EyeCNN, predict

client = TestClient(app)
def sample(size=(128,128), color=(100,130,160)):
    f=BytesIO(); Image.new('RGB',size,color).save(f,format='PNG'); return f.getvalue()

def test_home():
    assert client.get('/').status_code == 200

def test_no_model(monkeypatch):
    monkeypatch.setattr('mediscan.app.get_model', lambda: None)
    assert client.get('/api/status').json()['model_ready'] is False
    result=client.post('/api/analyze',files={'file':('test.png',sample(),'image/png')})
    assert result.status_code == 200
    assert result.json()['scores'] is None
    assert result.json()['width']==128

def test_invalid():
    assert client.post('/api/analyze',files={'file':('bad.png',b'not image','image/png')}).status_code == 400

def test_tiny():
    assert client.post('/api/analyze',files={'file':('tiny.png',sample((16,16)),'image/png')}).status_code == 400

def test_size_limit():
    assert client.post('/api/analyze',files={'file':('large.png',b'x'*(8*1024*1024+1),'image/png')}).status_code == 413

def test_model_shape_only():
    # Random untrained weights: tests numerical plumbing, not medical accuracy.
    scores=predict(EyeCNN().eval(),Image.new('RGB',(128,128)))
    assert len(scores)==4
    assert abs(sum(s['score'] for s in scores)-1)<1e-5
