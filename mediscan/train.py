"""Train an experimental CNN with separately prepared train and validation folders."""
import argparse
import json
from pathlib import Path
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .model import EyeCNN, CLASSES, SIZE, preprocess

class EyeDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        for index, label in enumerate(CLASSES):
            folder = Path(root) / label
            files = sorted(p for p in folder.glob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
            if not files:
                raise ValueError(f'Missing images for {label} in {root}')
            self.samples.extend((p, index) for p in files)
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as im:
            return preprocess(im), label

def evaluate(model, loader, device):
    model.eval()
    confusion = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    with torch.inference_mode():
        for images, labels in loader:
            output = model(images.to(device)).argmax(1).cpu()
            for actual, predicted in zip(labels, output):
                confusion[actual, predicted] += 1
    correct = confusion.diag().float()
    recall = correct / confusion.sum(1).clamp_min(1)
    return {'accuracy': float(correct.sum() / confusion.sum()), 'macro_recall': float(recall.mean()),
            'per_class_recall': dict(zip(CLASSES, recall.tolist())), 'confusion_matrix': confusion.tolist()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('models'))
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch size must be positive')
    torch.manual_seed(42)
    train = DataLoader(EyeDataset(args.data / 'train'), batch_size=args.batch_size, shuffle=True)
    val = DataLoader(EyeDataset(args.data / 'val'), batch_size=args.batch_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EyeCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        for images, labels in train:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        metrics = evaluate(model, val, device)
        print(f'Epoch {epoch+1}: loss={loss_sum/len(train.dataset):.4f}, validation={metrics}', flush=True)
        if metrics['macro_recall'] > best:
            best = metrics['macro_recall']
            torch.save(model.state_dict(), args.out / 'eye_cnn.pt')
            metadata = {'architecture': 'EyeCNN-v1', 'classes': list(CLASSES), 'image_size': SIZE,
                        'selected_epoch': epoch+1, 'validation_metrics': metrics,
                        'train_count': len(train.dataset), 'validation_count': len(val.dataset),
                        'clinical_validation': False}
            (args.out / 'metadata.json').write_text(json.dumps(metadata, indent=2))
if __name__ == '__main__':
    main()
