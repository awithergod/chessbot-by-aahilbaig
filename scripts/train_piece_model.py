import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from pathlib import Path

LABELS = ["", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
NUM_CLASSES = 13
IMG_SIZE = 56
SAMPLES_PER_CLASS = 1000
BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-3
MODEL_PATH = Path(__file__).resolve().parent.parent / "chess_assistant" / "models" / "piece_classifier.pth"


class PieceClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def _draw_pawn(img, color):
    cv2.circle(img, (28, 20), 8, color, -1)
    cv2.rectangle(img, (22, 28), (34, 48), color, -1)
    cv2.rectangle(img, (18, 46), (38, 52), color, -1)

def _draw_knight(img, color):
    pts = np.array([[28, 8], [40, 24], [36, 44], [20, 44], [16, 24]], np.int32)
    cv2.fillPoly(img, [pts], color)
    cv2.circle(img, (24, 18), 3, (0, 0, 0) if color[0] > 128 else (255, 255, 255), -1)
    cv2.rectangle(img, (18, 46), (38, 52), color, -1)

def _draw_bishop(img, color):
    cv2.circle(img, (28, 10), 6, color, -1)
    pts = np.array([[28, 4], [32, 10], [24, 10]], np.int32)
    cv2.fillPoly(img, [pts], color)
    cv2.rectangle(img, (22, 16), (34, 44), color, -1)
    cv2.rectangle(img, (18, 46), (38, 52), color, -1)

def _draw_rook(img, color):
    for x in [18, 24, 30, 36]:
        cv2.rectangle(img, (x, 8), (x + 4, 16), color, -1)
    cv2.rectangle(img, (18, 16), (38, 44), color, -1)
    cv2.rectangle(img, (18, 46), (38, 52), color, -1)

def _draw_queen(img, color):
    for angle in range(0, 360, 45):
        cx = int(28 + 12 * np.cos(np.radians(angle)))
        cy = int(18 + 12 * np.sin(np.radians(angle)))
        cv2.circle(img, (cx, cy), 4, color, -1)
    cv2.rectangle(img, (22, 18), (34, 44), color, -1)
    cv2.rectangle(img, (18, 46), (38, 52), color, -1)

def _draw_king(img, color):
    cv2.rectangle(img, (26, 6), (30, 16), color, -1)
    cv2.rectangle(img, (22, 12), (34, 16), color, -1)
    cv2.rectangle(img, (22, 16), (34, 44), color, -1)
    cv2.rectangle(img, (18, 46), (38, 52), color, -1)

DRAW_FNS = {
    1: _draw_pawn, 7: _draw_pawn,
    2: _draw_knight, 8: _draw_knight,
    3: _draw_bishop, 9: _draw_bishop,
    4: _draw_rook, 10: _draw_rook,
    5: _draw_queen, 11: _draw_queen,
    6: _draw_king, 12: _draw_king,
}

WHITE = (240, 240, 240)
BLACK = (50, 50, 50)


def generate_sample(class_idx):
    board_light = (240, 217, 181)
    board_dark = (181, 136, 99)
    is_dark_square = np.random.random() > 0.5
    bg_color = board_dark if is_dark_square else board_light

    img = np.full((IMG_SIZE, IMG_SIZE, 3), bg_color, dtype=np.uint8)

    if class_idx == 0:
        pass
    else:
        color = WHITE if class_idx <= 6 else BLACK
        shift_x = np.random.randint(-3, 4)
        shift_y = np.random.randint(-3, 4)
        canvas = np.zeros_like(img)
        DRAW_FNS[class_idx](canvas, color)
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (IMG_SIZE, IMG_SIZE))
        mask = canvas.sum(axis=2) > 0
        img[mask] = canvas[mask]

    noise = np.random.randint(-10, 11, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if np.random.random() > 0.5:
        angle = np.random.uniform(-8, 8)
        M = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderValue=bg_color)

    return img


class SyntheticPieceDataset(Dataset):
    def __init__(self, samples_per_class=SAMPLES_PER_CLASS):
        self.samples = []
        for cls in range(NUM_CLASSES):
            for _ in range(samples_per_class):
                self.samples.append(cls)
        self.targets = self.samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cls = self.samples[idx]
        img = generate_sample(cls)
        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor, cls


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = SyntheticPieceDataset()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = PieceClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)
        avg_loss = total_loss / total
        acc = correct / total
        print(f"Epoch {epoch}/{EPOCHS}  loss={avg_loss:.4f}  acc={acc:.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
