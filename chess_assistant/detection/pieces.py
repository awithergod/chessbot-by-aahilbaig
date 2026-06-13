import logging
from typing import Optional
import cv2
import numpy as np

from chess_assistant.config import Config

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn

    class PieceClassifier(nn.Module):
        def __init__(self, num_classes=13):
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
except ImportError:
    PieceClassifier = None


class PieceRecognizer:
    LABELS = ["", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._model = None
        self._load_model()

    def _load_model(self):
        try:
            import torch
            import torchvision.transforms as transforms

            self._transforms = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((56, 56)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            if self.config.model_path.exists() and PieceClassifier is not None:
                self._model = PieceClassifier()
                self._model.load_state_dict(torch.load(self.config.model_path, map_location="cpu", weights_only=True))
                self._model.eval()
        except Exception:
            logger.exception("Failed to load piece recognition model")
            self._model = None

    def recognize(self, board_image: np.ndarray) -> list[list[str]]:
        squares = self._split_squares(board_image)
        if self._model is not None:
            predictions = self._predict_batch(squares)
        else:
            predictions = self._predict_fallback(squares)

        grid = []
        for row in range(8):
            grid_row = []
            for col in range(8):
                idx = row * 8 + col
                grid_row.append(predictions[idx])
            grid.append(grid_row)
        return grid

    def _split_squares(self, board: np.ndarray) -> list[np.ndarray]:
        h, w = board.shape[:2]
        sq_h, sq_w = h // 8, w // 8
        squares = []
        for r in range(8):
            for c in range(8):
                y1, y2 = r * sq_h, (r + 1) * sq_h
                x1, x2 = c * sq_w, (c + 1) * sq_w
                square = board[y1:y2, x1:x2]
                square = cv2.resize(square, (56, 56))
                squares.append(square)
        return squares

    def _predict_batch(self, squares: list[np.ndarray]) -> list[str]:
        try:
            import torch

            tensors = torch.stack([self._transforms(s) for s in squares])
            with torch.no_grad():
                output = self._model(tensors)
                if isinstance(output, tuple):
                    output = output[-1]
                probs = torch.softmax(output, dim=1)
                confidences, indices = torch.max(probs, dim=1)
            results = []
            for i in range(len(squares)):
                if confidences[i] >= self.config.confidence_threshold:
                    results.append(self.LABELS[indices[i].item()])
                else:
                    results.append("")
            return results
        except (ImportError, AttributeError):
            output = self._model(squares)
            if isinstance(output, tuple):
                output = output[-1]
            output = np.asarray(output)
            exp_out = np.exp(output - output.max(axis=1, keepdims=True))
            probs = exp_out / exp_out.sum(axis=1, keepdims=True)
            confidences = probs.max(axis=1)
            indices = probs.argmax(axis=1)
            results = []
            for i in range(len(squares)):
                if confidences[i] >= self.config.confidence_threshold:
                    results.append(self.LABELS[int(indices[i])])
                else:
                    results.append("")
            return results

    def _predict_fallback(self, squares: list[np.ndarray]) -> list[str]:
        return [""] * len(squares)
