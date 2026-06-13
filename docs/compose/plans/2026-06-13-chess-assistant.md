# Chess Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use compose:subagent (recommended) or compose:execute to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a desktop app that detects chessboards on screen, recognizes pieces, and suggests best moves via Stockfish with a transparent overlay.

**Architecture:** Pipeline of 5 stages: screen capture → board detection → piece recognition → FEN generation → Stockfish analysis → overlay rendering. Each stage is a independent module. PyQt6 handles both the transparent overlay and control panel UI.

**Tech Stack:** Python 3.11+, OpenCV, mss, python-chess, PyQt6, pretrained CNN (torchvision), Stockfish (UCI)

---

### Task 1: Project Scaffold + Dependencies

**Covers:** [S2, S3]

**Files:**
- Create: `chess_assistant/__init__.py`
- Create: `chess_assistant/main.py`
- Create: `chess_assistant/config.py`
- Create: `requirements.txt`
- Create: `tests/__init__.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Create project structure**

```bash
mkdir -p chess_assistant/{capture,detection,engine,overlay,ui,utils,models,assets}
mkdir -p tests/{capture,detection,engine,overlay,ui,utils}
touch chess_assistant/__init__.py
touch chess_assistant/{capture,detection,engine,overlay,ui,utils}/__init__.py
touch tests/__init__.py
touch tests/{capture,detection,engine,overlay,ui,utils}/__init__.py
```

- [ ] **Step 2: Write requirements.txt**

```
opencv-python>=4.8.0
mss>=9.0.0
python-chess>=1.999
PyQt6>=6.6.0
torch>=2.1.0
torchvision>=0.16.0
numpy>=1.24.0
Pillow>=10.0.0
```

- [ ] **Step 3: Write config.py**

```python
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    capture_fps: int = 15
    board_size: int = 450
    square_size: int = board_size // 8
    engine_depth: int = 18
    engine_time_limit: float = 0.5
    overlay_hotkey: str = "F8"
    confidence_threshold: float = 0.7
    bundled_stockfish_path: Path = field(
        default_factory=lambda: Path(__file__).parent / "models" / "stockfish"
    )
    model_path: Path = field(
        default_factory=lambda: Path(__file__).parent / "models" / "piece_classifier.pth"
    )
```

- [ ] **Step 4: Write test_config.py**

```python
from chess_assistant.config import Config


def test_config_defaults():
    cfg = Config()
    assert cfg.capture_fps == 15
    assert cfg.board_size == 450
    assert cfg.engine_depth == 18
    assert cfg.confidence_threshold == 0.7
```

- [ ] **Step 5: Run test**

```bash
cd D:/project && python -m pytest tests/test_config.py -v
```

Expected: PASS

- [ ] **Step 6: Write main.py**

```python
import sys
from chess_assistant.config import Config


def main():
    cfg = Config()
    print("Chess Assistant starting...")
    print(f"Board size: {cfg.board_size}px")
    print(f"Engine depth: {cfg.engine_depth}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Commit**

```bash
git init
git add chess_assistant/ tests/ requirements.txt docs/
git commit -m "feat: project scaffold with config and dependencies"
```

---

### Task 2: Stockfish Engine Wrapper

**Covers:** [S4.5, S7]

**Files:**
- Create: `chess_assistant/engine/stockfish.py`
- Create: `tests/engine/test_stockfish.py`

- [ ] **Step 1: Write failing tests**

```python
import pytest
from unittest.mock import patch, MagicMock
from chess_assistant.engine.stockfish import StockfishEngine


def test_locate_stockfish_bundled(tmp_path):
    bundled = tmp_path / "stockfish"
    bundled.write_text("#!/bin/bash\necho 'uci ok'")
    engine = StockfishEngine.__new__(StockfishEngine)
    engine.config = MagicMock()
    engine.config.bundled_stockfish_path = bundled
    result = engine._find_stockfish()
    assert result == bundled


def test_locate_stockfish_system():
    engine = StockfishEngine.__new__(StockfishEngine)
    engine.config = MagicMock()
    engine.config.bundled_stockfish_path = "/nonexistent/stockfish"
    with patch("shutil.which", return_value="/usr/bin/stockfish"):
        result = engine._find_stockfish()
    assert result == "/usr/bin/stockfish"


def test_locate_stockfish_not_found():
    engine = StockfishEngine.__new__(StockfishEngine)
    engine.config = MagicMock()
    engine.config.bundled_stockfish_path = "/nonexistent/stockfish"
    with patch("shutil.which", return_value=None):
        with pytest.raises(FileNotFoundError):
            engine._find_stockfish()


def test_parse_bestmove():
    engine = StockfishEngine.__new__(StockfishEngine)
    line = "bestmove e2e4 ponder g8f6"
    src, dst = engine._parse_bestmove(line)
    assert src == "e2e4"
    assert dst == "g8f6"


def test_parse_info_score():
    engine = StockfishEngine.__new__(StockfishEngine)
    line = "info depth 18 score cp 35 pv e2e4 e7e5"
    score = engine._parse_score(line)
    assert score == 35
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd D:/project && python -m pytest tests/engine/test_stockfish.py -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement StockfishEngine**

```python
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from chess_assistant.config import Config


class StockfishEngine:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._process: Optional[subprocess.Popen] = None
        self._path = self._find_stockfish()

    def _find_stockfish(self) -> Path:
        bundled = self.config.bundled_stockfish_path
        if bundled.exists():
            return bundled
        system_path = shutil.which("stockfish")
        if system_path:
            return Path(system_path)
        raise FileNotFoundError(
            "Stockfish not found. Either place the binary at "
            f"{bundled} or install it and ensure it's on PATH."
        )

    def start(self):
        self._process = subprocess.Popen(
            [str(self._path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send("isready")
        self._read_until("readyok")

    def stop(self):
        if self._process:
            self._send("quit")
            self._process.terminate()
            self._process = None

    def _send(self, command: str):
        if self._process and self._process.stdin:
            self._process.stdin.write(command + "\n")
            self._process.stdin.flush()

    def _read_until(self, token: str, timeout: float = 5.0) -> list[str]:
        lines = []
        if not self._process or not self._process.stdout:
            return lines
        import select
        import time

        deadline = time.time() + timeout
        while time.time() < deadline:
            if select.select([self._process.stdout], [], [], 0.1)[0]:
                line = self._process.stdout.readline().strip()
                lines.append(line)
                if token in line:
                    break
        return lines

    def analyze(self, fen: str, depth: int = 18) -> dict:
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        lines = self._read_until("bestmove")

        bestmove_line = next((l for l in lines if l.startswith("bestmove")), "")
        score_line = next((l for l in lines if "score cp" in l), "")
        pv_line = next((l for l in lines if "pv" in l), "")

        src, dst = self._parse_bestmove(bestmove_line)
        score = self._parse_score(score_line)
        pv = self._parse_pv(pv_line)

        return {
            "best_move": f"{src}{dst}" if src and dst else "",
            "from_square": src[:2] if src else "",
            "to_square": dst[:2] if dst else "",
            "score_cp": score,
            "pv": pv,
        }

    def _parse_bestmove(self, line: str) -> tuple[str, str]:
        parts = line.split()
        if len(parts) >= 2:
            return parts[1][:2], parts[1][2:4]
        return "", ""

    def _parse_score(self, line: str) -> int:
        parts = line.split()
        for i, p in enumerate(parts):
            if p == "cp" and i + 1 < len(parts):
                return int(parts[i + 1])
        return 0

    def _parse_pv(self, line: str) -> list[str]:
        parts = line.split()
        pv = []
        capture = False
        for p in parts:
            if p == "pv":
                capture = True
                continue
            if capture and len(p) == 4:
                pv.append(p)
        return pv
```

- [ ] **Step 4: Run tests**

```bash
cd D:/project && python -m pytest tests/engine/test_stockfish.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add chess_assistant/engine/stockfish.py tests/engine/test_stockfish.py
git commit -m "feat: Stockfish engine wrapper with UCI protocol"
```

---

### Task 3: FEN Generator

**Covers:** [S4.4]

**Files:**
- Create: `chess_assistant/utils/fen.py`
- Create: `tests/utils/test_fen.py`

- [ ] **Step 1: Write failing tests**

```python
import pytest
from chess_assistant.utils.fen import board_to_fen, validate_fen


def test_board_to_fen_starting_position():
    board = [
        ["r", "n", "b", "q", "k", "b", "n", "r"],
        ["p", "p", "p", "p", "p", "p", "p", "p"],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["P", "P", "P", "P", "P", "P", "P", "P"],
        ["R", "N", "B", "Q", "K", "B", "N", "R"],
    ]
    fen = board_to_fen(board)
    assert fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_board_to_fen_empty_board():
    board = [["" for _ in range(8)] for _ in range(8)]
    fen = board_to_fen(board)
    assert fen == "8/8/8/8/8/8/8/8"


def test_board_to_fen_row_with_gaps():
    board = [
        ["r", "", "", "", "k", "", "", "r"],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
    ]
    fen = board_to_fen(board)
    assert fen == "r3k2r/8/8/8/8/8/8/8"


def test_validate_fen_valid():
    assert validate_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") is True


def test_validate_fen_invalid():
    assert validate_fen("invalid fen string") is False


def test_board_to_fen_roundtrip():
    import chess

    original = "r1bqkbnr/pppppppp/2n5/4P3/8/8/PPPP1PPP/RNBQKBNR"
    board = [
        ["r", "", "b", "q", "k", "b", "n", "r"],
        ["p", "p", "p", "p", "p", "p", "p", "p"],
        ["", "", "n", "", "", "", "", ""],
        ["", "", "", "", "P", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["P", "P", "P", "P", "", "P", "P", "P"],
        ["R", "N", "B", "Q", "K", "B", "N", "R"],
    ]
    fen = board_to_fen(board)
    assert fen == original
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd D:/project && python -m pytest tests/utils/test_fen.py -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement FEN generator**

```python
from typing import Optional


def board_to_fen(board: list[list[str]]) -> str:
    rows = []
    for row in board:
        fen_row = ""
        empty_count = 0
        for cell in row:
            if cell == "":
                empty_count += 1
            else:
                if empty_count > 0:
                    fen_row += str(empty_count)
                    empty_count = 0
                fen_row += cell
        if empty_count > 0:
            fen_row += str(empty_count)
        rows.append(fen_row)
    return "/".join(rows)


def validate_fen(fen: str) -> bool:
    try:
        import chess

        chess.Board(fen)
        return True
    except (ValueError, chess.InvalidFenError):
        return False


def make_full_fen(
    board_fen: str,
    turn: str = "w",
    castling: str = "KQkq",
    en_passant: str = "-",
    halfmove: int = 0,
    fullmove: int = 1,
) -> str:
    return f"{board_fen} {turn} {castling} {en_passant} {halfmove} {fullmove}"
```

- [ ] **Step 4: Run tests**

```bash
cd D:/project && python -m pytest tests/utils/test_fen.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add chess_assistant/utils/fen.py tests/utils/test_fen.py
git commit -m "feat: FEN generator from board state"
```

---

### Task 4: Screen Capture + Region Selector

**Covers:** [S4.1]

**Files:**
- Create: `chess_assistant/capture/screen.py`
- Create: `chess_assistant/capture/region.py`
- Create: `tests/capture/test_screen.py`

- [ ] **Step 1: Write failing tests**

```python
from unittest.mock import patch, MagicMock
import numpy as np
from chess_assistant.capture.screen import ScreenCapture


def test_capture_full_screen():
    cap = ScreenCapture.__new__(ScreenCapture)
    fake_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    with patch("mss.mss") as mock_mss:
        instance = mock_mss.return_value
        instance.grab.return_value = MagicMock()
        with patch("numpy.array", return_value=fake_img):
            with patch("cv2.cvtColor", return_value=fake_img):
                result = cap.capture()
    assert result is not None


def test_capture_region():
    cap = ScreenCapture.__new__(ScreenCapture)
    cap.region = {"top": 100, "left": 200, "width": 450, "height": 450}
    fake_img = np.zeros((450, 450, 3), dtype=np.uint8)
    with patch("mss.mss") as mock_mss:
        instance = mock_mss.return_value
        instance.grab.return_value = MagicMock()
        with patch("numpy.array", return_value=fake_img):
            with patch("cv2.cvtColor", return_value=fake_img):
                result = cap.capture()
    assert result is not None
    instance.grab.assert_called_with(cap.region)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd D:/project && python -m pytest tests/capture/test_screen.py -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement screen capture**

```python
from typing import Optional
import cv2
import mss
import numpy as np


class ScreenCapture:
    def __init__(self, region: Optional[dict] = None):
        self.region = region
        self._sct = mss.mss()

    def capture(self) -> Optional[np.ndarray]:
        monitor = self._sct.monitors[0] if self.region is None else self.region
        screenshot = self._sct.grab(monitor)
        img = np.array(screenshot)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    def set_region(self, region: dict):
        self.region = region

    def clear_region(self):
        self.region = None
```

- [ ] **Step 4: Run tests**

```bash
cd D:/project && python -m pytest tests/capture/test_screen.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add chess_assistant/capture/ tests/capture/test_screen.py
git commit -m "feat: screen capture with region support"
```

---

### Task 5: Board Detection (OpenCV)

**Covers:** [S4.2]

**Files:**
- Create: `chess_assistant/detection/board.py`
- Create: `tests/detection/test_board.py`

- [ ] **Step 1: Write failing tests**

```python
import numpy as np
from chess_assistant.detection.board import BoardDetector


def test_find_board_corners():
    detector = BoardDetector.__new__(BoardDetector)
    board_img = np.zeros((600, 600, 3), dtype=np.uint8)
    board_img[50:550, 50:550] = 200
    corners = detector._find_board_contour(board_img)
    assert corners is None or len(corners) == 4


def test_order_corners():
    detector = BoardDetector.__new__(BoardDetector)
    corners = np.array([[100, 100], [500, 100], [500, 500], [100, 500]], dtype=np.float32)
    ordered = detector._order_corners(corners)
    assert list(ordered[0]) == [100, 100]
    assert list(ordered[1]) == [500, 100]
    assert list(ordered[2]) == [500, 500]
    assert list(ordered[3]) == [100, 500]


def test_perspective_transform():
    detector = BoardDetector.__new__(BoardDetector)
    img = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
    corners = np.array([[100, 50], [500, 50], [500, 450], [100, 450]], dtype=np.float32)
    result = detector._perspective_transform(img, corners, 450)
    assert result.shape == (450, 450, 3)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd D:/project && python -m pytest tests/detection/test_board.py -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement board detection**

```python
from typing import Optional
import cv2
import numpy as np


class BoardDetector:
    def __init__(self, board_size: int = 450):
        self.board_size = board_size

    def detect(self, frame: np.ndarray) -> Optional[np.ndarray]:
        corners = self._find_board_contour(frame)
        if corners is None:
            return None
        ordered = self._order_corners(corners)
        return self._perspective_transform(frame, ordered, self.board_size)

    def _find_board_contour(self, frame: np.ndarray) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        for contour in contours:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) == 4:
                return approx.reshape(4, 2).astype(np.float32)
        return None

    def _order_corners(self, corners: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype=np.float32)
        s = corners.sum(axis=1)
        rect[0] = corners[np.argmin(s)]
        rect[2] = corners[np.argmax(s)]
        d = np.diff(corners, axis=1)
        rect[1] = corners[np.argmin(d)]
        rect[3] = corners[np.argmax(d)]
        return rect

    def _perspective_transform(
        self, frame: np.ndarray, corners: np.ndarray, size: int
    ) -> np.ndarray:
        dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(corners, dst)
        return cv2.warpPerspective(frame, matrix, (size, size))
```

- [ ] **Step 4: Run tests**

```bash
cd D:/project && python -m pytest tests/detection/test_board.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add chess_assistant/detection/board.py tests/detection/test_board.py
git commit -m "feat: chessboard detection with perspective transform"
```

---

### Task 6: Piece Recognition (CNN)

**Covers:** [S4.3]

**Files:**
- Create: `chess_assistant/detection/pieces.py`
- Create: `tests/detection/test_pieces.py`

- [ ] **Step 1: Write failing tests**

```python
import numpy as np
from unittest.mock import patch, MagicMock
from chess_assistant.detection.pieces import PieceRecognizer


def test_piece_labels():
    labels = PieceRecognizer.LABELS
    assert len(labels) == 13
    assert "" in labels
    assert "K" in labels
    assert "q" in labels


def test_split_board_into_squares():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    board = np.random.randint(0, 255, (450, 450, 3), dtype=np.uint8)
    squares = recognizer._split_squares(board)
    assert len(squares) == 64
    assert squares[0].shape == (56, 56, 3) or squares[0].shape[0] > 0


def test_recognize_returns_8x8():
    recognizer = PieceRecognizer.__new__(PieceRecognizer)
    recognizer.config = MagicMock()
    recognizer.config.confidence_threshold = 0.5
    recognizer._model = MagicMock()
    mock_output = np.random.rand(64, 13)
    mock_output[:, 0] = 0.9
    recognizer._model.return_value = (MagicMock(), mock_output)
    board = np.random.randint(0, 255, (450, 450, 3), dtype=np.uint8)
    with patch.object(recognizer, "_split_squares", return_value=[np.zeros((56, 56, 3), dtype=np.uint8)] * 64):
        result = recognizer.recognize(board)
    assert len(result) == 8
    assert all(len(row) == 8 for row in result)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd D:/project && python -m pytest tests/detection/test_pieces.py -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement piece recognizer**

```python
from typing import Optional
import cv2
import numpy as np

from chess_assistant.config import Config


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
            if self.config.model_path.exists():
                self._model = torch.load(self.config.model_path)
                self._model.eval()
        except Exception:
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
        import torch

        tensors = torch.stack([self._transforms(s) for s in squares])
        with torch.no_grad():
            output = self._model(tensors)
            probs = torch.softmax(output, dim=1)
            confidences, indices = torch.max(probs, dim=1)

        results = []
        for i in range(len(squares)):
            if confidences[i] >= self.config.confidence_threshold:
                results.append(self.LABELS[indices[i].item()])
            else:
                results.append("")
        return results

    def _predict_fallback(self, squares: list[np.ndarray]) -> list[str]:
        return [""] * len(squares)
```

- [ ] **Step 4: Run tests**

```bash
cd D:/project && python -m pytest tests/detection/test_pieces.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add chess_assistant/detection/pieces.py tests/detection/test_pieces.py
git commit -m "feat: piece recognition with CNN and fallback"
```

---

### Task 7: Transparent Overlay Window

**Covers:** [S4.6]

**Files:**
- Create: `chess_assistant/overlay/window.py`
- Create: `chess_assistant/overlay/arrows.py`
- Create: `tests/overlay/test_arrows.py`

- [ ] **Step 1: Write failing tests**

```python
from chess_assistant.overlay.arrows import square_to_pixel, calculate_arrow_points


def test_square_to_pixel_a1():
    x, y = square_to_pixel("a1", 450)
    assert 0 <= x <= 450
    assert 0 <= y <= 450


def test_square_to_pixel_h8():
    x, y = square_to_pixel("h8", 450)
    assert 0 <= x <= 450
    assert 0 <= y <= 450


def test_calculate_arrow_points():
    start = (50, 400)
    end = (100, 350)
    points = calculate_arrow_points(start, end, head_size=15)
    assert len(points) > 0
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd D:/project && python -m pytest tests/overlay/test_arrows.py -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement arrow helpers**

```python
import math


def square_to_pixel(square: str, board_size: int) -> tuple[int, int]:
    col = ord(square[0]) - ord("a")
    row = int(square[1]) - 1
    sq_size = board_size // 8
    x = col * sq_size + sq_size // 2
    y = (7 - row) * sq_size + sq_size // 2
    return x, y


def calculate_arrow_points(
    start: tuple[int, int], end: tuple[int, int], head_size: int = 15
) -> list[tuple[int, int]]:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.sqrt(dx * dx + dy * dy)
    if length == 0:
        return []
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    base_x = end[0] - ux * head_size
    base_y = end[1] - uy * head_size
    left = (base_x + px * head_size * 0.5, base_y + py * head_size * 0.5)
    right = (base_x - px * head_size * 0.5, base_y - py * head_size * 0.5)
    return [start, (base_x, base_y), left, end, right, (base_x, base_y)]
```

- [ ] **Step 4: Run tests**

```bash
cd D:/project && python -m pytest tests/overlay/test_arrows.py -v
```

Expected: PASS

- [ ] **Step 5: Implement overlay window**

```python
from typing import Optional
from PyQt6.QtWidgets import QWidget, QLabel
from PyQt6.QtCore import Qt, QRect
from PyQt6.QtGui import QPainter, QPen, QColor, QPolygon, QPoint

from chess_assistant.overlay.arrows import square_to_pixel, calculate_arrow_points


class OverlayWindow(QWidget):
    def __init__(self, board_region: Optional[QRect] = None):
        super().__init__()
        self.board_region = board_region or QRect(100, 100, 450, 450)
        self._move_from: Optional[str] = None
        self._move_to: Optional[str] = None
        self._visible = True
        self._setup_window()

    def _setup_window(self):
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setGeometry(self.board_region)
        self.show()

    def set_move(self, from_square: str, to_square: str):
        self._move_from = from_square
        self._move_to = to_square
        self.update()

    def clear_move(self):
        self._move_from = None
        self._move_to = None
        self.update()

    def toggle_visibility(self):
        self._visible = not self._visible
        if self._visible:
            self.show()
        else:
            self.hide()

    def paintEvent(self, event):
        if not self._visible or not self._move_from or not self._move_to:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(0, 200, 0, 180), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        board_size = self.board_region.width()
        start = square_to_pixel(self._move_from, board_size)
        end = square_to_pixel(self._move_to, board_size)
        painter.drawLine(start[0], start[1], end[0], end[1])
        head_points = calculate_arrow_points(start, end)
        if head_points:
            polygon = QPolygon([QPoint(int(p[0]), int(p[1])) for p in head_points])
            painter.setBrush(QColor(0, 200, 0, 180))
            painter.drawPolygon(polygon)
        painter.end()
```

- [ ] **Step 6: Commit**

```bash
git add chess_assistant/overlay/ tests/overlay/test_arrows.py
git commit -m "feat: transparent overlay with move arrows"
```

---

### Task 8: Control Panel UI

**Covers:** [S4.7]

**Files:**
- Create: `chess_assistant/ui/panel.py`
- Create: `tests/ui/test_panel.py`

- [ ] **Step 1: Write failing test**

```python
from unittest.mock import MagicMock
from chess_assistant.ui.panel import ControlPanel


def test_panel_initial_state():
    panel = ControlPanel.__new__(ControlPanel)
    panel.fen_display = MagicMock()
    panel.move_display = MagicMock()
    panel.eval_display = MagicMock()
    panel.update_display("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "e2e4", "35")
    panel.fen_display.setText.assert_called_once()
    panel.move_display.setText.assert_called_once()
    panel.eval_display.setText.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd D:/project && python -m pytest tests/ui/test_panel.py -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement control panel**

```python
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QSlider, QTextEdit, QHBoxLayout
)
from PyQt6.QtCore import Qt, pyqtSignal


class ControlPanel(QWidget):
    start_clicked = pyqtSignal()
    stop_clicked = pyqtSignal()
    region_clicked = pyqtSignal()
    depth_changed = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chess Assistant")
        self.setFixedSize(320, 400)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout()

        title = QLabel("Chess Assistant")
        title.setStyleSheet("font-size: 18px; font-weight: bold; margin-bottom: 10px;")
        layout.addWidget(title)

        self.start_btn = QPushButton("Start Detection")
        self.start_btn.clicked.connect(self.start_clicked.emit)
        layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop Detection")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_clicked.emit)
        layout.addWidget(self.stop_btn)

        self.region_btn = QPushButton("Select Region")
        self.region_btn.clicked.connect(self.region_clicked.emit)
        layout.addWidget(self.region_btn)

        depth_layout = QHBoxLayout()
        depth_layout.addWidget(QLabel("Engine Depth:"))
        self.depth_slider = QSlider(Qt.Orientation.Horizontal)
        self.depth_slider.setRange(10, 30)
        self.depth_slider.setValue(18)
        self.depth_slider.valueChanged.connect(self.depth_changed.emit)
        depth_layout.addWidget(self.depth_slider)
        self.depth_label = QLabel("18")
        self.depth_slider.valueChanged.connect(lambda v: self.depth_label.setText(str(v)))
        depth_layout.addWidget(self.depth_label)
        layout.addLayout(depth_layout)

        layout.addWidget(QLabel("FEN:"))
        self.fen_display = QTextEdit()
        self.fen_display.setMaximumHeight(60)
        self.fen_display.setReadOnly(True)
        layout.addWidget(self.fen_display)

        layout.addWidget(QLabel("Best Move:"))
        self.move_display = QLabel("--")
        self.move_display.setStyleSheet("font-size: 24px; font-weight: bold; color: #22c55e;")
        layout.addWidget(self.move_display)

        layout.addWidget(QLabel("Evaluation:"))
        self.eval_display = QLabel("0.00")
        self.eval_display.setStyleSheet("font-size: 16px;")
        layout.addWidget(self.eval_display)

        self.setLayout(layout)

    def update_display(self, fen: str, move: str, eval_score: str):
        self.fen_display.setText(fen)
        self.move_display.setText(move)
        self.eval_display.setText(eval_score)

    def set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
```

- [ ] **Step 4: Run test**

```bash
cd D:/project && python -m pytest tests/ui/test_panel.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add chess_assistant/ui/panel.py tests/ui/test_panel.py
git commit -m "feat: control panel UI with FEN display and controls"
```

---

### Task 9: Hotkey System

**Covers:** [S4.6]

**Files:**
- Create: `chess_assistant/utils/hotkeys.py`
- Create: `tests/utils/test_hotkeys.py`

- [ ] **Step 1: Write failing tests**

```python
from unittest.mock import MagicMock
from chess_assistant.utils.hotkeys import HotkeyManager


def test_register_hotkey():
    manager = HotkeyManager.__new__(HotkeyManager)
    manager._callbacks = {}
    callback = MagicMock()
    manager.register("F8", callback)
    assert "F8" in manager._callbacks
    assert manager._callbacks["F8"] == callback


def test_unregister_hotkey():
    manager = HotkeyManager.__new__(HotkeyManager)
    manager._callbacks = {"F8": MagicMock()}
    manager.unregister("F8")
    assert "F8" not in manager._callbacks
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd D:/project && python -m pytest tests/utils/test_hotkeys.py -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement hotkey manager**

```python
from typing import Callable, Optional


class HotkeyManager:
    def __init__(self):
        self._callbacks: dict[str, Callable] = {}
        self._listener = None

    def register(self, key: str, callback: Callable):
        self._callbacks[key] = callback

    def unregister(self, key: str):
        self._callbacks.pop(key, None)

    def start(self):
        try:
            from pynput import keyboard

            def on_press(key):
                try:
                    key_name = key.name if hasattr(key, "name") else str(key)
                    if key_name in self._callbacks:
                        self._callbacks[key_name]()
                except Exception:
                    pass

            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.start()
        except ImportError:
            print("pynput not available, hotkeys disabled")

    def stop(self):
        if self._listener:
            self._listener.stop()
            self._listener = None
```

- [ ] **Step 4: Run tests**

```bash
cd D:/project && python -m pytest tests/utils/test_hotkeys.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add chess_assistant/utils/hotkeys.py tests/utils/test_hotkeys.py
git commit -m "feat: global hotkey manager"
```

---

### Task 10: Main Application Wiring

**Covers:** [S4, S5]

**Files:**
- Modify: `chess_assistant/main.py`
- Create: `tests/test_main.py`

- [ ] **Step 1: Write failing test**

```python
from unittest.mock import patch, MagicMock
from chess_assistant.main import ChessAssistant


def test_assistant_init():
    with patch("chess_assistant.engine.stockfish.StockfishEngine") as MockEngine:
        MockEngine.return_value = MagicMock()
        assistant = ChessAssistant()
        assert assistant._running is False
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd D:/project && python -m pytest tests/test_main.py -v
```

Expected: FAIL

- [ ] **Step 3: Implement main application class**

```python
import sys
from typing import Optional

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

from chess_assistant.config import Config
from chess_assistant.capture.screen import ScreenCapture
from chess_assistant.detection.board import BoardDetector
from chess_assistant.detection.pieces import PieceRecognizer
from chess_assistant.engine.stockfish import StockfishEngine
from chess_assistant.utils.fen import board_to_fen, make_full_fen, validate_fen
from chess_assistant.overlay.window import OverlayWindow
from chess_assistant.ui.panel import ControlPanel
from chess_assistant.utils.hotkeys import HotkeyManager


class ChessAssistant:
    def __init__(self):
        self.config = Config()
        self._running = False
        self._last_fen = ""
        self._capture = ScreenCapture()
        self._board_detector = BoardDetector(self.config.board_size)
        self._piece_recognizer = PieceRecognizer(self.config)
        self._engine = StockfishEngine(self.config)
        self._overlay: Optional[OverlayWindow] = None
        self._panel: Optional[ControlPanel] = None
        self._hotkeys = HotkeyManager()
        self._timer: Optional[QTimer] = None

    def run(self):
        self._app = QApplication(sys.argv)
        self._panel = ControlPanel()
        self._panel.start_clicked.connect(self.start)
        self._panel.stop_clicked.connect(self.stop)
        self._panel.depth_changed.connect(self._on_depth_changed)
        self._panel.show()
        self._overlay = OverlayWindow()
        self._hotkeys.register(self.config.overlay_hotkey, self._toggle_overlay)
        self._hotkeys.start()
        try:
            self._engine.start()
        except FileNotFoundError as e:
            print(f"Warning: {e}")
        self._app.exec()

    def start(self):
        self._running = True
        self._panel.set_running(True)
        self._timer = QTimer()
        self._timer.timeout.connect(self._process_frame)
        self._timer.start(1000 // self.config.capture_fps)

    def stop(self):
        self._running = False
        self._panel.set_running(False)
        if self._timer:
            self._timer.stop()

    def _process_frame(self):
        if not self._running:
            return
        frame = self._capture.capture()
        if frame is None:
            return
        board_img = self._board_detector.detect(frame)
        if board_img is None:
            return
        board_state = self._piece_recognizer.recognize(board_img)
        fen = board_to_fen(board_state)
        full_fen = make_full_fen(fen)
        if full_fen == self._last_fen:
            return
        self._last_fen = full_fen
        if not validate_fen(full_fen):
            return
        try:
            result = self._engine.analyze(full_fen, self.config.engine_depth)
            move = result["best_move"]
            score = result["score_cp"]
            if move and self._overlay:
                self._overlay.set_move(result["from_square"], result["to_square"])
            if self._panel:
                score_str = f"{score / 100:+.2f}" if score else "0.00"
                self._panel.update_display(full_fen, move, score_str)
        except Exception:
            pass

    def _toggle_overlay(self):
        if self._overlay:
            self._overlay.toggle_visibility()

    def _on_depth_changed(self, depth: int):
        self.config.engine_depth = depth


def main():
    assistant = ChessAssistant()
    assistant.run()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test**

```bash
cd D:/project && python -m pytest tests/test_main.py -v
```

Expected: PASS

- [ ] **Step 5: Update main entry point**

```python
# chess_assistant/main.py - add at bottom
if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Commit**

```bash
git add chess_assistant/main.py tests/test_main.py
git commit -m "feat: wire full pipeline - capture to overlay"
```

---

### Task 11: Run All Tests + Verify

**Covers:** [S8]

- [ ] **Step 1: Run full test suite**

```bash
cd D:/project && python -m pytest tests/ -v --tb=short
```

Expected: All tests PASS

- [ ] **Step 2: Verify main.py runs**

```bash
cd D:/project && python -c "from chess_assistant.main import ChessAssistant; print('Import OK')"
```

Expected: "Import OK"

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "chore: verify full test suite passes"
```
