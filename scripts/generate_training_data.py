import cv2
import numpy as np
from pathlib import Path

SAMPLES_PER_CLASS = 1000
IMG_SIZE = 56
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "piece_dataset"
LABELS = ["empty", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]

WHITE = (240, 240, 240)
BLACK = (50, 50, 50)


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


def generate_sample(class_idx):
    board_light = (240, 217, 181)
    board_dark = (181, 136, 99)
    is_dark_square = np.random.random() > 0.5
    bg_color = board_dark if is_dark_square else board_light

    img = np.full((IMG_SIZE, IMG_SIZE, 3), bg_color, dtype=np.uint8)

    if class_idx != 0:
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


def main():
    for cls_idx, label in enumerate(LABELS):
        class_dir = OUTPUT_DIR / label
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(SAMPLES_PER_CLASS):
            img = generate_sample(cls_idx)
            cv2.imwrite(str(class_dir / f"{i:04d}.png"), img)
        print(f"Generated {SAMPLES_PER_CLASS} samples for class '{label}' ({cls_idx})")
    print(f"Dataset saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
