#!/usr/bin/env python3
"""Generate improved piece template images for template matching."""
import cv2
import numpy as np
from pathlib import Path

PIECE_SIZE = 45
PIECES_DIR = Path(__file__).parent.parent / "chess_assistant" / "pieces"


def draw_white_pawn():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    cv2.circle(img, (22, 14), 9, 255, -1)
    cv2.rectangle(img, (16, 20), (29, 36), 255, -1)
    cv2.rectangle(img, (13, 34), (32, 39), 255, -1)
    return img

def draw_black_pawn():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    cv2.circle(img, (22, 14), 9, 200, -1)
    cv2.rectangle(img, (16, 20), (29, 36), 200, -1)
    cv2.rectangle(img, (13, 34), (32, 39), 200, -1)
    return img

def draw_white_knight():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    pts = np.array([[20, 3], [10, 36], [34, 36], [32, 16], [26, 6]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    cv2.circle(img, (17, 11), 3, 0, -1)
    return img

def draw_black_knight():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    pts = np.array([[20, 3], [10, 36], [34, 36], [32, 16], [26, 6]], np.int32)
    cv2.fillPoly(img, [pts], 200)
    cv2.circle(img, (17, 11), 3, 60, -1)
    return img

def draw_white_bishop():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    pts = np.array([[22, 2], [8, 36], [37, 36]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    cv2.circle(img, (22, 4), 4, 0, -1)
    cv2.rectangle(img, (10, 33), (35, 38), 255, -1)
    return img

def draw_black_bishop():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    pts = np.array([[22, 2], [8, 36], [37, 36]], np.int32)
    cv2.fillPoly(img, [pts], 200)
    cv2.circle(img, (22, 4), 4, 60, -1)
    cv2.rectangle(img, (10, 33), (35, 38), 200, -1)
    return img

def draw_white_rook():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    cv2.rectangle(img, (14, 8), (31, 38), 255, -1)
    cv2.rectangle(img, (10, 3), (16, 11), 255, -1)
    cv2.rectangle(img, (20, 3), (26, 11), 255, -1)
    cv2.rectangle(img, (30, 3), (36, 11), 255, -1)
    cv2.rectangle(img, (10, 36), (36, 40), 255, -1)
    return img

def draw_black_rook():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    cv2.rectangle(img, (14, 8), (31, 38), 200, -1)
    cv2.rectangle(img, (10, 3), (16, 11), 200, -1)
    cv2.rectangle(img, (20, 3), (26, 11), 200, -1)
    cv2.rectangle(img, (30, 3), (36, 11), 200, -1)
    cv2.rectangle(img, (10, 36), (36, 40), 200, -1)
    return img

def draw_white_queen():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    cv2.circle(img, (22, 20), 15, 255, -1)
    cv2.circle(img, (22, 20), 9, 0, -1)
    cv2.circle(img, (22, 20), 5, 255, -1)
    for angle in [0, 60, 120, 180, 240, 300]:
        x = int(22 + 12 * np.cos(np.radians(angle)))
        y = int(20 + 12 * np.sin(np.radians(angle)))
        cv2.circle(img, (x, y), 4, 255, -1)
    cv2.rectangle(img, (12, 33), (33, 38), 255, -1)
    return img

def draw_black_queen():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    cv2.circle(img, (22, 20), 15, 200, -1)
    cv2.circle(img, (22, 20), 9, 60, -1)
    cv2.circle(img, (22, 20), 5, 200, -1)
    for angle in [0, 60, 120, 180, 240, 300]:
        x = int(22 + 12 * np.cos(np.radians(angle)))
        y = int(20 + 12 * np.sin(np.radians(angle)))
        cv2.circle(img, (x, y), 4, 200, -1)
    cv2.rectangle(img, (12, 33), (33, 38), 200, -1)
    return img

def draw_white_king():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    cv2.rectangle(img, (16, 12), (29, 38), 255, -1)
    cv2.rectangle(img, (12, 8), (33, 16), 255, -1)
    cv2.rectangle(img, (20, 1), (25, 12), 255, -1)
    cv2.rectangle(img, (16, 4), (29, 8), 255, -1)
    cv2.rectangle(img, (10, 36), (36, 40), 255, -1)
    return img

def draw_black_king():
    img = np.zeros((PIECE_SIZE, PIECE_SIZE), dtype=np.uint8)
    cv2.rectangle(img, (16, 12), (29, 38), 200, -1)
    cv2.rectangle(img, (12, 8), (33, 16), 200, -1)
    cv2.rectangle(img, (20, 1), (25, 12), 200, -1)
    cv2.rectangle(img, (16, 4), (29, 8), 200, -1)
    cv2.rectangle(img, (10, 36), (36, 40), 200, -1)
    return img


TEMPLATES = {
    "P": draw_white_pawn, "p": draw_black_pawn,
    "N": draw_white_knight, "n": draw_black_knight,
    "B": draw_white_bishop, "b": draw_black_bishop,
    "R": draw_white_rook, "r": draw_black_rook,
    "Q": draw_white_queen, "q": draw_black_queen,
    "K": draw_white_king, "k": draw_black_king,
}


def generate_templates():
    PIECES_DIR.mkdir(parents=True, exist_ok=True)
    for name, draw_fn in TEMPLATES.items():
        img = draw_fn()
        path = PIECES_DIR / f"{name}.png"
        cv2.imwrite(str(path), img)
        print(f"Created {path}")


if __name__ == "__main__":
    generate_templates()
