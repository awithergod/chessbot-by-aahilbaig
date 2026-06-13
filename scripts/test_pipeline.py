#!/usr/bin/env python3
"""Test the chess assistant pipeline with a screenshot or synthetic board."""
import sys
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from chess_assistant.detection.board import BoardDetector, BoardThemeDetector
from chess_assistant.detection.pieces import PieceRecognizer
from chess_assistant.utils.fen import board_to_fen, make_full_fen, validate_fen_pieces
from chess_assistant.engine.stockfish import StockfishEngine
from chess_assistant.config import Config


def create_lichess_board_image():
    """Create a realistic Lichess board image with pieces."""
    board = np.zeros((480, 480, 3), dtype=np.uint8)
    light_color = (181, 217, 240)  # Lichess light square BGR
    dark_color = (99, 136, 181)    # Lichess dark square BGR

    pieces = {
        (0, 0): "r", (0, 1): "n", (0, 2): "b", (0, 3): "q",
        (0, 4): "k", (0, 5): "b", (0, 6): "n", (0, 7): "r",
        (1, 0): "p", (1, 1): "p", (1, 2): "p", (1, 3): "p",
        (1, 4): "p", (1, 5): "p", (1, 6): "p", (1, 7): "p",
        (6, 0): "P", (6, 1): "P", (6, 2): "P", (6, 3): "P",
        (6, 4): "P", (6, 5): "P", (6, 6): "P", (6, 7): "P",
        (7, 0): "R", (7, 1): "N", (7, 2): "B", (7, 3): "Q",
        (7, 4): "K", (7, 5): "B", (7, 6): "N", (7, 7): "R",
    }

    sq_size = 60
    for r in range(8):
        for c in range(8):
            x1, y1 = c * sq_size, r * sq_size
            color = light_color if (r + c) % 2 == 0 else dark_color
            board[y1:y1 + sq_size, x1:x1 + sq_size] = color

            if (r, c) in pieces:
                piece = pieces[(r, c)]
                is_white = piece.isupper()
                center_x = x1 + sq_size // 2
                center_y = y1 + sq_size // 2

                if piece.lower() == "k":
                    pts = np.array([[center_x, center_y - 20],
                                    [center_x - 12, center_y + 15],
                                    [center_x + 12, center_y + 15]], np.int32)
                    piece_color = (255, 255, 255) if is_white else (20, 20, 20)
                    cv2.fillPoly(board, [pts], piece_color)
                    cv2.rectangle(board, (center_x - 15, center_y - 5), (center_x + 15, center_y + 15), piece_color, -1)
                elif piece.lower() == "q":
                    cv2.circle(board, (center_x, center_y - 8), 12, (255, 255, 255) if is_white else (20, 20, 20), -1)
                    cv2.rectangle(board, (center_x - 10, center_y), (center_x + 10, center_y + 18), (255, 255, 255) if is_white else (20, 20, 20), -1)
                elif piece.lower() == "r":
                    cv2.rectangle(board, (center_x - 12, center_y - 15), (center_x + 12, center_y + 18), (255, 255, 255) if is_white else (20, 20, 20), -1)
                    cv2.rectangle(board, (center_x - 15, center_y - 18), (center_x - 8, center_y - 12), (255, 255, 255) if is_white else (20, 20, 20), -1)
                    cv2.rectangle(board, (center_x - 4, center_y - 18), (center_x + 4, center_y - 12), (255, 255, 255) if is_white else (20, 20, 20), -1)
                    cv2.rectangle(board, (center_x + 8, center_y - 18), (center_x + 15, center_y - 12), (255, 255, 255) if is_white else (20, 20, 20), -1)
                elif piece.lower() == "b":
                    pts = np.array([[center_x, center_y - 18],
                                    [center_x - 10, center_y + 12],
                                    [center_x + 10, center_y + 12]], np.int32)
                    cv2.fillPoly(board, [pts], (255, 255, 255) if is_white else (20, 20, 20))
                    cv2.circle(board, (center_x, center_y - 18), 4, (255, 255, 255) if is_white else (20, 20, 20), -1)
                elif piece.lower() == "n":
                    pts = np.array([[center_x - 8, center_y + 15],
                                    [center_x, center_y - 18],
                                    [center_x + 12, center_y - 5],
                                    [center_x + 8, center_y + 15]], np.int32)
                    cv2.fillPoly(board, [pts], (255, 255, 255) if is_white else (20, 20, 20))
                elif piece.lower() == "p":
                    cv2.circle(board, (center_x, center_y - 8), 10, (255, 255, 255) if is_white else (20, 20, 20), -1)
                    cv2.rectangle(board, (center_x - 8, center_y), (center_x + 8, center_y + 15), (255, 255, 255) if is_white else (20, 20, 20), -1)

    padding = 100
    full_image = np.full((480 + padding * 2, 480 + padding * 2, 3), (240, 240, 240), dtype=np.uint8)
    full_image[padding:padding + 480, padding:padding + 480] = board
    return full_image, (padding, padding, 480, 480)


def run_pipeline(image_path=None):
    print("=" * 60)
    print("CHESS ASSISTANT PIPELINE TEST")
    print("=" * 60)

    if image_path and Path(image_path).exists():
        print(f"\nLoading screenshot: {image_path}")
        frame = cv2.imread(image_path)
        if frame is None:
            print("ERROR: Could not load image")
            return
    else:
        print("\nNo screenshot provided, using synthetic Lichess board")
        frame, expected_location = create_lichess_board_image()

    print(f"Frame size: {frame.shape[1]}x{frame.shape[0]}")

    print("\n--- Step 1: Board Detection ---")
    detector = BoardDetector(board_size=480)
    board_img, location = detector.detect_with_location(frame)
    if board_img is None:
        print("ERROR: Could not detect board")
        return
    print(f"Board detected at: {location}")
    print(f"Board image size: {board_img.shape[1]}x{board_img.shape[0]}")

    print("\n--- Step 2: Theme Detection ---")
    theme_detector = BoardThemeDetector()
    theme = theme_detector.detect_theme(board_img)
    print(f"Theme: {theme.name}")
    print(f"Light RGB: {theme.light_rgb}")
    print(f"Dark RGB: {theme.dark_rgb}")

    print("\n--- Step 3: Piece Recognition ---")
    config = Config()
    recognizer = PieceRecognizer(config)
    recognizer._current_theme = theme
    board_state = recognizer.recognize(board_img)

    print("\nBoard state (8x8 grid):")
    for i, row in enumerate(board_state):
        rank = 8 - i
        print(f"  {rank}: {row}")

    print("\n--- Step 4: FEN Generation ---")
    fen = board_to_fen(board_state)
    print(f"Board FEN: {fen}")

    if not fen:
        print("ERROR: Invalid FEN (empty)")
        return

    is_valid = validate_fen_pieces(fen)
    print(f"FEN valid: {is_valid}")

    if not is_valid:
        print("ERROR: FEN failed validation")
        return

    full_fen = make_full_fen(fen)
    print(f"Full FEN: {full_fen}")

    print("\n--- Step 5: Stockfish Analysis ---")
    try:
        engine = StockfishEngine(config)
        engine.start()
        result = engine.analyze(full_fen, depth=18)
        engine.stop()

        print(f"Best move: {result['best_move']}")
        print(f"From: {result['from_square']}")
        print(f"To: {result['to_square']}")
        print(f"Score: {result['score_cp']} cp ({result['score_cp']/100:+.2f})")
        print(f"PV: {' '.join(result['pv'][:5])}")
        print(f"Ponder: {result['ponder']}")
    except FileNotFoundError:
        print("ERROR: Stockfish not found. Run: python scripts/download_stockfish.py")
    except Exception as e:
        print(f"ERROR: Engine failed: {e}")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    run_pipeline(image_path)
