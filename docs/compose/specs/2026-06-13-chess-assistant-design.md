# Chess Assistant — Design Spec

## [S1] Problem

Build a desktop application that detects any chessboard on screen, recognizes pieces, converts to FEN, queries Stockfish for the best move, and displays it as a transparent overlay.

## [S2] Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Screen capture | `mss` (fast, cross-platform) |
| Board/piece detection | OpenCV + pretrained CNN model |
| Chess logic | `python-chess` (FEN, validation, UCI) |
| Engine | Stockfish (UCI protocol, bundled + system fallback) |
| UI overlay | PyQt6 (transparent frameless window) |
| Control panel | PyQt6 (separate window) |
| Packaging | PyInstaller or similar |

## [S3] Project Structure

```
chess_assistant/
├── main.py                  # Entry point, app bootstrap
├── capture/
│   ├── screen.py            # mss screen capture, region selection
│   └── region.py            # ROI selector widget
├── detection/
│   ├── board.py             # Chessboard detection (OpenCV contours, perspective transform)
│   └── pieces.py            # Piece recognition (pretrained CNN inference)
├── engine/
│   ├── stockfish.py         # Stockfish UCI wrapper (locate bundled/system binary)
│   └── analyzer.py          # FEN → best move + eval
├── overlay/
│   ├── window.py            # Transparent overlay window (draws arrows/highlights)
│   └── arrows.py            # Arrow/highlight rendering helpers
├── ui/
│   ├── panel.py             # Control panel (start/stop, FEN display, eval bar)
│   └── region_selector.py   # Screen region picker
├── utils/
│   ├── fen.py               # Board state → FEN string
│   └── hotkeys.py           # Global hotkey registration
├── models/                  # Pretrained piece recognition model files
├── assets/                  # Icons, sounds
└── config.py                # App settings (default engine path, FPS, hotkeys)
```

## [S4] Core Pipeline

### 4.1 Screen Capture (`capture/screen.py`)
- Uses `mss` for fast screen grabs
- User selects region via `capture/region.py` (crosshair cursor, drag to select)
- Default: full screen; region mode for performance
- Target: 15 FPS capture rate, skip frames if processing is slow

### 4.2 Board Detection (`detection/board.py`)
- Convert frame to grayscale, apply adaptive threshold
- Find largest quadrilateral contour (chessboard)
- Four-point perspective transform → top-down 450x450 px normalized board
- Detect board orientation (rank/file labels if visible, or default white-at-bottom)
- Return: board image (450x450), square coordinates mapping

### 4.3 Piece Recognition (`detection/pieces.py`)
- Split normalized board into 64 squares (each ~56x56 px)
- Feed each square through pretrained CNN classifier
- Model outputs: empty, P, N, B, R, Q, K, p, n, b, r, q, k (13 classes)
- Batch inference for speed (all 64 squares in one forward pass)
- Confidence threshold: reject low-confidence predictions

### 4.4 FEN Generator (`utils/fen.py`)
- Map 8x8 piece grid → FEN piece placement string
- Turn: user-toggleable (default: white to move)
- Castling rights: user-toggleable (default: KQkq)
- En passant: user-toggleable (default: -)
- Validate FEN using `python-chess`

### 4.5 Stockfish Engine (`engine/stockfish.py`)
- Locate binary: check bundled path first, then system PATH
- Communicate via UCI protocol (subprocess stdin/stdout)
- Commands: `uci`, `isready`, `position fen <fen>`, `go depth <n>`
- Parse: `bestmove`, `info score cp`, `info pv`
- Configurable: engine depth (default 18), time limit

### 4.6 Move Overlay (`overlay/window.py`)
- Frameless, always-on-top, transparent PyQt6 window
- Covers the detected board region
- Draw arrow from source square to target square
- Arrow style: colored line with arrowhead, semi-transparent
- Toggle visibility with hotkey (F8 default)
- Update position in real-time as engine finds better moves

### 4.7 Control Panel (`ui/panel.py`)
- Separate PyQt6 window (non-transparent)
- Displays: current FEN, best move, eval score, engine depth
- Controls: Start/Stop detection, Region select, Engine depth slider, FEN input (manual override)
- Always visible (or toggled with hotkey)

## [S5] Data Flow

```
Screen Frame (mss)
    ↓
Board Detection (OpenCV)
    ↓ [board image + square coords]
Piece Recognition (CNN)
    ↓ [8x8 piece grid]
FEN Generation
    ↓ [FEN string]
Stockfish Analysis
    ↓ [best move + eval]
Overlay Rendering (PyQt6)
    ↓ [arrow drawn on screen]
```

Target latency: <200ms per full cycle.

## [S6] Performance Strategy

- Frame skipping: if processing takes >100ms, skip next frame
- Region mode: only capture board region, not full screen
- Batch piece recognition: 64 squares in one CNN forward pass
- Engine depth: configurable, default 18 (balance speed/quality)
- Caching: if board position unchanged (same FEN), don't re-analyze

## [S7] Error Handling

- Board not detected: show status in panel, keep last known position
- Low-confidence piece detection: highlight uncertain squares, keep last known
- Stockfish not found: prompt user to locate binary or download
- Capture failure: retry with exponential backoff

## [S8] Testing Strategy

- Unit tests for FEN generation, board detection (with test images)
- Integration test: mock Stockfish responses
- Visual test: known board positions → verify correct FEN
- Manual test: Chess.com and Lichess in browser

## [S9] Development Phases

1. **Phase 1 — Scaffold + Engine**: Project structure, Stockfish integration, manual FEN input → best move in terminal
2. **Phase 2 — Board Detection**: Screen capture, board region detection, perspective transform
3. **Phase 3 — Piece Recognition**: CNN inference, FEN generation from detected board
4. **Phase 4 — Overlay**: Transparent PyQt6 overlay, arrow rendering, hotkeys
5. **Phase 5 — Control Panel + Polish**: Full UI, settings, performance optimization, packaging
