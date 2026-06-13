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
