import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from chess_assistant.config import Config

logger = logging.getLogger(__name__)


class StockfishEngine:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._process: Optional[subprocess.Popen] = None
        self._path = self._find_stockfish()

    def _find_stockfish(self) -> Path:
        bundled = Path(self.config.bundled_stockfish_path)
        if bundled.exists():
            return bundled
        system_path = shutil.which("stockfish")
        if system_path:
            return Path(system_path)
        logger.info("Stockfish not found locally, attempting auto-download...")
        try:
            from scripts.download_stockfish import download_stockfish
            if download_stockfish() and bundled.exists():
                return bundled
        except Exception:
            logger.exception("Auto-download failed")
        raise FileNotFoundError(
            "Stockfish not found. Run `python scripts/download_stockfish.py` or "
            "install Stockfish and ensure it's on PATH."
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

    def _read_until(self, token: str, timeout: float = 30.0) -> list[str]:
        lines: list[str] = []
        if not self._process or not self._process.stdout:
            return lines

        result_lines: list[str] = []
        exception_holder: list = []

        def _reader():
            try:
                while True:
                    line = self._process.stdout.readline()
                    if not line:
                        break
                    line = line.strip()
                    result_lines.append(line)
                    if token in line:
                        break
            except Exception as e:
                exception_holder.append(e)

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()
        reader_thread.join(timeout=timeout)

        if reader_thread.is_alive():
            logger.warning("Timed out waiting for Stockfish response (token=%s)", token)
        if exception_holder:
            logger.error("Error reading Stockfish output: %s", exception_holder[0])

        return result_lines

    def analyze(self, fen: str, depth: int = 18) -> dict:
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        lines = self._read_until("bestmove")

        bestmove_line = next((l for l in lines if l.startswith("bestmove")), "")
        info_lines = [l for l in lines if l.startswith("info") and " pv " in l]
        score_line = info_lines[-1] if info_lines else ""
        pv_line = info_lines[-1] if info_lines else ""

        src, ponder = self._parse_bestmove(bestmove_line)
        score = self._parse_score(score_line)
        pv = self._parse_pv(pv_line)

        return {
            "best_move": src,
            "from_square": src[:2] if src else "",
            "to_square": src[2:4] if len(src) >= 4 else "",
            "score_cp": score,
            "pv": pv,
            "ponder": ponder,
        }

    def _parse_bestmove(self, line: str) -> tuple[str, str]:
        parts = line.split()
        if len(parts) >= 4:
            return parts[1], parts[3]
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
            if capture and len(p) >= 4:
                pv.append(p)
        return pv
