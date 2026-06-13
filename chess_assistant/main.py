import sys
from chess_assistant.config import Config


def main():
    cfg = Config()
    print("Chess Assistant starting...")
    print(f"Board size: {cfg.board_size}px")
    print(f"Engine depth: {cfg.engine_depth}")


if __name__ == "__main__":
    main()
