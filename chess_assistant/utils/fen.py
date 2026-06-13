from typing import Optional

VALID_PIECES = set("PNBRQKpnbrqk")


def board_to_fen(board: list[list[str]]) -> str:
    rows = []
    for row in board:
        fen_row = ""
        empty_count = 0
        for cell in row:
            if cell == "" or cell not in VALID_PIECES:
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
    except ValueError:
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
