from typing import Optional

VALID_PIECES = set("PNBRQKpnbrqk")


def board_to_fen(board: list[list[str]]) -> str:
    rows = []
    for row in board:
        fen_row = ""
        empty_count = 0
        square_count = 0
        for cell in row:
            if cell == "" or cell not in VALID_PIECES:
                empty_count += 1
            else:
                if empty_count > 0:
                    fen_row += str(empty_count)
                    square_count += empty_count
                    empty_count = 0
                fen_row += cell
                square_count += 1
        if empty_count > 0:
            fen_row += str(empty_count)
            square_count += empty_count
        if square_count != 8:
            return ""
        rows.append(fen_row)
    return "/".join(rows)


def validate_fen_pieces(fen: str) -> bool:
    ranks = fen.split("/")
    if len(ranks) != 8:
        return False

    has_white_king = False
    has_black_king = False

    for rank in ranks:
        square_count = 0
        for ch in rank:
            if ch.isdigit():
                square_count += int(ch)
            elif ch in VALID_PIECES:
                square_count += 1
                if ch == "K":
                    has_white_king = True
                elif ch == "k":
                    has_black_king = True
            else:
                return False
        if square_count != 8:
            return False

    return has_white_king and has_black_king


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
