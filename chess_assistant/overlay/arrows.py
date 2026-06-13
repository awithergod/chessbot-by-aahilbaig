import math


def square_to_pixel(square: str, board_size: int, flipped: bool = False) -> tuple[int, int]:
    col = ord(square[0]) - ord("a")
    row = int(square[1]) - 1
    sq_size = board_size // 8
    x = col * sq_size + sq_size // 2
    if flipped:
        y = row * sq_size + sq_size // 2
    else:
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
