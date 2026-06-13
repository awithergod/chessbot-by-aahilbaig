from chess_assistant.overlay.arrows import square_to_pixel, calculate_arrow_points


def test_square_to_pixel_a1():
    x, y = square_to_pixel("a1", 450)
    assert 0 <= x <= 450
    assert 0 <= y <= 450


def test_square_to_pixel_h8():
    x, y = square_to_pixel("h8", 450)
    assert 0 <= x <= 450
    assert 0 <= y <= 450


def test_calculate_arrow_points():
    start = (50, 400)
    end = (100, 350)
    points = calculate_arrow_points(start, end, head_size=15)
    assert len(points) > 0
