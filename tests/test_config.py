from chess_assistant.config import Config


def test_config_defaults():
    cfg = Config()
    assert cfg.capture_fps == 15
    assert cfg.board_size == 450
    assert cfg.engine_depth == 18
    assert cfg.confidence_threshold == 0.7
