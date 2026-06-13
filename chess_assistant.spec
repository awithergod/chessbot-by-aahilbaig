# -*- mode: python ; coding: utf-8 -*-
a = Analysis(
    ['chess_assistant/main.py'],
    pathex=[],
    binaries=[
        ('chess_assistant/models/stockfish', 'chess_assistant/models'),
        ('chess_assistant/models/piece_classifier.pth', 'chess_assistant/models'),
    ],
    datas=[
        ('chess_assistant/assets', 'chess_assistant/assets'),
    ],
    hiddenimports=['chess', 'mss', 'cv2', 'PyQt6'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name='ChessAssistant',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    console=True,
)
