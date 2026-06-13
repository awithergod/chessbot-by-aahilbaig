#!/bin/bash
echo "Building Chess Assistant..."
pip install pyinstaller
pyinstaller chess_assistant.spec --clean
echo "Build complete! Output in dist/ChessAssistant"
