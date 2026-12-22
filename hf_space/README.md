---
title: ChessNet Demo
emoji: ♟️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
---

# ChessNet — Play Against Quantized ONNX & PyTorch Chess Models

Interactive web chess demo supporting dynamic `.onnx` (FP32 / INT8) and `.pt` (`ChessNet` M1–M4) checkpoints placed in `checkpoints/`.

## Features
- Dynamic checkpoint folder scanning (`checkpoints/`) with live Refresh button on the UI.
- Supports both **ONNX Runtime (`.onnx`)** and **PyTorch CPU (`.pt`)** models (M1–M4).
- Drag-and-drop & click-to-move chessboard, promotion dialog, SAN move list.
- Live **WDL (White / Draw / Black)** evaluation bar, **predicted remaining moves/plies**, and **inference latency (ms)**.

## Local Run
```bash
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:7860
```
