"""BallNet: a small heatmap ball detector (own code, MIT-compatible).

Three consecutive frames in, a ball heatmap and ball size out. Trained in
PyTorch (train.py, needs .venv-train), run in the engine with OpenCV DNN from
an ONNX file (detector.py), so the engine itself needs no PyTorch.
"""
