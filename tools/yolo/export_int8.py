"""Export the full-INT8 yolo26n used for the Item 3 DSP/CPU comparison.

Usage (inside the workspace's .venv-yolo):
    python -I tools/yolo/export_int8.py

Produces /data/yolo/export/yolo26n_int8.tflite: Ultralytics TFLite export with
int8=True, NCHW input, raw-anchor output (legacy head, [1,84,N]).
The calibration dataset is the car's own frames (80 mosaic crops) described by
the YAML below; change the paths to re-run elsewhere.
"""
from ultralytics import YOLO
import os
out = YOLO('/Users/usuario/Proyectos/BYD/overdrive/data/yolo/export/yolo26n.pt').export(
    format='tflite', imgsz=640, int8=True,
    data='/var/folders/90/3t64n_f93cq7m3_j7xm09xp40000gn/T/opencode/int8-calib/data.yaml',
    fraction=0.5, nms=False)
print('PRODUCED', out)
