# utils.py
import cv2
import numpy as np
import os

def save_video(frames, path="videos/episode.avi", fps=30):
    if len(frames) == 0:
        return
    h, w = frames[0].shape[:2]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"XVID"), fps, (w, h))
    for f in frames:
        if f.ndim == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        out.write(f)
    out.release()
