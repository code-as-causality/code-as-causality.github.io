"""Check both codecs used by the pinned evaluator before generation."""

import tempfile
from pathlib import Path

import cv2
import numpy as np


def check_writers():
    with tempfile.TemporaryDirectory() as tmp:
        for codec, color in (("avc1", True), ("mp4v", False)):
            path = str(Path(tmp) / f"{codec}.mp4")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), 24, (48, 48), color)
            try:
                if not writer.isOpened():
                    raise RuntimeError(
                        f"Physics-IQ needs OpenCV {codec} encoding. Set PHYSICS_IQ_PYTHON "
                        "or run bash benchmarks/scripts/setup_physics_iq.sh on Ubuntu 24.04."
                    )
                writer.write(np.zeros((48, 48, 3) if color else (48, 48), dtype=np.uint8))
            finally:
                writer.release()
            reader = cv2.VideoCapture(path)
            try:
                if not reader.read()[0]:
                    raise RuntimeError(f"Physics-IQ cannot read the encoded {codec} frame")
            finally:
                reader.release()


if __name__ == "__main__":
    check_writers()
