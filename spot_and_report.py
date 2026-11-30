"""
Spot-and-report mode: the drone roams, and when the balloon is detected it
hovers where it is, saves evidence, then resumes roaming. It never steers
based on the camera.

Needs roomba_drone.py and modelPW.pth in the same folder.
pip install airsim torch torchvision opencv-python numpy
Run:  python spot_and_report.py
"""

import csv
import threading
import time
from datetime import datetime
from pathlib import Path

import airsim
import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

import roomba_drone as rd

HERE = Path(__file__).resolve().parent

CFG = dict(
    weights=HERE / "modelPW.pth",
    out_dir=HERE / "reports",
    camera="0",             # AirSim front-center camera
    confidence=0.7,
    confirm_frames=3,       # consecutive frames with a detection before reporting
    report_hover_s=3.0,
    cooldown_s=20.0,        # ignore detections this long after a report
    detect_interval_s=0.2,
    input_size=320,         # must match training
)


def load_model():
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn()
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    model.load_state_dict(torch.load(CFG["weights"], map_location="cpu", weights_only=True))
    return model.eval()


def detect(model, frame_bgr):
    """Return (score, [x_min, y_min, x_max, y_max]) in frame pixels, or None."""
    size = CFG["input_size"]
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(frame_bgr, (size, size)), cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        out = model([tensor])[0]
    if len(out["scores"]) == 0:
        return None
    best = int(out["scores"].argmax())
    score = float(out["scores"][best])
    if score < CFG["confidence"]:
        return None
    x1, y1, x2, y2 = out["boxes"][best].tolist()
    sx, sy = w / size, h / size
    return score, [int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)]


class Detector(threading.Thread):
    """Runs detection in the background so slow inference doesn't stall flight."""

    def __init__(self, model):
        super().__init__(daemon=True)
        self.model = model
        self.lock = threading.Lock()
        self.confirmed = None       # (frame, score, box)
        self.error = None
        self.streak = 0
        self.muted_until = 0.0

    def run(self):
        try:
            client = airsim.MultirotorClient()   # separate client for this thread
            client.confirmConnection()
            request = [airsim.ImageRequest(CFG["camera"], airsim.ImageType.Scene, False, False)]
            while True:
                r = client.simGetImages(request, vehicle_name=rd.CFG["vehicle_name"])[0]
                if r.width > 0:
                    frame = np.frombuffer(r.image_data_uint8, dtype=np.uint8)
                    self.process(frame.reshape(r.height, r.width, 3).copy())
                time.sleep(CFG["detect_interval_s"])
        except Exception as e:
            self.error = e

    def process(self, frame):
        if time.time() < self.muted_until:
            self.streak = 0
            return
        hit = detect(self.model, frame)
        self.streak = self.streak + 1 if hit else 0
        if self.streak >= CFG["confirm_frames"]:
            with self.lock:
                self.confirmed = (frame, *hit)
            self.streak = 0
            self.muted_until = time.time() + CFG["report_hover_s"] + CFG["cooldown_s"]

    def take(self):
        with self.lock:
            result, self.confirmed = self.confirmed, None
        return result


def save_report(frame, score, box):
    out = CFG["out_dir"]
    out.mkdir(exist_ok=True)
    stamp = datetime.now()
    name = f"balloon_{stamp:%Y%m%d_%H%M%S_%f}.png"
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"balloon {score:.2f}", (x1, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if not cv2.imwrite(str(out / name), frame):
        raise IOError(f"Could not save {out / name}")
    log = out / "reports.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["time", "confidence", "image"])
        writer.writerow([stamp.isoformat(timespec="seconds"), f"{score:.3f}", name])
    print(f"[report] balloon {score:.2f} -> {name}")


class ReportingBrain(rd.RoombaBrain):
    def __init__(self, senses, act, detector):
        self.detector = detector
        self.report_until = None
        super().__init__(senses, act)

    def step(self):
        if self.detector.error:
            raise RuntimeError(f"Detector stopped: {self.detector.error}")

        found = self.detector.take()
        if found:
            self.a.stop()
            save_report(*found)
            self.report_until = time.time() + CFG["report_hover_s"]

        if self.report_until is not None:
            if time.time() < self.report_until:
                self.a.stop()               # REPORT: hold position
                return
            self.report_until = None
            self.enter(rd.State.CRUISE)     # resume roaming

        super().step()


def main():
    detector = Detector(load_model())       # load weights before takeoff

    def make_brain(senses, act):
        detector.start()
        return ReportingBrain(senses, act, detector)

    rd.main(brain_factory=make_brain)


if __name__ == "__main__":
    main()
