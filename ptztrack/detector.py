"""Detecção de pessoas (YOLO + ByteTrack) e escolha/travamento do alvo."""
from __future__ import annotations

import logging
import time
from typing import Optional

from .controller import Detection

log = logging.getLogger("ptz.detector")


class YoloPersonDetector:
    def __init__(self, model: str = "yolo11n.pt", imgsz: int = 640, conf: float = 0.35,
                 device: Optional[str] = None) -> None:
        from ultralytics import YOLO
        self.model = YOLO(model)
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def detect(self, frame) -> list[Detection]:
        r = self.model.track(frame, classes=[0], persist=True, tracker="bytetrack.yaml",
                             imgsz=self.imgsz, conf=self.conf, device=self.device,
                             verbose=False)[0]
        out = []
        if r.boxes is None:
            return out
        xyxyn = r.boxes.xyxyn.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(xyxyn)
        for b, c, i in zip(xyxyn, confs, ids):
            out.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c),
                                 None if i is None else int(i)))
        return out


class HogPersonDetector:
    """Fallback sem dependências pesadas (menos preciso, sem IDs)."""

    def __init__(self) -> None:
        import cv2
        self.cv2 = cv2
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame) -> list[Detection]:
        cv2 = self.cv2
        h0, w0 = frame.shape[:2]
        scale = 640 / w0
        small = cv2.resize(frame, (640, int(h0 * scale)))
        rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), scale=1.05)
        hs, ws = small.shape[:2]
        return [Detection(x / ws, y / hs, (x + w) / ws, (y + h) / hs, float(c))
                for (x, y, w, h), c in zip(rects, weights)]


def make_detector(kind: str = "yolo", **kw):
    if kind == "yolo":
        try:
            return YoloPersonDetector(**kw)
        except ImportError:
            log.warning("ultralytics não instalado — usando HOG (pip install ultralytics)")
    return HogPersonDetector()


class TargetSelector:
    """Escolhe uma pessoa e se mantém nela (por ID, ou por continuidade espacial)."""

    def __init__(self, lock_lost_s: float = 3.0) -> None:
        self.lock_lost_s = lock_lost_s
        self.locked_id: Optional[int] = None
        self.last: Optional[Detection] = None
        self.last_seen = 0.0
        self.auto = True
        self.click: Optional[tuple[float, float]] = None   # pedido de seleção (normalizado)

    def request_click(self, x: float, y: float) -> None:
        self.click = (x, y)

    def clear(self) -> None:
        self.locked_id, self.last, self.auto = None, None, True

    def pick(self, dets: list[Detection], now: Optional[float] = None) -> Optional[Detection]:
        now = time.monotonic() if now is None else now
        if self.click is not None:
            x, y = self.click
            self.click = None
            hit = [d for d in dets if d.x1 <= x <= d.x2 and d.y1 <= y <= d.y2]
            if hit:
                best = min(hit, key=lambda d: abs(d.cx - x) + abs(d.cy - y))
                self._lock(best, now)
                return best

        chosen = None
        if self.last is not None and dets:
            if self.locked_id is not None:
                chosen = next((d for d in dets if d.track_id == self.locked_id), None)
            if chosen is None:
                # continuidade espacial (HOG, ou ByteTrack trocou de ID)
                near = min(dets, key=lambda d: abs(d.cx - self.last.cx) + abs(d.cy - self.last.cy))
                # quanto mais tempo sumido (câmera seguiu a trajetória prevista),
                # mais longe do último ponto ele pode reaparecer
                radius = 0.3 + 0.6 * min(1.0, (now - self.last_seen) / 1.0)
                if abs(near.cx - self.last.cx) + abs(near.cy - self.last.cy) < radius:
                    chosen = near
        if chosen is not None:
            self._lock(chosen, now)
            return chosen

        if self.last is not None and now - self.last_seen > self.lock_lost_s:
            self.last, self.locked_id = None, None
        if self.last is None and dets and self.auto:
            # automático: pessoa maior e mais central
            best = max(dets, key=lambda d: d.h * (1 - abs(d.cx - 0.5)))
            self._lock(best, now)
            return best
        return None

    def _lock(self, d: Detection, now: float) -> None:
        self.locked_id = d.track_id if d.track_id is not None else self.locked_id
        self.last, self.last_seen = d, now
