"""Mundo simulado: pessoa andando + câmera PTZ virtual (com latência).

Serve pra testar/ajustar o controlador sem hardware (`--sim`) e nos testes.
"""
from __future__ import annotations

import math
import random
import time
from collections import deque
from typing import Optional

import numpy as np

from .controller import Detection
from .onvif_ptz import PTZBase


class SimWorld:
    def __init__(self, seed: int = 0, aspect: float = 16 / 9, fov0: float = 60.0,
                 pan_rate: float = 45.0, tilt_rate: float = 30.0, zoom_rate: float = 0.5,
                 latency: float = 0.15, walk_speed: float = 1.3) -> None:
        self.rng = random.Random(seed)
        self.aspect, self.fov0 = aspect, fov0
        self.pan_rate, self.tilt_rate, self.zoom_rate = pan_rate, tilt_rate, zoom_rate
        self.latency = latency
        self.walk_speed = walk_speed
        self.pan = self.tilt = 0.0
        self.zoom = 0.0                 # 0..1
        self.t = 0.0
        self._cmds: deque = deque()
        self._cur = (0.0, 0.0, 0.0)
        self.az, self.dist = 0.0, 6.0
        self._goal_az, self._pause = 20.0, 0.0
        self._goal_dist = 6.0
        self.cam_h = 1.5

    # --- interface "PTZ" ---
    @property
    def zoom_pos(self) -> float:
        return self.zoom

    def set_velocity(self, p: float, t: float, z: float) -> None:
        self._cmds.append((self.t + self.latency, (p, t, z)))

    def stop(self) -> None:
        self.set_velocity(0, 0, 0)

    # --- física ---
    def step(self, dt: float) -> None:
        self.t += dt
        while self._cmds and self._cmds[0][0] <= self.t:
            self._cur = self._cmds.popleft()[1]
        p, t, z = self._cur
        self.pan = max(-170, min(170, self.pan + p * self.pan_rate * dt))
        self.tilt = max(-30, min(60, self.tilt + t * self.tilt_rate * dt))
        self.zoom = max(0.0, min(1.0, self.zoom + z * self.zoom_rate * dt))
        # pessoa
        if self._pause > 0:
            self._pause -= dt
        else:
            speed = math.degrees(self.walk_speed / self.dist)
            d = self._goal_az - self.az
            if abs(d) < speed * dt:
                self.az = self._goal_az
                self._pause = self.rng.uniform(1.0, 3.0)
                self._goal_az = self.rng.uniform(-35, 35)
                self._goal_dist = self.rng.uniform(4.0, 10.0)
            else:
                self.az += math.copysign(speed * dt, d)
            self.dist += (self._goal_dist - self.dist) * min(1.0, 0.4 * dt)

    # --- câmera ---
    def fov(self) -> tuple[float, float]:
        fh = self.fov0 / (1 + 7 * self.zoom)
        return fh, fh / self.aspect

    def truth(self) -> Detection:
        fh, fv = self.fov()
        ang_h = math.degrees(2 * math.atan(0.85 / self.dist))
        el = math.degrees(math.atan((0.9 - self.cam_h) / self.dist))
        cx = 0.5 + (self.az - self.pan) / fh
        cy = 0.5 - (el - self.tilt) / fv
        h = ang_h / fv
        w = 0.35 * ang_h / fh
        return Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def visible_fraction(self) -> float:
        d = self.truth()
        ix = max(0.0, min(1.0, d.x2) - max(0.0, d.x1))
        iy = max(0.0, min(1.0, d.y2) - max(0.0, d.y1))
        area = (d.x2 - d.x1) * (d.y2 - d.y1)
        return ix * iy / area if area > 0 else 0.0

    def detect(self, noise: float = 0.004, dropout: float = 0.03) -> list[Detection]:
        if self.visible_fraction() < 0.4 or self.rng.random() < dropout:
            return []
        d = self.truth()
        g = self.rng.gauss
        x1 = max(0.0, d.x1 + g(0, noise)); x2 = min(1.0, d.x2 + g(0, noise))
        y1 = max(0.0, d.y1 + g(0, noise)); y2 = min(1.0, d.y2 + g(0, noise))
        return [Detection(x1, y1, x2, y2, 0.9, 1)]

    def render(self, w: int = 960) -> np.ndarray:
        import cv2
        h = int(w / self.aspect)
        fh, fv = self.fov()
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (70, 60, 50)
        step = 10
        a0 = math.floor((self.pan - fh / 2) / step) * step
        for a in np.arange(a0, self.pan + fh / 2 + step, step):
            x = int((0.5 + (a - self.pan) / fh) * w)
            cv2.line(img, (x, 0), (x, h), (110, 100, 90), 1)
        e0 = math.floor((self.tilt - fv / 2) / step) * step
        for e in np.arange(e0, self.tilt + fv / 2 + step, step):
            y = int((0.5 - (e - self.tilt) / fv) * h)
            cv2.line(img, (0, y), (w, y), (110, 100, 90), 1)
        d = self.truth()
        x1, y1, x2, y2 = int(d.x1 * w), int(d.y1 * h), int(d.x2 * w), int(d.y2 * h)
        bw = x2 - x1
        cv2.rectangle(img, (x1, y1 + int(0.18 * (y2 - y1))), (x2, y2), (60, 90, 200), -1)
        cv2.circle(img, ((x1 + x2) // 2, y1 + int(0.09 * (y2 - y1))), max(3, int(0.28 * bw)),
                   (170, 200, 230), -1)
        return img


class SimSource:
    """Mesma interface do FrameSource, em tempo real."""

    def __init__(self, world: SimWorld, fps: float = 20.0) -> None:
        self.world, self.fps = world, fps
        self._last = time.monotonic()
        self._seq = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def read(self, last_seq: int = -1, timeout: float = 1.0):
        now = time.monotonic()
        wait = 1.0 / self.fps - (now - self._last)
        if wait > 0:
            time.sleep(wait)
        now = time.monotonic()
        self.world.step(now - self._last)
        self._last = now
        self._seq += 1
        return self.world.render(), self._seq


class SimDetector:
    def __init__(self, world: SimWorld) -> None:
        self.world = world

    def detect(self, frame) -> list[Detection]:
        return self.world.detect()


class SimPTZ(PTZBase):
    """PTZ simulada com a MESMA lógica de envio da real (taxa, watchdog, métricas)."""

    def __init__(self, world: SimWorld) -> None:
        super().__init__()
        self.world = world
        self.limits = (-1.0, 1.0, -1.0, 1.0)

    def _do_move(self, p: float, t: float, z: float) -> None:
        self.world.set_velocity(p, t, z)

    def _do_stop(self) -> None:
        self.world.set_velocity(0, 0, 0)

    def _do_status(self) -> None:
        self.zoom_pos = self.world.zoom
        self.pos = (self.world.pan / 170.0, (self.world.tilt - 15) / 45.0)
