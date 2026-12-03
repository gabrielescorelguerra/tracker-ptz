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


class _Walker:
    """Pessoa andando de um ponto a outro, parando às vezes."""

    def __init__(self, rng: random.Random, az: float, dist: float, speed: float,
                 shirt: tuple, pants: tuple) -> None:
        self.rng = rng
        self.az, self.dist, self.speed = az, dist, speed
        self.goal_az, self.goal_dist, self.pause = rng.uniform(-35, 35), dist, 0.0
        self.shirt, self.pants = shirt, pants

    def step(self, dt: float) -> None:
        if self.pause > 0:
            self.pause -= dt
        else:
            sp = math.degrees(self.speed / self.dist)
            d = self.goal_az - self.az
            if abs(d) < sp * dt:
                self.az = self.goal_az
                self.pause = self.rng.uniform(1.0, 3.0)
                self.goal_az = self.rng.uniform(-35, 35)
                self.goal_dist = self.rng.uniform(4.0, 10.0)
            else:
                self.az += math.copysign(sp * dt, d)
        self.dist += (self.goal_dist - self.dist) * min(1.0, 0.4 * dt)


# camisa / calça (BGR) — o alvo é o primeiro
_CLOTHES = [((60, 90, 200), (70, 50, 40)), ((200, 120, 40), (40, 40, 40)),
            ((60, 170, 60), (90, 80, 60)), ((40, 200, 220), (60, 60, 90))]


class SimWorld:
    """Câmera PTZ virtual + pessoas. A pessoa 0 é o "alvo" usado nas métricas."""

    def __init__(self, seed: int = 0, aspect: float = 16 / 9, fov0: float = 60.0,
                 pan_rate: float = 45.0, tilt_rate: float = 30.0, zoom_rate: float = 0.5,
                 latency: float = 0.15, walk_speed: float = 1.3, people: int = 1,
                 id_swap: float = 0.3) -> None:
        self.rng = random.Random(seed)
        self.aspect, self.fov0 = aspect, fov0
        self.pan_rate, self.tilt_rate, self.zoom_rate = pan_rate, tilt_rate, zoom_rate
        self.latency = latency
        self.walk_speed = walk_speed
        self.id_swap = id_swap          # chance de o "rastreador" trocar IDs num cruzamento
        self.pan = self.tilt = 0.0
        self.zoom = 0.0                 # 0..1
        self.t = 0.0
        self._cmds: deque = deque()
        self._cur = (0.0, 0.0, 0.0)
        self.cam_h = 1.5
        self.people = []
        for k in range(max(1, people)):
            shirt, pants = _CLOTHES[k % len(_CLOTHES)]
            az = 0.0 if k == 0 else self.rng.uniform(-30, 30)
            dist = 6.0 if k == 0 else self.rng.uniform(4.5, 9.0)
            spd = walk_speed if k == 0 else walk_speed * self.rng.uniform(0.6, 1.2)
            self.people.append(_Walker(self.rng, az, dist, spd, shirt, pants))
        self.people[0].goal_az = 20.0
        self.ids = list(range(1, len(self.people) + 1))   # id "do rastreador" de cada pessoa
        self._overlap = set()

    # compat: atributos da pessoa-alvo
    @property
    def az(self) -> float:
        return self.people[0].az

    @property
    def dist(self) -> float:
        return self.people[0].dist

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
        for w in self.people:
            w.step(dt)

    # --- câmera ---
    def fov(self) -> tuple[float, float]:
        fh = self.fov0 / (1 + 7 * self.zoom)
        return fh, fh / self.aspect

    def box(self, k: int = 0) -> Detection:
        w = self.people[k]
        fh, fv = self.fov()
        ang_h = math.degrees(2 * math.atan(0.85 / w.dist))
        el = math.degrees(math.atan((0.9 - self.cam_h) / w.dist))
        cx = 0.5 + (w.az - self.pan) / fh
        cy = 0.5 - (el - self.tilt) / fv
        h = ang_h / fv
        bw = 0.35 * ang_h / fh
        return Detection(cx - bw / 2, cy - h / 2, cx + bw / 2, cy + h / 2)

    def truth(self) -> Detection:
        return self.box(0)

    @staticmethod
    def _visible(d: Detection) -> float:
        ix = max(0.0, min(1.0, d.x2) - max(0.0, d.x1))
        iy = max(0.0, min(1.0, d.y2) - max(0.0, d.y1))
        area = (d.x2 - d.x1) * (d.y2 - d.y1)
        return ix * iy / area if area > 0 else 0.0

    def visible_fraction(self) -> float:
        return self._visible(self.truth())

    def _occluded(self, k: int, boxes: list) -> bool:
        """Escondido atrás de alguém mais perto (mais de 60% coberto)."""
        a = boxes[k]
        for j, b in enumerate(boxes):
            if j == k or self.people[j].dist >= self.people[k].dist:
                continue
            ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
            if ix / max(a.x2 - a.x1, 1e-6) > 0.6:
                return True
        return False

    def detect(self, noise: float = 0.004, dropout: float = 0.03) -> list[Detection]:
        boxes = [self.box(k) for k in range(len(self.people))]
        # simula erro do rastreador: ao se cruzarem, às vezes os IDs são trocados
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                close = abs(boxes[a].cx - boxes[b].cx) < 0.6 * (boxes[a].x2 - boxes[a].x1)
                if close and (a, b) not in self._overlap:
                    self._overlap.add((a, b))
                    if self.rng.random() < self.id_swap:
                        self.ids[a], self.ids[b] = self.ids[b], self.ids[a]
                elif not close:
                    self._overlap.discard((a, b))
        out = []
        g = self.rng.gauss
        for k, d in enumerate(boxes):
            if self._visible(d) < 0.4 or self.rng.random() < dropout or self._occluded(k, boxes):
                continue
            out.append(Detection(max(0.0, d.x1 + g(0, noise)), max(0.0, d.y1 + g(0, noise)),
                                 min(1.0, d.x2 + g(0, noise)), min(1.0, d.y2 + g(0, noise)),
                                 0.9, self.ids[k]))
        return out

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
        # mais longe primeiro (quem está perto fica na frente)
        for k in sorted(range(len(self.people)), key=lambda k: -self.people[k].dist):
            pw = self.people[k]
            d = self.box(k)
            x1, y1, x2, y2 = int(d.x1 * w), int(d.y1 * h), int(d.x2 * w), int(d.y2 * h)
            ph = y2 - y1
            bw = x2 - x1
            cv2.rectangle(img, (x1, y1 + int(0.55 * ph)), (x2, y2), pw.pants, -1)
            cv2.rectangle(img, (x1, y1 + int(0.18 * ph)), (x2, y1 + int(0.55 * ph)), pw.shirt, -1)
            cv2.circle(img, ((x1 + x2) // 2, y1 + int(0.09 * ph)), max(3, int(0.28 * bw)),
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
