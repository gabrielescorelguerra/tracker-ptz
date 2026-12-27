"""Câmera PTZ virtual, para treinar e testar sem hardware.

  --sim            altar desenhado com pessoas andando
  --video culto.mp4  PTZ virtual DENTRO de um vídeo gravado (usa a detecção de verdade)

A câmera virtual imita os defeitos das reais: atraso, inércia e velocidade mínima.
"""
from __future__ import annotations

import math
import random
import threading
import time
from collections import deque

import cv2
import numpy as np

from .onvif_ptz import PTZBase
from .vision import Person


class VirtualCamera:
    """Janela móvel sobre um cenário largo. Posição/tamanho em frações do cenário."""

    def __init__(self, view: float = 0.4, max_mag: float = 8.0, gain=(0.75, 0.9, 0.45),
                 lag: float = 0.35, inertia: float = 0.12, min_speed: float = 0.0,
                 invert_pan: bool = False, x: float = 0.5, y: float = 0.5, aspect_fix: float = 1.0,
                 steps: int = 0) -> None:
        self.steps = steps                  # motores reais têm uns 20 degraus de velocidade
        self.view, self.max_mag, self.gain = view, max_mag, gain
        self.lag, self.inertia, self.min_speed = lag, inertia, min_speed
        self.inv = -1 if invert_pan else 1
        self.x, self.y, self.mag = x, y, 1.0
        self.afix = aspect_fix              # altura da janela / largura (em frações do cenário)
        self.t = 0.0
        self.cmds: deque = deque()
        self.u, self.v = (0.0, 0.0, 0.0), [0.0, 0.0, 0.0]
        self.goto = None

    def command(self, u) -> None:
        self.cmds.append((self.t + self.lag, tuple(u)))

    def step(self, dt: float) -> None:
        self.t += dt
        while self.cmds and self.cmds[0][0] <= self.t:
            u = self.cmds.popleft()[1]
            self.goto, self.u = (u[1], (0.0, 0.0, 0.0)) if u[0] == "goto" else (None, u)
        if self.goto:
            for i, k in enumerate(("x", "y")):
                d = self.goto[i] - getattr(self, k)
                setattr(self, k, getattr(self, k) + max(-0.3 * dt, min(0.3 * dt, d)))
            self.mag *= math.exp(max(-0.6 * dt, min(0.6 * dt, math.log(self.goto[2] / self.mag))))
        a = 1 - math.exp(-dt / max(self.inertia, 1e-3))
        for i in range(3):
            want = self.u[i] if abs(self.u[i]) >= self.min_speed else 0.0
            if self.steps and want:
                want = math.copysign(max(1, round(abs(want) * self.steps)) / self.steps, want)
            self.v[i] += a * (want - self.v[i])
        w, h = self.view, self.view * self.afix       # velocidade angular não depende do zoom
        self.x += self.inv * self.v[0] * self.gain[0] * w * dt
        self.y -= self.v[1] * self.gain[1] * h * dt
        self.mag = max(1.0, min(self.max_mag, self.mag * math.exp(self.v[2] * self.gain[2] * dt)))
        w, h = self.size()
        self.x = max(w / 2, min(1 - w / 2, self.x))
        self.y = max(h / 2, min(1 - h / 2, self.y))

    def size(self):
        return self.view / self.mag, self.view * self.afix / self.mag

    def to_view(self, x, y):
        w, h = self.size()
        return (x - self.x) / w + 0.5, (y - self.y) / h + 0.5

    def crop(self, img, out=(640, 360)):
        H, W = img.shape[:2]
        w, h = self.size()
        sx, sy = out[0] / (w * W), out[1] / (h * H)
        m = np.float32([[sx, 0, out[0] / 2 - self.x * W * sx], [0, sy, out[1] / 2 - self.y * H * sy]])
        return cv2.warpAffine(img, m, out, flags=cv2.INTER_AREA if sx < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)


class Walker:
    """Prega parado, gesticula, atravessa o altar de vez em quando."""

    def __init__(self, rng, x, height=0.30, speed=0.035, shirt=(60, 60, 60), lo=0.12, hi=0.88) -> None:
        self.rng, self.x, self.h, self.speed = rng, x, height, speed
        self.shirt, self.lo, self.hi = shirt, lo, hi
        self.goal, self.wait, self.v = x, rng.uniform(1, 4), 0.0
        self.t = rng.uniform(0, 9)
        self.hidden = False

    def step(self, dt) -> None:
        self.t += dt
        if self.wait > 0:
            self.wait -= dt
            want = 0.0
            if self.wait <= 0:
                self.goal = self.rng.uniform(self.lo, self.hi)
        else:
            d = self.goal - self.x
            want = math.copysign(self.speed, d)
            if abs(d) < 0.006:
                self.wait, want = self.rng.uniform(2, 7), 0.0
        self.v += (want - self.v) * min(1, dt * 5)
        self.x += self.v * dt

    def boxes(self, floor=0.80):
        sway = 0.0012 * math.sin(self.t * 1.7)
        arm = 0.5 + 0.5 * max(0.0, math.sin(self.t * 0.9)) ** 4
        return self.x + sway, floor, self.h, arm


_SHIRTS = [(40, 40, 150), (120, 80, 30), (50, 120, 50), (150, 150, 160)]


class StageWorld:
    """Altar desenhado. A pessoa 0 é o ministro; o púlpito esconde as pernas dele."""

    ASPECT = 2.2

    def __init__(self, people: int = 3, seed: int = 0, speed: float = 0.035, screen: bool = False, **cam) -> None:
        self.screen, self.t = screen, 0.0   # telão com imagem em movimento atrás do altar
        self.rng = random.Random(seed)
        cam.setdefault("aspect_fix", self.ASPECT * 9 / 16)
        self.cam = VirtualCamera(y=0.62, **cam)
        self.people = [Walker(self.rng, 0.5 if i == 0 else self.rng.uniform(0.2, 0.8),
                              0.30 if i == 0 else self.rng.uniform(0.26, 0.29),
                              speed if i == 0 else speed * 0.8, _SHIRTS[i % 4]) for i in range(max(1, people))]
        self.pulpit = 0.5
        self.bg = None

    def background(self):
        if self.bg is None:
            H, W = 1000, int(1000 * self.ASPECT)
            r = np.random.default_rng(1)
            im = np.full((H, W, 3), (62, 52, 48), np.uint8)
            for k in range(0, W, 110):
                c = int(r.integers(-12, 14))
                cv2.rectangle(im, (k, 0), (k + 104, 770), (72 + c, 60 + c, 54 + c), -1)
            for _ in range(160):
                x, y = int(r.integers(0, W)), int(r.integers(0, 760))
                c = tuple(int(v) for v in r.integers(50, 150, 3))
                cv2.rectangle(im, (x, y), (x + int(r.integers(6, 34)), y + int(r.integers(6, 34))), c, -1)
            cv2.rectangle(im, (0, 770), (W, H), (58, 74, 96), -1)
            for k in range(0, W, 60):
                cv2.line(im, (k, 770), (int(W / 2 + (k - W / 2) * 1.7), H), (45, 58, 78), 2)
            cv2.rectangle(im, (W // 2 - 14, 150), (W // 2 + 14, 430), (150, 190, 215), -1)
            cv2.rectangle(im, (W // 2 - 80, 220), (W // 2 + 80, 246), (150, 190, 215), -1)
            self.bg = im
        return self.bg

    def step(self, dt) -> None:
        self.cam.step(dt)
        self.t += dt
        for p in self.people:
            p.step(dt)

    def _geom(self, p):
        x, floor, h, arm = p.boxes()
        w = h * (0.24 + 0.16 * (arm - 0.5)) / self.ASPECT * 1.6
        return x - w / 2, floor - h, x + w / 2, floor

    def frame(self):
        im = self.background().copy()
        H, W = im.shape[:2]
        if self.screen:
            x0, x1, y0, y1 = int(.30 * W), int(.62 * W), int(.30 * H), int(.62 * H)
            tex = np.random.default_rng(3).integers(40, 230, (16, 60, 3), np.uint8)
            tex = cv2.resize(tex, ((x1 - x0) * 3, y1 - y0), interpolation=cv2.INTER_CUBIC)
            off = int((self.t * 0.12 * W) % ((x1 - x0) * 2))
            im[y0:y1, x0:x1] = tex[:, off:off + x1 - x0]
        for p in reversed(self.people):
            if p.hidden:
                continue
            x, floor, h, arm = p.boxes()
            X, B, S = x * W, floor * H, h * H
            q = lambda dx, dy: (int(X + dx * S), int(B - dy * S))
            cv2.rectangle(im, q(-0.09, 0.50), q(0.09, 0.0), (35, 32, 30), -1)
            cv2.rectangle(im, q(-0.12, 0.83), q(0.12, 0.46), p.shirt, -1)
            reach = 0.14 + 0.16 * (arm - 0.5) * 2
            for sgn in (-1, 1):
                cv2.line(im, q(0.11 * sgn, 0.79), q(reach * sgn, 0.55 + 0.35 * (arm - 0.5) * 2), p.shirt, max(2, int(0.06 * S)))
            cv2.circle(im, q(0, 0.92), int(0.075 * S), (150, 180, 215), -1)
            cv2.ellipse(im, q(0, 0.945), (int(0.078 * S), int(0.055 * S)), 0, 180, 360, (30, 40, 50), -1)
        cv2.rectangle(im, (int((self.pulpit - .028) * W), int(.67 * H)), (int((self.pulpit + .028) * W), int(.81 * H)), (40, 70, 110), -1)
        return self.cam.crop(im)

    def detect(self, noise=0.004, drop=0.03) -> list:
        """Imita o detector de pose: ruído, falhas, pessoas escondidas."""
        out, taken = [], []
        g = self.rng.gauss
        for p in self.people:
            if p.hidden:
                continue
            x1, y1, x2, y2 = self._geom(p)
            if any(abs((x1 + x2) / 2 - c) < 0.35 * (x2 - x1) for c in taken):
                continue                        # coberto por quem está na frente
            taken.append((x1 + x2) / 2)
            (a, b), (c, d) = self.cam.to_view(x1, y1), self.cam.to_view(x2, y2)
            full = d - b
            cx = (a + c) / 2
            if not -0.02 < cx < 1.02 or b > 0.9 or d < 0.1 or self.rng.random() < drop:
                continue
            n = noise + 0.008 * full
            behind = abs((x1 + x2) / 2 - self.pulpit) < 0.03
            q = Person(max(0, a + g(0, n)), max(0, b + g(0, n)), min(1, c + g(0, n)),
                       min(1, (b + 0.55 * full if behind else d) + g(0, n)), 0.9)
            q.ax, q.eye_y = cx + g(0, n), b + 0.08 * full + g(0, n)
            q.body_h = full * (1 + g(0, 0.05))
            out.append(q)
        return out

    def target_view(self):
        x1, y1, x2, y2 = self._geom(self.people[0])
        cx, top = self.cam.to_view((x1 + x2) / 2, y1)
        return cx, top, self.cam.to_view(0, y2)[1] - top


class StageDetector:
    device, device_name = "sim", "simulador"

    def __init__(self, world) -> None:
        self.world = world

    def detect(self, frame):
        return self.world.detect()


class VideoWorld:
    """PTZ virtual recortando um vídeo gravado (em loop)."""

    def __init__(self, path: str, **cam) -> None:
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"não consegui abrir o vídeo {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = self.cap.get(3), self.cap.get(4)
        cam.setdefault("view", 0.6)
        cam.setdefault("max_mag", 4.0)
        self.cam = VirtualCamera(aspect_fix=(w / h) * 9 / 16, **cam)
        self.acc, self.img = 1.0, None

    def step(self, dt) -> None:
        self.cam.step(dt)
        self.acc += dt * self.fps
        while self.acc >= 1:
            self.acc -= 1
            ok, im = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, im = self.cap.read()
            if ok:
                self.img = im

    def frame(self):
        return self.cam.crop(self.img)


class SimSource:
    """Mesma interface do FrameSource, em tempo real."""
    error = ""

    def __init__(self, world, fps: float = 20.0) -> None:
        self.world, self.fps = world, fps
        self.last, self.seq = time.monotonic(), 0
        self.lock = threading.Lock()

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def read(self, last_seq=-1, timeout=1.0):
        time.sleep(max(0.0, 1 / self.fps - (time.monotonic() - self.last)))
        now = time.monotonic()
        with self.lock:
            self.world.step(min(0.2, now - self.last))
        self.last = now
        self.seq += 1
        return self.world.frame(), self.seq


class SimPTZ(PTZBase):
    """Mesma lógica de envio da câmera real."""

    def __init__(self, world) -> None:
        super().__init__()
        self.world = world
        self.saved = {}

    def _do_move(self, p, t, z) -> None:
        self.world.cam.command((p, t, z))

    def _do_stop(self) -> None:
        self.world.cam.command((0.0, 0.0, 0.0))

    def _do_goto(self, token) -> None:
        if token not in self.saved:
            raise RuntimeError("essa posição não existe no simulador")
        self.world.cam.command(("goto", self.saved[token]))

    def _do_save(self, name, token=None) -> str:
        token = token or str(len(self.saved) + 1)
        c = self.world.cam
        self.saved[token] = (c.x, c.y, c.mag)
        return token

    def _do_list(self) -> list:
        return [(k, f"Posição {k}") for k in self.saved]
