"""Controlador que traduz a posição da pessoa no quadro em velocidades PTZ.

Comportamento de "operador de câmera":
  * filtro de entrada (suavidade) + antecipação do movimento da pessoa;
  * zona morta com histerese e tempo de reação (não sai mexendo por qualquer coisa);
  * limite de aceleração (arranca e freia suave);
  * zoom lento, só quando a pessoa está centralizada e inteira no quadro;
  * sem alvo: para suave e, depois de um tempo, abre o zoom devagar pra reencontrar.

Todas as saídas ficam em [-1, 1] (espaço de velocidade normalizado do ONVIF).
Convenção: pan>0 direita, tilt>0 sobe, zoom>0 aproxima.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from .params import Params


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float          # coordenadas normalizadas 0..1
    conf: float = 1.0
    track_id: Optional[int] = None

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def h(self) -> float:
        return self.y2 - self.y1


@dataclass
class Command:
    pan: float = 0.0
    tilt: float = 0.0
    zoom: float = 0.0
    state: str = "idle"     # tracking | lost | idle
    err_x: float = 0.0
    err_y: float = 0.0


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class _Gate:
    """Zona morta com histerese + tempo de reação."""

    def __init__(self) -> None:
        self.engaged = False
        self.timer = 0.0

    def reset(self) -> None:
        self.engaged = False
        self.timer = 0.0

    def update(self, err: float, dz: float, reaction: float, dt: float) -> bool:
        a = abs(err)
        if self.engaged:
            if a < dz * 0.35:
                self.engaged = False
                self.timer = 0.0
        else:
            if a > dz:
                self.timer += dt
                if self.timer >= reaction:
                    self.engaged = True
            else:
                self.timer = 0.0
        return self.engaged


class PTZController:
    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.have = False
        self.lost_t = 0.0
        self.fcx = self.fcy = self.fh = 0.0
        self.vx = self.vy = 0.0
        self.pan = self.tilt = self.zoom = 0.0
        self.gx, self.gy, self.gz = _Gate(), _Gate(), _Gate()
        self.noise_x = self.noise_y = 0.0
        self.react_jitter = 1.0

    @staticmethod
    def _slew(v: float, des: float, amax: float, dt: float) -> float:
        # freia 1.5x mais forte do que acelera (evita passar do ponto)
        lim = amax * dt * (1.5 if abs(des) < abs(v) else 1.0)
        return v + _clamp(des - v, -lim, lim)

    def update(self, dt: float, det: Optional[Detection], p: Params,
               zoom_pos: float = 0.0, speed_scale: float = 1.0) -> Command:
        dt = _clamp(dt, 1e-3, 0.5)
        s = _clamp(p.smoothness, 0.0, 1.0)
        vmax = _lerp(0.12, 1.0, _clamp(p.speed, 0, 1)) / (1.0 + 2.0 * _clamp(zoom_pos, 0, 1)) * _clamp(speed_scale, 0.2, 1.0)
        zmax = _lerp(0.04, 0.5, _clamp(p.zoom_speed, 0, 1))
        amax = _lerp(8.0, 0.5, s)
        des_pan = des_tilt = des_zoom = 0.0
        state = "idle"
        err_x = err_y = 0.0

        if det is None:
            self.lost_t += dt
            self.gx.reset(); self.gy.reset(); self.gz.reset()
            if self.have:
                state = "lost"
            if p.zoom_enabled and self.have and self.lost_t > p.reacquire_after_s:
                des_zoom = -0.3 * zmax          # abre devagar pra reencontrar
            if self.lost_t > 1.0:
                self.have = False
        else:
            if not self.have or self.lost_t > 1.0:
                self.fcx, self.fcy, self.fh = det.cx, det.cy, det.h
                self.vx = self.vy = 0.0
            self.have = True
            self.lost_t = 0.0
            state = "tracking"

            tau = s * 0.6
            a = 1.0 if tau < 1e-3 else 1 - math.exp(-dt / tau)
            pcx, pcy = self.fcx, self.fcy
            self.fcx += a * (det.cx - self.fcx)
            self.fcy += a * (det.cy - self.fcy)
            self.fh += a * (det.h - self.fh)
            ak = 1 - math.exp(-dt / 0.4)
            self.vx += ak * ((self.fcx - pcx) / dt - self.vx)
            self.vy += ak * ((self.fcy - pcy) / dt - self.vy)

            # deriva humana (Ornstein-Uhlenbeck, bem pequena)
            hz = _clamp(p.humanize, 0, 1)
            decay = math.exp(-dt / 1.5)
            sig = 0.012 * hz
            self.noise_x = self.noise_x * decay + self.rng.gauss(0, sig) * math.sqrt(1 - decay ** 2)
            self.noise_y = self.noise_y * decay + self.rng.gauss(0, sig) * math.sqrt(1 - decay ** 2)

            lead = p.lead_s * (1 - 0.5 * s)
            # Quanto mais perto (pessoa maior no quadro), mais a mira sobe do peito
            # para a cabeça. Referência = TOPO da caixa, que continua confiável mesmo
            # quando o corpo é cortado embaixo pelo zoom.
            w = _clamp((self.fh - 0.30) / 0.50, 0.0, 1.0) * _clamp(p.head_focus, 0, 1)
            w = w * w * (3 - 2 * w)                  # transição suave
            top = self.fcy - self.fh / 2
            aim_y = top + _lerp(0.25, 0.08, w) * self.fh
            frame_y = _lerp(p.frame_y, p.head_y, w)
            err_x = (self.fcx + lead * self.vx) - p.frame_x + self.noise_x
            err_y = (aim_y + lead * self.vy) - frame_y + self.noise_y

            reaction = p.reaction_ms / 1000.0 * (1 + (self.react_jitter - 1) * hz)
            ex = self.gx.update(err_x, p.deadzone, reaction, dt)
            ey = self.gy.update(err_y, p.deadzone, reaction, dt)
            if not (ex or ey) and self.rng.random() < dt:
                self.react_jitter = self.rng.uniform(0.6, 1.5)

            ref = 0.25
            if ex:
                des_pan = vmax * _clamp(err_x / ref, -1, 1)
            if ey:
                des_tilt = -vmax * _clamp(err_y / ref, -1, 1)

            if p.zoom_enabled:
                err_z = p.closeness - self.fh
                if self.gz.update(err_z, p.zoom_deadzone, reaction, dt):
                    des_zoom = zmax * _clamp(err_z / 0.25, -1, 1)
                    near_edge = det.x1 < 0.02 or det.x2 > 0.98 or det.y1 < 0.01
                    if des_zoom > 0 and (abs(err_x) > 0.22 or near_edge):
                        des_zoom = 0.0          # não aproxima se está descentrada/cortada
            else:
                self.gz.reset()

        self.pan = self._slew(self.pan, des_pan, amax, dt)
        self.tilt = self._slew(self.tilt, des_tilt, amax, dt)
        self.zoom = self._slew(self.zoom, des_zoom, amax * 0.4, dt)
        eps = 0.01
        return Command(
            pan=0.0 if abs(self.pan) < eps else self.pan,
            tilt=0.0 if abs(self.tilt) < eps else self.tilt,
            zoom=0.0 if abs(self.zoom) < eps else self.zoom,
            state=state, err_x=err_x, err_y=err_y,
        )
