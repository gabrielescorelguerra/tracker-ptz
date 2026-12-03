"""Controlador que traduz a posição da pessoa no quadro em velocidades PTZ.

Comportamento de "operador de câmera":
  * filtro de entrada (suavidade) + antecipação do movimento da pessoa;
  * zona morta com histerese e tempo de reação (não sai mexendo por qualquer coisa);
  * limite de aceleração (arranca e freia suave);
  * zoom lento, só quando a pessoa está centralizada e inteira no quadro;
  * humanização: atraso de reação diferente a cada movimento (às vezes rápido, às
    vezes "distraído"), demora pra perceber que a pessoa parou (leve passada do
    ponto), ritmo de mão irregular e micro-correções ocasionais;
  * previsão: se a pessoa sai do quadro rápido, continua na trajetória prevista
    por alguns instantes em vez de parar onde a perdeu;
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
    state: str = "idle"     # tracking | predicting | lost | idle
    err_x: float = 0.0
    err_y: float = 0.0


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class _Gate:
    """Zona morta com histerese + tempo de reação (com variação humana)."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.engaged = False
        self.timer = 0.0
        self.rel_timer = 0.0
        self.factor = 1.0
        self.rel_factor = 1.0

    def reset(self) -> None:
        self.engaged = False
        self.timer = self.rel_timer = 0.0

    def _resample(self, hz: float) -> None:
        # log-normal: a maioria perto da média, às vezes bem mais lento ("distraído")
        self.factor = _clamp(math.exp(self.rng.gauss(0, 0.5 * hz)), 0.35, 3.0)
        if self.rng.random() < 0.08 * hz:
            self.factor *= 1.8
        self.rel_factor = _clamp(math.exp(self.rng.gauss(0, 0.5 * hz)), 0.3, 2.5)

    def update(self, err: float, dz: float, reaction: float, hz: float, dt: float) -> bool:
        a = abs(err)
        if self.engaged:
            if a < dz * 0.35:
                # humano demora um pouco pra perceber que já chegou
                self.rel_timer += dt
                if self.rel_timer >= reaction * 0.5 * hz * self.rel_factor:
                    self.engaged = False
                    self.timer = self.rel_timer = 0.0
                    self._resample(hz)
            else:
                self.rel_timer = 0.0
        else:
            if a > dz:
                self.timer += dt
                # urgência: quanto mais perto de sair do quadro, mais rápido reage
                urg = _clamp((a - dz) / 0.3, 0.0, 1.0)
                if self.timer >= reaction * self.factor * (1 - 0.85 * urg):
                    self.engaged = True
                    self.rel_timer = 0.0
            else:
                self.timer = 0.0
        return self.engaged


def _ou(x: float, sigma: float, tau: float, dt: float, rng: random.Random) -> float:
    """Ruído Ornstein-Uhlenbeck: varia suave, sem saltos."""
    d = math.exp(-dt / tau)
    return x * d + rng.gauss(0, sigma) * math.sqrt(1 - d * d)


class PTZController:
    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.have = False
        self.lost_t = 0.0
        self.fcx = self.fcy = self.fh = 0.0
        self.vx = self.vy = 0.0
        self.last_err_y = 0.0
        self.pan = self.tilt = self.zoom = 0.0
        self.gx, self.gy, self.gz = _Gate(self.rng), _Gate(self.rng), _Gate(self.rng)
        self.noise_x = self.noise_y = 0.0
        self.pace = 0.0               # ritmo irregular da mão (modula velocidade)
        self.nudge_in = 3.0           # segundos até a próxima micro-correção
        self.nudge = (0.0, 0.0, 0.0)  # (pan, tilt, tempo restante)
        self.h_slow = 0.0             # altura filtrada devagar (só para o zoom)
        self.stable_t = 0.0           # há quanto tempo segue o alvo sem perder
        self.since_lost = 99.0        # há quanto tempo foi a última perda
        self.kx = self.ky = 1.0       # ganho adaptativo (cai quando passa do ponto)
        self.mx = self.my = (0, -99.0)  # (sentido, instante) do último movimento forte por eixo
        self.t = 0.0

    @staticmethod
    def _slew(v: float, des: float, amax: float, dt: float) -> float:
        # freia 1.5x mais forte do que acelera (evita passar do ponto)
        lim = amax * dt * (1.5 if abs(des) < abs(v) else 1.0)
        return v + _clamp(des - v, -lim, lim)

    def update(self, dt: float, det: Optional[Detection], p: Params,
               zoom_pos: float = 0.0, speed_scale: float = 1.0) -> Command:
        dt = _clamp(dt, 1e-3, 0.5)
        s = _clamp(p.smoothness, 0.0, 1.0)
        hz = _clamp(p.humanize, 0.0, 1.0)
        tr = _clamp(p.tremor, 0.0, 1.0)
        vmax = (_lerp(0.12, 1.0, _clamp(p.speed, 0, 1)) / (1.0 + 2.0 * _clamp(zoom_pos, 0, 1))
                * _clamp(speed_scale, 0.2, 1.0))
        zmax = _lerp(0.04, 0.5, _clamp(p.zoom_speed, 0, 1))
        amax = _lerp(8.0, 0.5, s)
        ref = 0.30
        # recupera o ganho devagar (~20 s) depois de reduzido por passar do ponto
        self.kx = min(1.0, self.kx + 0.03 * dt)
        self.ky = min(1.0, self.ky + 0.03 * dt)
        self.since_lost += dt
        self.t += dt
        des_pan = des_tilt = des_zoom = 0.0
        state = "idle"
        err_x = err_y = 0.0
        keep = max(1.0, p.predict_s)     # por quanto tempo ainda "lembra" do alvo

        if det is None:
            self.lost_t += dt
            self.gx.reset(); self.gy.reset(); self.gz.reset()
            self.nudge = (0.0, 0.0, 0.0)
            if self.have:
                state = "lost"
                # ---- previsão de trajetória ----
                # Saiu rápido / pela borda: segue para onde ele estava indo, com a
                # velocidade aparente decaindo (tau 0.5 s), até predict_s.
                if self.lost_t <= p.predict_s:
                    tau = 0.5
                    k = tau * (1 - math.exp(-self.lost_t / tau))
                    px = self.fcx + self.vx * k
                    # Só prevê quando ele realmente SAIU por uma borda: estava perto
                    # da borda e indo na direção dela (não por uma falha de detecção
                    # no meio do quadro).
                    off_x, off_y = self.fcx - 0.5, self.fcy - 0.5
                    exiting_x = abs(off_x) > 0.3 or (abs(off_x) > 0.2 and abs(self.vx) > 0.2
                                                     and off_x * self.vx > 0)
                    exiting_y = abs(off_y) > 0.35 or (abs(off_y) > 0.25 and abs(self.vy) > 0.2
                                                      and off_y * self.vy > 0)
                    # não acelera além do que já vinha fazendo (evita disparar pro lado)
                    cap = max(0.35 * vmax, min(vmax, abs(self.pan) * 1.15))
                    if exiting_x or exiting_y:
                        state = "predicting"
                        if exiting_x:
                            err_x = px - p.frame_x
                            des_pan = cap * self.kx * _clamp(err_x / ref, -1, 1)
                        if exiting_y:
                            err_y = self.last_err_y + self.vy * k
                            des_tilt = -cap * self.ky * _clamp(err_y / ref, -1, 1)
            if p.zoom_enabled and self.have and self.lost_t > p.reacquire_after_s:
                des_zoom = -0.3 * zmax          # abre devagar pra reencontrar
            if self.lost_t > 0.3:
                self.stable_t = 0.0
                self.since_lost = 0.0
            if self.lost_t > keep:
                self.have = False
        else:
            if not self.have or self.lost_t > 0.5:
                self.fcx, self.fcy, self.fh = det.cx, det.cy, det.h
                self.h_slow = det.h
                self.vx = self.vy = 0.0
            self.have = True
            self.lost_t = 0.0
            state = "tracking"
            self.stable_t += dt

            tau = s * 0.6
            a = 1.0 if tau < 1e-3 else 1 - math.exp(-dt / tau)
            pcx, pcy = self.fcx, self.fcy
            self.fcx += a * (det.cx - self.fcx)
            self.fcy += a * (det.cy - self.fcy)
            self.fh += a * (det.h - self.fh)
            cut_bottom = det.y2 > 0.97          # corpo cortado embaixo => altura não é confiável
            if not cut_bottom or det.h > self.h_slow:
                self.h_slow += (1 - math.exp(-dt / (1.0 + s))) * (det.h - self.h_slow)
            ak = 1 - math.exp(-dt / 0.4)
            self.vx += ak * ((self.fcx - pcx) / dt - self.vx)
            self.vy += ak * ((self.fcy - pcy) / dt - self.vy)

            # deriva do "olhar" do operador (bem pequena)
            self.noise_x = _ou(self.noise_x, 0.012 * hz, 1.5, dt, self.rng)
            self.noise_y = _ou(self.noise_y, 0.012 * hz, 1.5, dt, self.rng)

            lead = p.lead_s * (1 - 0.5 * s)
            # Quanto mais perto (pessoa maior no quadro), mais a mira sobe do peito
            # para a cabeça. Referência = TOPO da caixa, que continua confiável mesmo
            # quando o corpo é cortado embaixo pelo zoom.
            w = _clamp((self.fh - 0.30) / 0.50, 0.0, 1.0) * _clamp(p.head_focus, 0, 1)
            w = w * w * (3 - 2 * w)                  # transição suave
            top = self.fcy - self.fh / 2
            aim_y = top + _lerp(0.25, 0.08, w) * self.fh
            frame_y = _lerp(p.frame_y, p.head_y, w)
            # se está passando do ponto (ganho reduzido), antecipa menos também:
            # antecipação + latência alta é o que faz a câmera "caçar"
            err_x = (self.fcx + lead * self.kx ** 2 * self.vx) - p.frame_x + self.noise_x
            err_y = (aim_y + lead * self.ky ** 2 * self.vy) - frame_y + self.noise_y
            self.last_err_y = err_y

            reaction = p.reaction_ms / 1000.0
            ex = self.gx.update(err_x, p.deadzone, reaction, hz, dt)
            ey = self.gy.update(err_y, p.deadzone, reaction, hz, dt)
            # Passou do ponto? O erro apareceu do lado OPOSTO ao sentido em que a
            # câmera andava forte há pouco (< 0.5 s, ~latência) => reduz o ganho desse eixo.
            # Corrige "caça" causada por latência, sem precisar medi-la.
            if abs(self.pan) > 0.12:
                self.mx = (1 if self.pan > 0 else -1, self.t)
            if abs(self.tilt) > 0.12:
                self.my = (1 if self.tilt > 0 else -1, self.t)
            if ex and self.t - self.mx[1] < 0.5 and err_x * self.mx[0] < -p.deadzone * 0.5:
                self.kx = max(0.3, self.kx * 0.75)
                self.mx = (0, -99.0)
            # tilt>0 sobe e err_y>0 significa "abaixo": oposto quando têm o mesmo sinal
            if ey and self.t - self.my[1] < 0.5 and err_y * self.my[0] > p.deadzone * 0.5:
                self.ky = max(0.3, self.ky * 0.75)
                self.my = (0, -99.0)
            if ex:
                des_pan = vmax * self.kx * _clamp(err_x / ref, -1, 1)
            if ey:
                des_tilt = -vmax * self.ky * _clamp(err_y / ref, -1, 1)

            # ---- micro-correções (tremor): pequenos ajustes dentro da zona morta ----
            if tr > 0 and not (ex or ey):
                np_, nt_, left = self.nudge
                if left > 0:
                    des_pan, des_tilt = np_, nt_
                    self.nudge = (np_, nt_, left - dt)
                else:
                    self.nudge_in -= dt
                    if self.nudge_in <= 0:
                        self.nudge_in = self.rng.uniform(2.5, 7.0) / max(tr, 0.1)
                        v = self.rng.uniform(0.05, 0.10)
                        # na direção do pequeno erro que sobrou (como um operador corrigindo)
                        if self.rng.random() < 0.7:
                            sx = math.copysign(1, err_x) if abs(err_x) > 0.005 else self.rng.choice((-1, 1))
                            self.nudge = (sx * v, 0.0, self.rng.uniform(0.25, 0.45))
                        else:
                            sy = -math.copysign(1, err_y) if abs(err_y) > 0.005 else self.rng.choice((-1, 1))
                            self.nudge = (0.0, sy * v * 0.7, self.rng.uniform(0.2, 0.35))
            else:
                self.nudge = (0.0, 0.0, 0.0)

            if p.zoom_enabled:
                # Erro em escala logarítmica (proporção), altura filtrada devagar, gate
                # largo e lento => sem "vai e volta". Aproximar exige situação estável;
                # afastar é sempre permitido (perder a pessoa é pior).
                err_z = math.log(max(p.closeness, 0.05) / max(self.h_slow, 0.02))
                zdz = max(0.15, p.zoom_deadzone * 3)
                z_react = max(0.8, reaction * 2)
                if self.gz.update(err_z, zdz, z_react, hz, dt):
                    des_zoom = zmax * _clamp(err_z / 0.5, -1, 1)
                    head_cut = det.y1 < 0.02
                    side_cut = det.x1 < 0.02 or det.x2 > 0.98
                    calm = abs(self.pan) < 0.35 * vmax and abs(self.tilt) < 0.35 * vmax
                    ok_in = (self.stable_t > 1.5 and self.since_lost > 4.0 and calm
                             and abs(err_x) < 0.15 and not cut_bottom and not head_cut
                             and not side_cut)
                    if des_zoom > 0:
                        des_zoom = des_zoom * 0.6 if ok_in else 0.0
                if det.y1 < 0.01 and (det.y2 > 0.99 or self.h_slow > p.closeness * 1.15):
                    des_zoom = min(des_zoom, -0.5 * zmax)   # cabeça saindo por cima: abre
            else:
                self.gz.reset()

        self.pan = self._slew(self.pan, des_pan, amax, dt)
        self.tilt = self._slew(self.tilt, des_tilt, amax, dt)
        self.zoom = self._slew(self.zoom, des_zoom, amax * 0.4, dt)

        # ritmo irregular da mão: modula a velocidade (nunca inverte o sentido)
        self.pace = _ou(self.pace, 0.18 * tr, 0.7, dt, self.rng)
        m = 1 + _clamp(self.pace, -0.4, 0.4)
        pan, tilt = self.pan * m, self.tilt * m
        eps = 0.01
        return Command(
            pan=0.0 if abs(pan) < eps else pan,
            tilt=0.0 if abs(tilt) < eps else tilt,
            zoom=0.0 if abs(self.zoom) < eps else self.zoom,
            state=state, err_x=err_x, err_y=err_y,
        )
