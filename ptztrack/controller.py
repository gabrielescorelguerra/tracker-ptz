"""Controle: transforma "onde o alvo está" em velocidade de pan/tilt/zoom.

`CameraModel` aprende, só olhando a imagem, quanto a câmera anda por unidade de comando
e com quanto atraso. `Autopilot` usa isso para descontar o movimento que JÁ foi pedido
mas ainda não apareceu no vídeo — é o que evita passar do ponto e ficar balançando.

Convenção: pan>0 direita, tilt>0 sobe, zoom>0 aproxima. Velocidades internas em
"quadros por segundo" (1.0 = atravessar a largura da imagem em 1 s).
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, fields
from typing import Optional

import numpy as np

from .vision import Shift, Track


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    return a + (b - a) * t


# ------------------------------------------------------------------ ajustes

@dataclass
class Params:
    framing: float = 0.80       # altura do corpo inteiro / altura do quadro (>1 = corta o corpo)
    offset_x: float = 0.0       # desloca o alvo no quadro (+ direita)
    offset_y: float = 0.0       # (+ mais baixo)
    smooth: float = 0.60        # 0 ágil .. 1 bem macio
    speed: float = 0.45         # velocidade máxima (quadros/s)
    deadzone: float = 0.07      # quanto ele pode andar sem a câmera reagir
    reaction: float = 0.35      # s
    human: float = 0.35         # variação humana na reação e no ritmo
    zoom_auto: bool = True
    lost_wide: bool = True      # se perder: espera parada e depois abre o plano
    lost_wait: float = 5.0      # s

LIMITS = dict(framing=(0.3, 3.0), offset_x=(-0.3, 0.3), offset_y=(-0.25, 0.25), smooth=(0, 1),
              speed=(0.08, 1.2), deadzone=(0.02, 0.2), reaction=(0, 1.5), human=(0, 1),
              lost_wait=(1, 30))

FRAMINGS = {"geral": 0.45, "corpo": 0.80, "meio": 1.45, "peito": 2.3}

STYLES = {
    "suave": dict(smooth=0.85, speed=0.28, deadzone=0.10, reaction=0.60, human=0.35),
    "natural": dict(smooth=0.60, speed=0.45, deadzone=0.07, reaction=0.35, human=0.35),
    "agil": dict(smooth=0.25, speed=0.85, deadzone=0.045, reaction=0.12, human=0.10),
}


def set_params(p: Params, values: dict) -> None:
    types = {f.name: f.type for f in fields(p)}
    for k, v in values.items():
        if k in LIMITS:
            v = float(v)
            if math.isfinite(v):
                setattr(p, k, clamp(v, *LIMITS[k]))
        elif types.get(k) == "bool":
            setattr(p, k, bool(v))


def eye_line(framing: float) -> float:
    """Altura dos olhos no quadro que dá um enquadramento bonito para cada plano."""
    return float(np.interp(framing, [0.45, 0.80, 1.45, 2.3], [0.33, 0.18, 0.28, 0.36]))


# ------------------------------------------------------------------ modelo da câmera

class CameraModel:
    """Aprende ganho (quadros/s por unidade), atraso e menor velocidade que move a câmera."""

    PRIOR = (0.75, 0.90, 0.45)      # pan, tilt, zoom (log-escala/s) — chute inicial
    LAGS = np.arange(0.0, 1.45, 0.05)

    def __init__(self) -> None:
        self.gain = list(self.PRIOR)    # no zoom atual
        self.lag = 0.45
        self.learned = [False, False, False]
        self.lag_learned = False
        self.floor = [0.0, 0.0, 0.0]    # velocidade mínima que move de fato
        self.flipped = [False, False, False]   # sentido invertido detectado (engine aplica)
        self.mag = 1.0                  # ampliação acumulada desde o início
        self.cmds: deque = deque([(-1e9, (0.0, 0.0, 0.0))], maxlen=600)
        self.obs: deque = deque(maxlen=700)
        self.still = [0.0, 0.0, 0.0]
        self.moved = [0.0, 0.0, 0.0]
        self.votes = [0, 0, 0]
        self.last_fit = 0.0
        self.pause_until = -1e9

    def pause(self, until: float) -> None:
        """A câmera vai andar sozinha (posição salva): não aprender com isso."""
        self.pause_until = until
        self.obs.clear()
        self.learned = [False, False, False]

    def sent(self, t: float, u: tuple) -> None:
        self.cmds.append((t, u))

    def cmd_at(self, t: float) -> tuple:
        for ts, u in reversed(self.cmds):
            if ts <= t:
                return u
        return (0.0, 0.0, 0.0)

    def pending(self, now: float) -> tuple:
        """Movimento já pedido que ainda não apareceu na imagem (quadros; zoom em log)."""
        out = [0.0, 0.0, 0.0]
        a, end = now - self.lag, now
        for ts, u in reversed(self.cmds):
            s = max(ts, a)
            if s < end:
                for i in range(3):
                    out[i] += u[i] * self.gain[i] * (end - s)
                end = s
            if ts <= a:
                break
        return tuple(out)

    def observe(self, now: float, dt: float, sh: Shift) -> None:
        if not sh.ok or dt <= 0 or dt > 0.5:
            return
        self.mag = clamp(self.mag * sh.s, 0.02, 50)
        # zoom muda quanto cada grau vale em quadros: o ganho acompanha a escala medida
        self.gain[0] = clamp(self.gain[0] * sh.s, 0.02, 12)
        self.gain[1] = clamp(self.gain[1] * sh.s, 0.02, 12)
        # fundo indo pra esquerda = câmera indo pra direita; fundo descendo = câmera subindo
        rate = (-sh.dx / dt, sh.dy / dt, math.log(sh.s) / dt)
        if now < self.pause_until:
            return
        self.obs.append((now, dt, rate[0] / self.mag, rate[1] / self.mag, rate[2]))
        self._learn_floor(now, dt, rate)
        if now - self.last_fit > 0.5:
            self.last_fit = now
            self._fit(now)

    def _learn_floor(self, now, dt, rate) -> None:
        """Pediu, passou o atraso, e ela nem se mexeu => precisa de mais velocidade."""
        a, b = now - self.lag - 0.45, now - self.lag * 0.6
        win = [self.cmd_at(a)] + [u for ts, u in self.cmds if a < ts <= b]
        for i in range(3):
            us = [u[i] for u in win]
            lo = min(us, key=abs)
            same = min(us) * max(us) > 0
            if not same or abs(lo) * self.gain[i] < 0.02:
                self.still[i] = 0.0
            elif abs(rate[i]) > 0.012:
                self.still[i] = 0.0
                self.moved[i] = self.floor[i]       # com esta mínima ela anda: confirmada
            else:
                self.still[i] += dt
                if self.still[i] > 0.35:
                    self.still[i] = 0.0
                    self.floor[i] = max(self.floor[i], abs(lo)) + 0.03
                    if self.floor[i] > 0.35:        # nem assim: é fim de curso, não lentidão
                        self.floor[i] = self.moved[i]

    def _fit(self, now: float) -> None:
        o = np.array([x for x in self.obs if now - x[0] < 25])
        if len(o) < 25:
            return
        ts = np.array([c[0] for c in self.cmds])
        us = np.array([c[1] for c in self.cmds])
        best = None
        U = {}
        for lag in self.LAGS:
            # comando médio visto durante cada intervalo entre quadros
            u = (us[np.searchsorted(ts, o[:, 0] - lag, "right") - 1]
                 + us[np.searchsorted(ts, o[:, 0] - lag - o[:, 1] / 2, "right") - 1]
                 + us[np.searchsorted(ts, o[:, 0] - lag - o[:, 1], "right") - 1]) / 3
            U[lag] = u
            score = 0.0
            for i in (0, 1):
                y = o[:, 2 + i]
                if (np.abs(u[:, i]) > 0.03).sum() > 12:
                    score += (u[:, i] @ y) ** 2 / max(1e-9, (u[:, i] @ u[:, i]))
            tot = o[:, 2] @ o[:, 2] + o[:, 3] @ o[:, 3]
            r2 = score / max(tot, 1e-9)
            if best is None or r2 > best[0]:
                best = (r2, lag)
        r2, lag = best
        if r2 > 0.6:
            self.lag = lag if not self.lag_learned else 0.8 * self.lag + 0.2 * lag
            self.lag_learned = True
        lag = min(self.LAGS, key=lambda v: abs(v - self.lag))
        u = U[lag]
        for i in range(3):
            x, y = u[:, i], o[:, 2 + i]
            m = np.abs(x) > 0.03
            if m.sum() < 12:
                continue
            g = (x[m] @ y[m]) / (x[m] @ x[m])
            corr = (x @ y) / max(1e-9, math.sqrt((x @ x) * (y @ y)))
            if corr < -0.75:
                # comando pra direita leva a câmera pra esquerda. Se já funcionou certo antes,
                # exige muito mais prova: trocar o sentido no meio do culto seria um desastre.
                self.votes[i] += 1
                if self.votes[i] >= (8 if self.learned[i] else 2):
                    self.flipped[i] = True
                    self.votes[i] = 0
                    self.obs.clear()
                    return
                continue
            self.votes[i] = 0
            if corr < 0.6 or g <= 0:
                continue
            g = g * self.mag if i < 2 else g
            g = clamp(g, 0.03, 10)
            self.gain[i] = g if not self.learned[i] else 0.7 * self.gain[i] + 0.3 * g
            self.learned[i] = True

    def unflip(self, i: int) -> None:
        self.flipped[i] = False
        self.obs.clear()
        self.cmds.clear()
        self.cmds.append((-1e9, (0.0, 0.0, 0.0)))

    def command(self, i: int, rate: float) -> float:
        """Velocidade desejada (quadros/s) -> comando -1..1, respeitando a mínima da câmera."""
        u = rate / self.gain[i]
        f = self.floor[i]
        if abs(u) < max(0.012, 0.45 * f):
            return 0.0
        return clamp(math.copysign(max(abs(u), f), u), -1.0, 1.0)


# ------------------------------------------------------------------ piloto automático

class _Axis:
    """Decide quando começar e parar de mexer, com tempo de reação de gente."""

    def __init__(self, rng) -> None:
        self.rng, self.on, self.t, self.k, self.rate = rng, False, 0.0, 1.0, 0.0

    def gate(self, err: float, vel: float, dz: float, reaction: float, human: float, dt: float) -> bool:
        a = abs(err)
        if self.on:
            if a < 0.25 * dz and abs(vel) < 0.04:
                self.t += dt
                if self.t > 0.25:
                    self.on, self.t = False, 0.0
                    self.k = clamp(math.exp(self.rng.gauss(0, 0.6 * human)), 0.4, 2.2)
            else:
                self.t = 0.0
        elif a > dz:
            self.t += dt
            hurry = clamp((a - dz) / 0.22, 0, 1)        # quase saindo do quadro: reage já
            if self.t >= reaction * self.k * (1 - 0.9 * hurry):
                self.on, self.t = True, 0.0
        else:
            self.t = max(0.0, self.t - dt)
        return self.on

    def slew(self, want: float, acc: float, dt: float) -> float:
        # frear é mais firme que acelerar; inverter passa por zero
        lim = acc * dt * (1.6 if abs(want) < abs(self.rate) or want * self.rate < 0 else 1.0)
        self.rate += clamp(want - self.rate, -lim, lim)
        return self.rate


@dataclass
class Output:
    pan: float = 0.0
    tilt: float = 0.0
    zoom: float = 0.0
    state: str = "procurando"       # seguindo | parado | perdido | abrindo | procurando


class Autopilot:
    def __init__(self, model: CameraModel, seed: Optional[int] = None) -> None:
        self.model = model
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.x, self.y = _Axis(self.rng), _Axis(self.rng)
        self.z_on, self.z_t, self.z_rate = False, 0.0, 0.0
        self.follow_t = 0.0
        self.pace = 0.0
        self.z_dir = 1.0
        self.opened = self.sweep_t = 0.0
        self.sweep, self.leg = 1.0, 0.0
        self.chase = False

    def step(self, now: float, dt: float, t: Optional[Track], p: Params, zoomed: float = 1.0,
             max_scale: float = 1.0) -> Output:
        """max_scale < 1 quando o processamento está lento (reduz a velocidade)."""
        dt = clamp(dt, 1e-3, 0.4)
        m = self.model
        gone = now - t.seen if t is not None else 0.0
        acc = lerp(2.5, 0.35, p.smooth)
        vmax = p.speed * max_scale
        out = Output()

        # Saiu pela lateral: leva a câmera até o ponto do cenário onde ele foi visto.
        chase = t is not None and gone < 1.6 and (self.chase or not 0.15 < t.x < 0.85)
        self.chase = chase and gone > 0
        if t is None or (gone > 0.45 and not chase):
            # Perdeu: freia. Nada de sair correndo atrás de palpite.
            self.follow_t = 0.0
            self.x.on = self.y.on = self.z_on = False
            want_z = want_x = 0.0
            if t is not None:
                out.state = "perdido"
                if p.lost_wide and gone > p.lost_wait:
                    # espera parada; depois abre o plano; depois procura bem devagar
                    if p.zoom_auto and zoomed > 0.33 and self.opened < 8:
                        self.opened += dt
                        out.state, want_z = "abrindo", -0.16
                    else:
                        out.state, want_x = "procurando", self._search(t, dt)
            self._zoom(want_z, dt)
            rx, ry = self.x.slew(want_x, max(acc, 0.8) if not want_x else 0.1, dt), self.y.slew(0, max(acc, 0.8), dt)
            return self._emit(out, rx, ry)

        self.follow_t += dt
        self.opened = self.sweep_t = 0.0
        self.sweep = 1.0 if t.vx > 0 or t.vx == 0 and t.x > 0.5 else -1.0
        px, py, pz = m.pending(now)
        size = t.size
        # Enquadramento: segue o tamanho REAL agora (o zoom demora a chegar) para a
        # cabeça nunca ficar colada na borda enquanto o zoom ainda está abrindo.
        cur = clamp(size if size else p.framing, 0.3, 3.0)
        goal_x = 0.5 + p.offset_x
        goal_y = clamp(eye_line(cur) + p.offset_y, 0.08, 0.85)

        # Onde ele vai estar quando ESTE comando fizer efeito.
        vx, vy = t.vx, t.vy
        ex = t.x + vx * m.lag - px - goal_x
        ey = t.y + 0.5 * vy * m.lag + py - goal_y
        dz = p.deadzone
        dzy = dz * 1.15
        onx = self.x.gate(ex, vx, dz, p.reaction, p.human, dt)
        ony = self.y.gate(ey, vy, dzy, p.reaction, p.human, dt)

        k = lerp(2.6, 1.1, p.smooth)
        # só acompanha a velocidade dele quando anda de verdade (não balanço do corpo)
        ff = lambda v: v * clamp((abs(v) - 0.03) / 0.05, 0, 1)
        # se ele anda mais rápido que a velocidade máxima, a câmera precisa acompanhar
        top = max(vmax, min(1.2, 1.3 * abs(vx)))
        acc *= clamp(abs(vx) / max(0.15, vmax), 1.0, 2.5)
        wx = clamp(ff(vx) + self._approach(ex, k, acc), -top, top) if onx else 0.0
        wy = clamp(-0.6 * ff(vy) - self._approach(ey, k, acc), -vmax, vmax) if ony else 0.0
        # quase perdendo pela lateral: libera mais velocidade
        if onx and (t.x < 0.12 or t.x > 0.88) and ex * wx > 0:
            wx = clamp(wx * 1.5, -1.5 * top, 1.5 * top)
            acc *= 1.5
        rx, ry = self.x.slew(wx, acc, dt), self.y.slew(wy, acc, dt)

        # ---- zoom: raro, lento e decidido (nunca "respirando")
        want_z = 0.0
        if p.zoom_auto and size and gone < 0.45:
            ez = math.log(p.framing / size) - pz
            if self.z_on:
                if abs(ez) < 0.05 or ez * self.z_dir < 0:
                    self.z_on, self.z_t = False, 0.0
            else:
                self.z_t = self.z_t + dt if abs(ez) > 0.22 else 0.0
                if self.z_t > 1.2 and self.follow_t > 1.5:
                    self.z_on, self.z_dir = True, math.copysign(1, ez)
            if self.z_on:
                want_z = clamp(0.8 * ez, -0.22, 0.22)
                centered = abs(ex) < 0.18 and abs(ey) < 0.22 and abs(vx) < 0.15
                if want_z > 0 and not centered:
                    want_z = 0.0
        self._zoom(want_z, dt)
        out.state = "procurando" if gone > 0.45 else "seguindo" if onx or ony or self.z_on else "parado"
        return self._emit(out, rx, ry, p.human)

    def _search(self, t: Track, dt: float) -> float:
        """Varre devagar em volta de onde ele foi visto (t.x acompanha esse ponto do cenário),
        começando pelo lado para onde ele ia. Depois de 45 s volta ao lugar e espera."""
        self.sweep_t += dt
        self.leg += dt
        if self.sweep_t < 1.5:
            self.leg = 0.0
            return 0.0
        if self.sweep_t > 45:
            e = t.x - 0.5
            return clamp(0.5 * e, -0.1, 0.1) if abs(e) > 0.05 and self.sweep_t < 65 else 0.0
        if self.leg > 13 or (t.x < -0.15 and self.sweep > 0) or (t.x > 1.15 and self.sweep < 0):
            self.sweep, self.leg = -self.sweep, 0.0
        return 0.1 * self.sweep

    @staticmethod
    def _approach(e: float, k: float, acc: float) -> float:
        """Velocidade que ainda dá tempo de frear antes de chegar."""
        return math.copysign(min(k * abs(e), math.sqrt(1.6 * acc * abs(e))), e)

    def _zoom(self, want: float, dt: float) -> None:
        self.z_rate += clamp(want - self.z_rate, -0.25 * dt, 0.25 * dt)

    def _emit(self, out: Output, rx: float, ry: float, human: float = 0.0) -> Output:
        m = self.model
        # ritmo de mão: varia de leve a velocidade, sem nunca inverter
        self.pace = 0.96 * self.pace + self.rng.gauss(0, 0.02 * human)
        k = 1 + clamp(self.pace, -0.15, 0.15)
        out.pan, out.tilt = m.command(0, rx * k), m.command(1, ry * k)
        out.zoom = m.command(2, self.z_rate)
        return out
