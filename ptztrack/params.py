"""Parâmetros ajustáveis em tempo real (UI web / sliders)."""
from __future__ import annotations

import threading
from dataclasses import dataclass, fields


@dataclass
class Params:
    # Enquadramento
    closeness: float = 0.55      # altura da pessoa / altura do quadro (0.15 longe .. 0.95 bem perto)
    frame_x: float = 0.50        # onde a pessoa fica na horizontal (0..1)
    frame_y: float = 0.40        # onde o peito/cabeça fica na vertical (0..1)
    head_focus: float = 0.80     # 0 = sempre mira no peito; 1 = mira na cabeça quando aproxima
    head_y: float = 0.30         # onde a cabeça fica no quadro quando está em foco
    # Movimento
    smoothness: float = 0.60     # 0 = nervoso/direto, 1 = bem cinematográfico
    speed: float = 0.60          # velocidade máxima pan/tilt (0..1)
    zoom_speed: float = 0.35     # velocidade máxima do zoom (0..1)
    deadzone: float = 0.07       # zona morta (fração do quadro)
    # "Operador humano"
    reaction_ms: float = 250.0   # atraso de reação antes de começar a mexer
    humanize: float = 0.30       # imperfeição humana (jitter de reação + deriva leve)
    lead_s: float = 0.30         # antecipação do movimento da pessoa (segundos)
    # Zoom / perda de alvo
    zoom_enabled: bool = True
    zoom_deadzone: float = 0.08
    reacquire_after_s: float = 2.5   # sem alvo por esse tempo => afasta o zoom devagar
    # Controle
    paused: bool = False

    def update(self, **kw) -> None:
        specs = {s["name"]: s for s in SPECS}
        for k, v in kw.items():
            if k not in specs:
                continue
            s = specs[k]
            if s["type"] == "bool":
                setattr(self, k, bool(v))
            else:
                setattr(self, k, min(s["max"], max(s["min"], float(v))))


# nome, rótulo, faixa — usado pela UI
SPECS = [
    dict(name="closeness", label="Proximidade (altura da pessoa no quadro)", type="float", min=0.15, max=0.95, step=0.01),
    dict(name="head_focus", label="Foco na cabeça ao aproximar", type="float", min=0, max=1, step=0.01),
    dict(name="head_y", label="Posição vertical da cabeça", type="float", min=0.15, max=0.5, step=0.01),
    dict(name="smoothness", label="Suavidade", type="float", min=0, max=1, step=0.01),
    dict(name="speed", label="Velocidade máx. pan/tilt", type="float", min=0, max=1, step=0.01),
    dict(name="zoom_speed", label="Velocidade do zoom", type="float", min=0, max=1, step=0.01),
    dict(name="deadzone", label="Zona morta", type="float", min=0, max=0.25, step=0.005),
    dict(name="reaction_ms", label="Tempo de reação (ms)", type="float", min=0, max=1500, step=10),
    dict(name="humanize", label="Humanização", type="float", min=0, max=1, step=0.01),
    dict(name="lead_s", label="Antecipação (s)", type="float", min=0, max=1, step=0.01),
    dict(name="frame_x", label="Posição horizontal no quadro", type="float", min=0.2, max=0.8, step=0.01),
    dict(name="frame_y", label="Posição vertical no quadro", type="float", min=0.2, max=0.7, step=0.01),
    dict(name="zoom_enabled", label="Zoom automático", type="bool"),
]


class SharedParams:
    """Params com lock, para UI e loop principal."""

    def __init__(self) -> None:
        self.p = Params()
        self.lock = threading.Lock()

    def snapshot(self) -> dict:
        with self.lock:
            return {f.name: getattr(self.p, f.name) for f in fields(self.p)}

    def update(self, **kw) -> None:
        with self.lock:
            self.p.update(**kw)
