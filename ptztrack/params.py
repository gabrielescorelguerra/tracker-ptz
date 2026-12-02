"""Parâmetros ajustáveis em tempo real (UI web / sliders) e presets."""
from __future__ import annotations

import threading
from dataclasses import dataclass, fields


@dataclass
class Params:
    # Enquadramento
    closeness: float = 0.55      # altura da pessoa / altura do quadro (0.15 longe .. 0.95 bem perto)
    frame_x: float = 0.50        # onde a pessoa fica na horizontal (0..1)
    frame_y: float = 0.40        # onde o peito fica na vertical (0..1)
    head_focus: float = 0.80     # 0 = sempre mira no peito; 1 = mira na cabeça quando aproxima
    head_y: float = 0.30         # onde a cabeça fica no quadro quando está em foco
    # Movimento
    smoothness: float = 0.60     # 0 = nervoso/direto, 1 = bem cinematográfico
    speed: float = 0.60          # velocidade máxima pan/tilt (0..1)
    zoom_speed: float = 0.35     # velocidade máxima do zoom (0..1)
    deadzone: float = 0.07       # zona morta (fração do quadro)
    # "Operador humano"
    reaction_ms: float = 250.0   # atraso de reação médio antes de começar a mexer
    humanize: float = 0.30       # variação do atraso (às vezes rápido, às vezes "distraído") + deriva do olhar
    tremor: float = 0.0          # micro-correções e ritmo irregular da mão (aumenta comandos!)
    # Previsão
    lead_s: float = 0.30         # antecipa pra onde a pessoa está indo (segundos)
    predict_s: float = 0.80      # se sumir correndo, continua indo na direção prevista por até X s
    # Zoom / perda de alvo
    zoom_enabled: bool = True
    zoom_deadzone: float = 0.08
    reacquire_after_s: float = 2.5   # sem alvo por esse tempo => afasta o zoom devagar
    # Controle
    paused: bool = False

    def update(self, **kw) -> None:
        specs = {s["name"]: s for s in SPECS}
        for k, v in kw.items():
            if k == "paused":
                self.paused = bool(v)
                continue
            if k not in specs:
                continue
            s = specs[k]
            if s["type"] == "bool":
                setattr(self, k, bool(v))
            else:
                setattr(self, k, min(s["max"], max(s["min"], float(v))))


# nome, rótulo, faixa e grupo — usado pela UI
SPECS = [
    dict(group="Enquadramento", name="closeness", label="Proximidade (altura da pessoa no quadro)", type="float", min=0.15, max=0.95, step=0.01),
    dict(group="Enquadramento", name="head_focus", label="Foco na cabeça ao aproximar", type="float", min=0, max=1, step=0.01),
    dict(group="Enquadramento", name="head_y", label="Posição vertical da cabeça", type="float", min=0.15, max=0.5, step=0.01),
    dict(group="Enquadramento", name="frame_x", label="Posição horizontal no quadro", type="float", min=0.2, max=0.8, step=0.01),
    dict(group="Enquadramento", name="frame_y", label="Posição vertical (peito)", type="float", min=0.2, max=0.7, step=0.01),
    dict(group="Movimento", name="smoothness", label="Suavidade", type="float", min=0, max=1, step=0.01),
    dict(group="Movimento", name="speed", label="Velocidade máx. pan/tilt", type="float", min=0, max=1, step=0.01),
    dict(group="Movimento", name="zoom_speed", label="Velocidade do zoom", type="float", min=0, max=1, step=0.01),
    dict(group="Movimento", name="deadzone", label="Zona morta", type="float", min=0, max=0.25, step=0.005),
    dict(group="Movimento", name="zoom_enabled", label="Zoom automático", type="bool"),
    dict(group="Operador humano", name="reaction_ms", label="Tempo de reação médio (ms)", type="float", min=0, max=1500, step=10),
    dict(group="Operador humano", name="humanize", label="Variação humana da reação", type="float", min=0, max=1, step=0.01),
    dict(group="Operador humano", name="tremor", label="Tremidas / micro-correções", type="float", min=0, max=1, step=0.01),
    dict(group="Previsão", name="lead_s", label="Antecipação (s)", type="float", min=0, max=1, step=0.01),
    dict(group="Previsão", name="predict_s", label="Seguir trajetória ao sumir (s)", type="float", min=0, max=2, step=0.05),
]

PRESETS = {
    "cinema": dict(
        label="Cinematográfico", desc="Lento, macio, sem pressa. Ótimo pra transmissão.",
        values=dict(smoothness=0.88, speed=0.45, zoom_speed=0.22, deadzone=0.09, reaction_ms=450,
                    humanize=0.25, tremor=0.0, lead_s=0.40, predict_s=1.0)),
    "humano": dict(
        label="Operador humano", desc="Reação variável, micro-correções e ritmo de mão. Gera mais comandos.",
        values=dict(smoothness=0.62, speed=0.60, zoom_speed=0.30, deadzone=0.07, reaction_ms=380,
                    humanize=0.85, tremor=0.55, lead_s=0.25, predict_s=0.8)),
    "palestra": dict(
        label="Palestra / palco", desc="Quase parado; só mexe quando a pessoa realmente anda.",
        values=dict(smoothness=0.80, speed=0.35, zoom_speed=0.20, deadzone=0.15, reaction_ms=650,
                    humanize=0.30, tremor=0.0, lead_s=0.20, predict_s=0.5, closeness=0.50,
                    head_focus=0.9)),
    "esporte": dict(
        label="Esporte / rápido", desc="Reage rápido e prevê a trajetória com força.",
        values=dict(smoothness=0.30, speed=0.95, zoom_speed=0.50, deadzone=0.05, reaction_ms=120,
                    humanize=0.10, tremor=0.0, lead_s=0.55, predict_s=1.5)),
    "preciso": dict(
        label="Preciso (robô)", desc="Sem humanização: centraliza o mais exato possível.",
        values=dict(smoothness=0.25, speed=0.80, zoom_speed=0.40, deadzone=0.03, reaction_ms=0,
                    humanize=0.0, tremor=0.0, lead_s=0.30, predict_s=0.8)),
}


class SharedParams:
    """Params com lock, para UI e loop principal."""

    def __init__(self) -> None:
        self.p = Params()
        self.lock = threading.Lock()
        self.preset = ""

    def snapshot(self) -> dict:
        with self.lock:
            d = {f.name: getattr(self.p, f.name) for f in fields(self.p)}
            d["preset"] = self.preset
            return d

    def update(self, **kw) -> None:
        with self.lock:
            self.p.update(**kw)
            if set(kw) - {"paused"}:
                self.preset = ""            # mexeu num slider => não é mais o preset puro

    def apply_preset(self, name: str) -> bool:
        if name not in PRESETS:
            return False
        with self.lock:
            self.p.update(**PRESETS[name]["values"])
            self.preset = name
        return True
