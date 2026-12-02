"""Métricas de "saúde" da PTZ com faixas verde/amarelo/vermelho.

Os limites são heurísticos (não vêm de fabricante): servem para perceber quando o
rastreio está exigindo demais do motor ou da rede. Ajuste se conhecer sua câmera.
"""
from __future__ import annotations

# chave, rótulo, unidade, ok_até, atenção_até, maior_é_melhor, dica
METRICS = [
    ("cmd", "Comandos ONVIF", "/min", 150, 240, False,
     "Muitas trocas de velocidade. Suba a suavidade ou a zona morta; reduza tremidas."),
    ("rev", "Inversões de sentido", "/min", 8, 20, False,
     "Câmera indo e voltando (caça). Suba suavidade/zona morta, reduza antecipação."),
    ("duty", "Tempo em movimento", "%", 60, 85, False,
     "Motor quase sempre ligado. Suba a zona morta ou o tempo de reação."),
    ("lim", "Batidas no fim do curso", "/min", 3, 10, False,
     "A pessoa está além do alcance mecânico. Reposicione a câmera."),
    ("err", "Erros ONVIF", "/min", 0, 5, False,
     "Falhas de rede/câmera. Verifique Wi-Fi/cabo e se a câmera não está sobrecarregada."),
    ("fps", "Processamento", "fps", 10, 6, True,
     "Detector lento: use --imgsz 480, o substream ou --device cuda:0."),
    ("track", "Tempo com alvo", "%", 80, 50, True,
     "Perdendo a pessoa com frequência. Aumente 'seguir trajetória', reduza a proximidade."),
]

LEVEL_TEXT = {"ok": "Normal", "warn": "Atenção", "bad": "Crítico", "na": "—"}


def level(value, ok, warn, higher_better) -> str:
    if value is None:
        return "na"
    if higher_better:
        return "ok" if value >= ok else "warn" if value >= warn else "bad"
    return "ok" if value <= ok else "warn" if value <= warn else "bad"


def evaluate(values: dict) -> list[dict]:
    rows = []
    for key, label, unit, ok, warn, hb, hint in METRICS:
        v = values.get(key)
        lv = level(v, ok, warn, hb)
        ref = f"≥{ok}" if hb else f"≤{ok}"
        rows.append(dict(key=key, label=label, unit=unit, value=v, level=lv,
                         status=LEVEL_TEXT[lv], ref=f"{ref} {unit}",
                         hint=hint if lv in ("warn", "bad") else ""))
    return rows


def worst(rows: list[dict]) -> str:
    order = {"na": 0, "ok": 1, "warn": 2, "bad": 3}
    return max((r["level"] for r in rows), key=order.get, default="na")
