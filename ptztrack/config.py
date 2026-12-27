"""Configuração salva entre usos (fora da pasta do programa, para sobreviver a atualizações)."""
from __future__ import annotations

import copy
import json
import logging
import os
import secrets
import sys
import threading
from pathlib import Path

log = logging.getLogger("ptz.config")

DEFAULT = {
    "camera": {"kind": "", "host": "", "port": 2000, "user": "admin", "password": "",
               "profile": None, "rtsp": "", "video": ""},
    "params": {},
    "framing": "corpo",
    "style": "natural",
    "joy_max": 0.35,            # fração da velocidade máxima do motor
    "my_framing": None,         # [tamanho, lado, altura] gravado pelo operador
    "invert": [False, False, False],
    "lag": None,
    "positions": [],            # [{"name": "Púlpito", "token": "3"}]
    "lan": False,
    "key": "",
}


def data_dir() -> Path:
    if os.environ.get("PTZ_HOME"):
        d = Path(os.environ["PTZ_HOME"])
    elif sys.platform == "win32":
        d = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "ptz-tracker"
    else:
        d = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ptz-tracker"
    d.mkdir(parents=True, exist_ok=True)
    return d


class Config:
    """Dicionário simples gravado em JSON. A senha da câmera fica nesse arquivo, no PC."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or data_dir() / "config.json"
        self.temp = False               # treino/simulador: não grava nada
        self.lock = threading.Lock()
        self.d = copy.deepcopy(DEFAULT)
        try:
            saved = json.loads(self.path.read_text("utf-8"))
            for k, v in saved.items():
                if k not in DEFAULT:
                    continue
                if isinstance(DEFAULT[k], dict) and isinstance(v, dict):
                    self.d[k].update(v)
                elif DEFAULT[k] is None or v is not None:
                    self.d[k] = v
        except FileNotFoundError:
            pass
        except Exception as e:
            log.warning("Configuração ilegível (%s); usando a padrão", e)
            try:                                    # guarda para não perder os dados
                self.path.replace(self.path.with_suffix(".quebrado.json"))
            except OSError:
                pass
        if not self.d["key"]:
            self.d["key"] = secrets.token_urlsafe(6)

    def __getitem__(self, k):
        return self.d[k]

    def __setitem__(self, k, v) -> None:
        self.d[k] = v

    def save(self) -> None:
        if self.temp:
            return
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.d, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
