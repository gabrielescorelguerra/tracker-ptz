"""Abre o painel. Sem argumentos usa o que foi configurado nele."""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import signal
import sys
import threading
import time
import urllib.request
import webbrowser

from .config import Config, data_dir

log = logging.getLogger("ptz")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="ptztrack", description="Câmera PTZ que segue o ministro sozinha")
    ap.add_argument("--host", help="IP da câmera (normalmente se configura no painel)")
    ap.add_argument("--port", type=int, default=2000, help="porta ONVIF (padrão 2000)")
    ap.add_argument("--user", default=os.environ.get("ONVIF_USER", "admin"))
    ap.add_argument("--password", default=os.environ.get("ONVIF_PASS", ""), help="ou variável ONVIF_PASS")
    ap.add_argument("--profile", type=int, help="perfil de vídeo da câmera")
    ap.add_argument("--rtsp", default="", help="endereço de vídeo manual")
    ap.add_argument("--sim", action="store_true", help="simulador, sem câmera")
    ap.add_argument("--video", help="PTZ virtual dentro de um vídeo gravado (ex.: um culto)")
    ap.add_argument("--model", default="yolo11n-pose.pt", help="yolo11s-pose.pt é mais preciso e mais pesado")
    ap.add_argument("--device", help="cpu | cuda:0 (padrão: automático)")
    ap.add_argument("--backend", choices=["opencv", "ffmpeg"], default="opencv")
    ap.add_argument("--hwaccel", help="com --backend ffmpeg: auto|cuda|d3d11va|qsv")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--no-browser", action="store_true", help="não abre o navegador")
    ap.add_argument("--prepare", action="store_true", help="baixa o modelo, testa a detecção e sai")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def setup_log(verbose: bool) -> None:
    # pythonw (sem janela preta) não tem saída de texto
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    f = logging.handlers.RotatingFileHandler(data_dir() / "registro.log", maxBytes=1_000_000,
                                             backupCount=2, encoding="utf-8")
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, handlers=[logging.StreamHandler(), f],
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for noisy in ("zeep", "urllib3", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def already_running(url: str) -> bool:
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if b'"phase"' not in op.open(url + "/api/state", timeout=2).read():
            return False
        op.open(urllib.request.Request(url + "/api/do", b'{"a":"ficar"}', {"Content-Type": "application/json"}),
                timeout=2).read()
        return True
    except Exception:
        return False


def main(argv=None) -> None:
    a = parse_args(argv)
    setup_log(a.verbose)
    if a.prepare:
        import numpy as np
        from .vision import PoseDetector
        det = PoseDetector(str(data_dir() / a.model), device=a.device)
        det.detect(np.zeros((360, 640, 3), np.uint8))
        import cv2, onvif  # noqa: F401  confirma que tudo abre
        print("Deteccao rodando em:", det.device_name)
        return
    url = f"http://localhost:{a.web_port}"
    if already_running(f"http://127.0.0.1:{a.web_port}"):
        log.info("Já está aberto: %s", url)
        if not a.no_browser:
            webbrowser.open(url)
        return

    from .web import make_server
    cfg = Config()
    temp = a.sim or a.video
    if temp:
        cfg.temp = True                     # treino não mexe na configuração da câmera de verdade
        cfg["camera"].update(kind="video" if a.video else "sim", video=a.video or "")
        cfg["lag"] = None
    elif a.host:
        cfg["camera"].update(kind="onvif", host=a.host, port=a.port, user=a.user, password=a.password,
                             profile=a.profile, rtsp=a.rtsp)
        cfg.save()

    try:
        server = make_server(cfg, a.web_port)
    except OSError as e:
        log.error("A porta %d está ocupada por outro programa (%s). Use --web-port 8090", a.web_port, e)
        sys.exit(1)
    from .engine import Engine              # demora alguns segundos; a porta já está atendendo
    engine = server.engine = Engine(cfg, a.model, a.device, a.backend, a.hwaccel)
    for s in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"):
        if hasattr(signal, s):
            signal.signal(getattr(signal, s), lambda *_: engine.quit.set())
    engine.start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("Painel: %s", url)
    if not a.no_browser:
        webbrowser.open(url)
    while not engine.quit.is_set():
        time.sleep(0.2)
    log.info("Encerrando…")
    engine.thread.join(timeout=8)           # manda Stop para a câmera antes de sair
    server.shutdown()


if __name__ == "__main__":
    main()
