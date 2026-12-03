"""Loop principal + CLI."""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time

from .controller import Detection, PTZController
from .detector import TargetSelector, make_detector
from collections import deque

from .health import evaluate, worst
from .params import PRESETS, SharedParams
from .web import Hub, serve

log = logging.getLogger("ptz")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="ptz-track", description="Segue pessoas com câmera PTZ via ONVIF")
    ap.add_argument("--host", help="IP da câmera")
    ap.add_argument("--port", type=int, default=2000, help="porta ONVIF (padrão 2000; outras: 80/8080/2020)")
    ap.add_argument("--user", default=os.environ.get("ONVIF_USER", "admin"))
    ap.add_argument("--password", default=os.environ.get("ONVIF_PASS", ""),
                    help="ou variável ONVIF_PASS")
    ap.add_argument("--profile", type=int, help="índice do perfil ONVIF (veja --list-profiles)")
    ap.add_argument("--list-profiles", action="store_true", help="lista perfis/codecs e sai")
    ap.add_argument("--rtsp", help="URL RTSP manual (ignora a do ONVIF)")
    ap.add_argument("--backend", choices=["opencv", "ffmpeg"], default="opencv",
                    help="decodificador de vídeo; ffmpeg permite --hwaccel")
    ap.add_argument("--hwaccel", help="ffmpeg: auto|cuda|vaapi|qsv|videotoolbox|d3d11va")
    ap.add_argument("--size", default="1280x720", help="ffmpeg: resolução de saída (LxA)")
    ap.add_argument("--detector", choices=["yolo", "hog"], default="yolo")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", help="cpu | cuda:0 | mps")
    ap.add_argument("--invert-pan", action="store_true")
    ap.add_argument("--invert-tilt", action="store_true")
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--gui", action="store_true", help="janela OpenCV (clique escolhe pessoa)")
    ap.add_argument("--sim", action="store_true", help="câmera simulada, sem hardware")
    ap.add_argument("--sim-people", type=int, default=2, help="simulador: quantas pessoas (a 1ª é o alvo)")
    ap.add_argument("--sim-speed", type=float, default=1.3, help="simulador: velocidade de caminhada (m/s)")
    ap.add_argument("-v", "--verbose", action="store_true")
    # valores iniciais dos parâmetros
    for name in ("closeness", "smoothness", "speed", "zoom_speed", "deadzone", "reaction_ms",
                 "humanize", "lead_s"):
        ap.add_argument(f"--{name.replace('_', '-')}", type=float, dest=f"p_{name}")
    ap.add_argument("--no-zoom", action="store_true", help="desliga zoom automático")
    ap.add_argument("--preset", choices=sorted(PRESETS), help="perfil de movimento inicial")
    return ap.parse_args(argv)


def run(args) -> int:
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import cv2

    shared = SharedParams()
    if args.preset:
        shared.apply_preset(args.preset)
    init = {k[2:]: v for k, v in vars(args).items() if k.startswith("p_") and v is not None}
    if args.no_zoom:
        init["zoom_enabled"] = False
    if init:
        shared.update(**init)

    # ---- fontes: câmera real ou simulada ----
    if args.sim:
        from .sim import SimDetector, SimPTZ, SimSource, SimWorld
        world = SimWorld(people=args.sim_people, walk_speed=args.sim_speed)
        ptz, source, detector = SimPTZ(world), SimSource(world), SimDetector(world)
        ptz.start()
    else:
        if not args.host:
            print("Informe --host (ou use --sim)", file=sys.stderr)
            return 2
        from .onvif_ptz import OnvifPTZ
        ptz = OnvifPTZ(args.host, args.port, args.user, args.password, args.profile,
                       args.invert_pan, args.invert_tilt,
                       use_zoom=not args.no_zoom)
        ptz.connect()
        if args.list_profiles:
            print("\n".join(ptz.list_profiles()))
            return 0
        url = args.rtsp or ptz.stream_uri()
        log.info("RTSP: %s", url.replace(args.password, "***") if args.password else url)
        from .video import FrameSource
        w, h = (int(v) for v in args.size.lower().split("x"))
        source = FrameSource(url, args.backend, (w, h), args.hwaccel)
        detector = make_detector(args.detector, **(
            dict(model=args.model, imgsz=args.imgsz, device=args.device)
            if args.detector == "yolo" else {}))
        ptz.start()

    hub = Hub(shared)
    if not args.no_web:
        serve(hub, port=args.web_port)
        log.info("UI: http://localhost:%d", args.web_port)

    selector = TargetSelector()
    ctrl = PTZController()
    source.start()

    stop = {"v": False}
    signal.signal(signal.SIGINT, lambda *a: stop.update(v=True))
    signal.signal(signal.SIGTERM, lambda *a: stop.update(v=True))
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *a: stop.update(v=True))
    import atexit
    atexit.register(lambda: (ptz.stop(), getattr(ptz, "close", lambda: None)()))

    if args.gui:
        cv2.namedWindow("ptz-track")
        win = {"w": 1.0, "h": 1.0}
        cv2.setMouseCallback("ptz-track", lambda ev, x, y, f, u: ev == cv2.EVENT_LBUTTONDOWN and
                             selector.request_click(x / win["w"], y / win["h"]))
    health_t = 0.0
    tracked: deque = deque()            # (t, com alvo?) para "tempo com alvo"
    seq, last_t, fps, warned = -1, time.monotonic(), 0.0, 0.0
    try:
        while not stop["v"]:
            frame, seq = source.read(seq, timeout=1.0)
            if frame is None:
                ptz.stop()
                ctrl.reset()
                continue
            now = time.monotonic()
            dt = now - last_t
            last_t = now
            fps = 0.9 * fps + 0.1 / max(dt, 1e-3) if fps else 1.0 / max(dt, 1e-3)

            while hub.actions:
                a = hub.actions.pop(0)
                if a[0] == "select":
                    selector.request_click(a[1], a[2])
                elif a[0] == "auto":
                    selector.clear()
                elif a[0] == "home":
                    ptz.home() if hasattr(ptz, "home") else None

            dets = detector.detect(frame)
            target = selector.pick(dets, frame=frame)
            p = shared.snapshot()
            params = shared.p
            # processamento lento => câmera mais lenta (evita oscilar/passar do ponto)
            scale = min(1.0, max(0.3, fps / 10.0)) if fps > 0 else 1.0
            if fps and fps < 6 and now - warned > 30:
                warned = now
                log.warning("Só %.1f fps: velocidade reduzida. Use --imgsz 480, substream ou --device cuda:0", fps)
            cmd = ctrl.update(dt, target, params, getattr(ptz, "zoom_pos", 0.0), scale)
            if p["paused"]:
                ptz.stop()
                ctrl.reset()
            else:
                ptz.set_velocity(cmd.pan, cmd.tilt, cmd.zoom)

            vis = _overlay(frame, dets, target, cmd, params, fps, p["paused"])
            hub.status.update(state="paused" if p["paused"] else cmd.state, fps=fps,
                              target=selector.status,
                              zoom=getattr(ptz, "zoom_pos", 0.0), pan=cmd.pan, tilt=cmd.tilt)
            tracked.append((now, cmd.state in ("tracking", "predicting")))
            while tracked and now - tracked[0][0] > 60:
                tracked.popleft()
            st = ptz.stats()
            st["fps"] = round(fps, 1)
            st["track"] = round(100 * sum(v for _, v in tracked) / len(tracked))
            rows = evaluate(st)
            hub.status["health"] = rows
            hub.status["health_level"] = worst(rows)
            if now - health_t > 30:
                health_t = now
                bad = [f"{r['label']}={r['value']}{r['unit']}" for r in rows if r["level"] == "bad"]
                if bad:
                    log.warning("Saúde da PTZ crítica: %s", ", ".join(bad))
            ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                hub.publish(jpg.tobytes())
            if args.gui:
                win["h"], win["w"] = vis.shape[:2]
                cv2.imshow("ptz-track", vis)
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord("q")):
                    break
                if k == ord("a"):
                    selector.clear()
                if k == ord(" "):
                    shared.update(paused=not p["paused"])
    finally:
        log.info("Encerrando...")
        ptz.stop()
        time.sleep(0.2)
        if hasattr(ptz, "close"):
            ptz.close()
        source.stop()
        if args.gui:
            cv2.destroyAllWindows()
    return 0


def _overlay(frame, dets, target, cmd, p, fps, paused):
    import cv2
    img = frame.copy()
    h, w = img.shape[:2]
    if w > 1280:
        s = 1280 / w
        img = cv2.resize(img, (1280, int(h * s)))
        h, w = img.shape[:2]
    for d in dets:
        c = (0, 220, 0) if d is target else (160, 160, 160)
        cv2.rectangle(img, (int(d.x1 * w), int(d.y1 * h)), (int(d.x2 * w), int(d.y2 * h)), c,
                      3 if d is target else 1)
    fx, fy = int(p.frame_x * w), int(p.frame_y * h)
    cv2.drawMarker(img, (fx, fy), (0, 200, 255), cv2.MARKER_CROSS, 20, 1)
    if cmd.state == "predicting":
        cv2.rectangle(img, (4, 36), (232, 62), (0, 0, 0), -1)
        cv2.putText(img, "PREVENDO TRAJETORIA", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
    txt = f"{'PAUSADO' if paused else cmd.state}  pan {cmd.pan:+.2f} tilt {cmd.tilt:+.2f} zoom {cmd.zoom:+.2f}  {fps:.0f}fps"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (4, 4), (16 + tw, 32), (0, 0, 0), -1)
    cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return img


def main(argv=None) -> None:
    sys.exit(run(parse_args(argv)))


if __name__ == "__main__":
    main()
