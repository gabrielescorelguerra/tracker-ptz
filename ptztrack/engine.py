"""Motor: junta câmera, vídeo, detecção e piloto automático. A interface só manda ações.

Modos:
  manual  o operador manda (joystick/posições). Fica assim até alguém clicar em SEGUIR.
  auto    segue o ministro sozinho.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque

import cv2

from .config import Config, data_dir
from .controller import FRAMINGS, LIMITS, STYLES, Autopilot, CameraModel, Params, clamp, eye_line, set_params
from .onvif_ptz import OnvifPTZ, discover, friendly_error
from .vision import EgoMotion, PoseDetector, SceneTracker

log = logging.getLogger("ptz")

MAX_FPS = 15.0      # mais que isso não melhora o movimento e só gasta a placa que o OBS usa


class Engine:
    def __init__(self, cfg: Config, model: str = "yolo11n-pose.pt", device: str | None = None,
                 backend: str = "opencv", hwaccel: str | None = None) -> None:
        self.cfg = cfg
        self.model_name, self.want_device = model, device
        self.backend, self.hwaccel = backend, hwaccel
        self.params = Params()
        set_params(self.params, STYLES.get(cfg["style"], {}))
        self._base_framing()
        set_params(self.params, cfg["params"])

        self.lock = threading.RLock()       # troca de modo/câmera
        self.mode = "manual"
        self.want_target = False            # SEGUIR sem ninguém em cena: pega o primeiro que aparecer
        self.phase, self.error, self.notice = "sem_camera", "", ("", 0.0)
        self.ptz = self.source = None
        self.detector = self.yolo = None
        self.detector_error = ""
        self.profiles: list[str] = []
        self.sim_positions: list = []
        self.quit = threading.Event()
        self.quit_at = None
        self._connect = threading.Event()
        self._reset()

        self.jpg, self.jpg_n = None, 0
        self.jpg_cond = threading.Condition()
        self.view_t = -1e9                  # última vez que alguém pediu a imagem
        self.jpg_t = self.jpg_live = 0.0

        self.joy_t = -1e9
        self.joy_goal, self.joy_now = (0.0, 0.0, 0.0), [0.0, 0.0, 0.0]
        self.joy_on, self.joy_scale = False, (1.0, 1.0)
        self.diag: deque = deque(maxlen=int(600 * MAX_FPS))
        self.joy_seq: dict = {}
        self.fps = 0.0
        self.out_state = "procurando"
        self.seen_hist: deque = deque()
        self.moves: deque = deque(maxlen=4000)
        if cfg["camera"]["kind"]:
            self._connect.set()

    def _base_framing(self) -> None:
        v = self.cfg["framing"]
        size, x, y = self.cfg["my_framing"] if v == "meu" and self.cfg["my_framing"] else (FRAMINGS.get(v, 0.8), 0, 0)
        set_params(self.params, dict(framing=size, offset_x=x, offset_y=y))

    def _reset(self) -> None:
        self.cam_model = CameraModel()
        if self.cfg["lag"]:
            self.cam_model.lag = clamp(float(self.cfg["lag"]), 0.0, 1.4)
        self.tracker, self.ego = SceneTracker(), EgoMotion()
        self.pilot = Autopilot(self.cam_model)

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True, name="motor")
        self.thread.start()
        threading.Thread(target=self._joy_loop, daemon=True, name="joystick").start()

    def say(self, msg: str) -> None:
        log.info(msg)
        self.notice = (msg, time.monotonic())

    # ================================================================ ações da interface
    def do(self, a: dict) -> dict:
        fn = getattr(self, "do_" + str(a.get("a", "")), None)
        if fn is None:
            raise ValueError("ação desconhecida")
        return fn(a) or {}

    def do_seguir(self, a) -> None:
        with self.lock:
            if self.ptz is None:
                raise RuntimeError("Conecte a câmera primeiro")
            if self.yolo is None and self.detector is None:
                raise RuntimeError(self.detector_error or "Ainda carregando a detecção de pessoas, tente já já")
            tr = self.tracker
            if self.mode != "auto":
                t = self._next()                # o mesmo que está marcado na imagem
                if t is None:
                    tr.clear()
                    self.want_target = True
                elif t is not tr.target:
                    tr.clear()
                    tr._set(t)
            self.pilot.reset()
            self.joy_on = False
            self.mode = "auto"

    def _next(self):
        """Quem o SEGUIR vai pegar agora: o escolhido, se ainda está em cena; senão o principal."""
        tr = self.tracker
        return tr.target if tr.target is not None and tr.lost_for() <= 1.0 else tr.main()

    def do_parar(self, a=None) -> None:
        """Manual e parado."""
        with self.lock:
            self.mode, self.want_target, self.joy_on = "manual", False, False
            if self.ptz:
                self.ptz.stop()

    def do_alternar(self, a) -> None:
        self.do_parar() if self.mode == "auto" else self.do_seguir(a)

    def do_joy(self, a) -> None:
        """Joystick: x>0 direita, y>0 sobe, z>0 aproxima (-1..1). Repetir enquanto segura."""
        if self.ptz is None:
            raise RuntimeError("Conecte a câmera primeiro")
        x, y, z = (self._num(a.get(k, 0)) for k in "xyz")
        who, n = str(a.get("id", ""))[:40], self._num(a.get("n", 0), 1e15)
        with self.lock:
            if n and n < self.joy_seq.get(who, 0):
                return                              # chegou fora de ordem
            if len(self.joy_seq) > 50:
                self.joy_seq.clear()
            self.joy_seq[who] = n
            still = not (x or y or z)
            if self.mode == "auto":
                if still:
                    return
                self.mode, self.want_target = "manual", False
            if not self.joy_on:
                if still:
                    return
                self.joy_scale = self._joy_calib()      # fixa durante todo o gesto
                self.joy_now, self.joy_on = [0.0, 0.0, 0.0], True
            self.joy_t = time.monotonic()
            self.joy_goal = self._joy_curve(x, y, z)

    def _joy_calib(self) -> tuple:
        """(limite do motor, proporção vertical). Com zoom fechado o mesmo comando atravessa a tela
        num instante: limita. E iguala os dois eixos, para a diagonal sair na direção da mão."""
        m, top = self.cam_model, self.cfg["joy_max"]
        ratio = 1.0
        if m.learned[0]:
            top = min(top, max(0.05, 2.2 * self.cfg["joy_max"] / m.gain[0]))
            if m.learned[1]:
                ratio = clamp(m.gain[0] * 16 / (m.gain[1] * 9), 0.6, 1.6)
        return top, ratio

    def _joy_curve(self, x: float, y: float, z: float) -> tuple:
        top, ratio = self.joy_scale
        d = min(1.0, math.hypot(x, y))
        p = t = 0.0
        if d > 0.08:
            # a curva age na distância, não em cada eixo: a direção da mão é respeitada
            v = max(0.04, top * ((d - 0.08) / 0.92) ** 1.6)
            ang = math.atan2(y, x)
            near = round(ang / (math.pi / 2)) * math.pi / 2
            if abs(ang - near) < math.radians(9):
                ang = near                      # quase reto vira reto
            p, t = v * math.cos(ang), v * math.sin(ang) * ratio
            k = max(1.0, abs(t) / max(top, 0.04))
            p, t = p / k, t / k
        w = 0.0
        if abs(z) > 0.05:
            w = math.copysign(max(0.05, min(1.0, 1.5 * self.cfg["joy_max"]) * abs(z) ** 1.6), z)
        return p, t, w

    def _joy_loop(self) -> None:
        """Leva o motor até a velocidade pedida em rampa curta: sai e para sem tranco."""
        dt = 0.04
        while not self.quit.wait(dt):
            if not self.joy_on:
                continue
            with self.lock:
                if not self.joy_on or self.ptz is None:
                    self.joy_on = False
                    continue
                goal = self.joy_goal if time.monotonic() - self.joy_t < 0.5 else (0.0, 0.0, 0.0)
                now = self.joy_now
                top = max(0.1, self.cfg["joy_max"])
                stop = not any(goal)
                for part, lim in (((0, 1), top * dt / (0.22 if stop else 0.40)), ((2,), dt / (0.25 if stop else 0.5))):
                    d = [goal[i] - now[i] for i in part]
                    k = min(1.0, lim / max(1e-9, math.hypot(*d)))
                    for i, v in zip(part, d):
                        now[i] += k * v
                if stop and max(map(abs, now)) < 0.02:
                    self.joy_on = False
                    now[:] = [0.0, 0.0, 0.0]
                self.ptz.set_velocity(*now)

    @staticmethod
    def _num(v, lim: float = 1.0) -> float:
        v = float(v)
        return max(-lim, min(lim, v)) if math.isfinite(v) else 0.0

    def do_select(self, a) -> None:
        with self.lock:
            if not self.tracker.select_at(self._num(a["x"]), self._num(a["y"])):
                raise RuntimeError("Não há ninguém nesse ponto")
            self.want_target = False
            self.pilot.reset()

    def do_framing(self, a) -> None:
        v = a["v"]
        size, x, y = self.cfg["my_framing"] or (0.8, 0.0, 0.0) if v == "meu" else (FRAMINGS[v], 0.0, 0.0)
        set_params(self.params, dict(framing=size, offset_x=x, offset_y=y, zoom_auto=True))
        self.cfg["framing"] = v
        for k in ("framing", "offset_x", "offset_y", "zoom_auto"):
            self.cfg["params"].pop(k, None)
        self.cfg.save()

    def do_frame_now(self, a) -> None:
        """Grava como a pessoa está na tela agora; o automático passa a manter assim."""
        with self.lock:
            t = self._next()
            if t is None or not t.size:
                raise RuntimeError("Não estou vendo a pessoa. Enquadre-a primeiro")
            size = clamp(t.size, *LIMITS["framing"])
            self.cfg["my_framing"] = [round(float(size), 3), round(float(clamp(t.x - 0.5, *LIMITS["offset_x"])), 3),
                                      round(float(clamp(t.y - eye_line(size), *LIMITS["offset_y"])), 3)]
        self.do_framing({"v": "meu"})
        self.say("Enquadramento gravado como “Meu”")

    def do_style(self, a) -> None:
        set_params(self.params, STYLES[a["v"]])
        for k in STYLES[a["v"]]:
            self.cfg["params"].pop(k, None)
        self.cfg["style"] = a["v"]
        self.cfg.save()

    def do_params(self, a) -> None:
        vals = dict(a["v"])
        if "joy_max" in vals:
            self.cfg["joy_max"] = clamp(self._num(vals.pop("joy_max")), 0.05, 1.0)
        before = vars(self.params).copy()
        set_params(self.params, vals)
        for k, v in vars(self.params).items():
            if k in vals:
                self.cfg["params"][k] = v
        if any(k in vals and before[k] != getattr(self.params, k) for k in ("framing", "offset_x", "offset_y")):
            self.cfg["framing"] = ""
        if any(k in vals for k in STYLES["natural"]):
            self.cfg["style"] = ""
        self.cfg.save()

    def do_padrao(self, a) -> None:
        """Volta os ajustes finos ao padrão, mantendo enquadramento e estilo escolhidos."""
        self.cfg["params"] = {}
        self.cfg["framing"] = self.cfg["framing"] or "corpo"
        self.cfg["style"] = self.cfg["style"] or "natural"
        set_params(self.params, vars(Params()))
        set_params(self.params, STYLES[self.cfg["style"]])
        self._base_framing()
        self.cfg.save()

    # ---- posições salvas (presets da própria câmera)
    @property
    def real(self) -> bool:
        return self.cfg["camera"]["kind"] == "onvif"

    @property
    def positions(self) -> list:
        return self.cfg["positions"] if self.real else self.sim_positions

    def _need_ptz(self):
        if self.ptz is None:
            raise RuntimeError("Conecte a câmera primeiro")
        return self.ptz

    def do_goto(self, a) -> None:
        ptz, pos = self._need_ptz(), self.positions
        i = int(a["i"])
        if not 0 <= i < len(pos):
            raise RuntimeError("Essa posição ainda não foi salva")
        with self.lock:
            self.mode, self.want_target, self.joy_on = "manual", False, False
            self.cam_model.pause(time.monotonic() + 6)
            ptz.goto(pos[i]["token"])

    def do_save_pos(self, a) -> None:
        ptz, pos = self._need_ptz(), self.positions
        name = " ".join(str(a.get("name", "")).split())[:24]
        i = a.get("i")
        old = pos[int(i)] if i is not None else None
        if old is None and len(pos) >= 12:
            raise RuntimeError("Limite de 12 posições; apague uma antes")
        name = name or (old["name"] if old else f"Posição {len(pos) + 1}")
        try:
            token = ptz.save(name, old and old["token"])
        except Exception as e:
            raise RuntimeError(f"A câmera não salvou a posição: {friendly_error(e)}")
        if old:
            old.update(name=name, token=token)
        else:
            pos.append(dict(name=name, token=token))
        self.cfg.save()
        self.say(f"Posição “{name}” salva")

    def do_del_pos(self, a) -> None:
        # tira só do painel; a posição continua gravada na câmera
        self.positions.pop(int(a["i"]))
        self.cfg.save()

    def do_rename_pos(self, a) -> None:
        name = " ".join(str(a.get("name", "")).split())[:24]
        if name:
            self.positions[int(a["i"])]["name"] = name
            self.cfg.save()

    def do_import_pos(self, a) -> None:
        have = {p["token"] for p in self.positions}
        try:
            new = [(t, n) for t, n in self._need_ptz().list_positions() if t not in have]
        except Exception as e:
            raise RuntimeError(f"A câmera não listou as posições: {friendly_error(e)}")
        room = 12 - len(have)
        self.positions.extend(dict(name=n[:24], token=t) for t, n in new[:room])
        self.cfg.save()
        self.say(f"{min(len(new), max(room, 0))} posições importadas" if new else "Nenhuma posição nova na câmera")

    # ---- câmera
    def do_camera(self, a) -> None:
        if self.cfg.temp:                   # saindo do treino: volta a configuração verdadeira
            self.cfg.__init__(self.cfg.path)
        c, cam = a["v"], self.cfg["camera"]
        kind = c.get("kind", "onvif")
        if kind not in ("onvif", "sim"):
            raise ValueError("tipo de câmera inválido")
        if kind == "onvif":
            host = str(c.get("host", "")).strip()
            if not host:
                raise RuntimeError("Preencha o IP da câmera")
            port = int(c.get("port") or 2000)
            if not 0 < port < 65536:
                raise RuntimeError("Porta inválida")
            if host != cam["host"]:
                # câmera diferente: nada do que foi aprendido ou salvo vale para ela
                self.cfg["invert"], self.cfg["lag"] = [False] * 3, None
                self.cfg["positions"], cam["profile"] = [], None
            user = str(c.get("user", ""))
            if c.get("password"):
                cam["password"] = str(c["password"])
            elif host != cam["host"]:
                cam["password"] = ""        # nunca manda a senha de uma câmera para outra
            prof = c.get("profile", cam["profile"])
            cam.update(host=host, port=port, user=user, rtsp=str(c.get("rtsp", "")).strip(),
                       profile=int(prof) if prof not in (None, "") else None)
        cam["kind"] = kind
        self.cfg.save()
        self.do_parar()
        self._connect.set()

    def do_disconnect(self, a) -> None:
        self.do_parar()
        self.cfg["camera"]["kind"] = ""
        self.cfg.save()
        self._connect.set()

    def do_invert(self, a) -> None:
        i = {"pan": 0, "tilt": 1, "zoom": 2}[a["v"]]
        self._flip(i)

    def _flip(self, i) -> None:
        self.cam_model.unflip(i)
        if self.ptz:
            self.ptz.stop()
            self.ptz.invert[i] = not self.ptz.invert[i]
            if self.real:
                self.cfg["invert"] = list(self.ptz.invert)
        self.cfg.save()

    def do_discover(self, a) -> dict:
        return {"found": discover()}

    def do_lan(self, a) -> None:
        self.cfg["lan"] = bool(a["v"])
        self.cfg.save()

    def do_quit(self, a) -> None:
        wait = clamp(self._num(a.get("wait", 0), 60), 0, 60)
        self.quit_at = time.monotonic() + wait
        if not wait:
            self.do_parar()
            self.quit.set()

    def do_ficar(self, a) -> None:
        """Alguém pediu para abrir de novo: cancela um fechamento marcado."""
        self.quit_at = None

    # ================================================================ estado para a interface
    def state(self) -> dict:
        m, cam, now = self.cam_model, self.cfg["camera"], time.monotonic()
        det = self.detector or self.yolo
        msg, t = self.notice
        T = self.tracker.target
        return dict(
            mode=self.mode, phase=self.phase, state=self.out_state,
            error=self.error or (self.ptz.error if self.ptz else "") or self.detector_error,
            notice=msg if now - t < 6 else "",
            waiting=self.want_target, target=T is not None, next=self._next() is not None, people=len(self.tracker.visible()),
            detector=det.device_name if det else "", cpu=bool(det) and det.device == "cpu",
            fps=round(self.fps, 1), params=vars(self.params), joy_max=self.cfg["joy_max"], my_framing=self.cfg["my_framing"] is not None,
            framing=self.cfg["framing"], style=self.cfg["style"],
            positions=[p["name"] for p in self.positions],
            profiles=self.profiles, lan=self.cfg["lan"], invert=self.ptz.invert if self.ptz else [False] * 3,
            camera={k: cam[k] for k in ("kind", "host", "port", "user", "profile", "rtsp")}
            | {"has_password": bool(cam["password"])},
            health=self.health(now),
        )

    def diagnostic(self) -> str:
        """Últimos 10 minutos em números (sem imagem, IP ou senha), para entender um defeito."""
        head = ("t,modo,estado,pessoas,alvo,x,y,vx,tamanho,sumido,pan,tilt,zoom,cam_dx,cam_dy,cam_s,medido,"
                "ganho_pan,ganho_tilt,ganho_zoom,atraso,minima,fps")
        p = vars(self.params)
        return "\n".join(["# " + " ".join(f"{k}={v}" for k, v in p.items()), head,
                          *(",".join(map(str, r)) for r in list(self.diag))])

    def health(self, now) -> list:
        if self.phase != "ok":
            return []
        lv = lambda v, warn, bad: "bad" if v >= bad else "warn" if v >= warn else "ok"
        rows = [dict(n="Vídeo analisado", v=f"{self.fps:.0f} quadros/s", c=lv(-self.fps, -8, -4),
                     tip="Abaixo de 8 a câmera anda mais devagar por segurança")]
        m = self.cam_model
        rows.append(dict(n="Atraso da câmera", v=f"{m.lag:.2f} s".replace(".", ",") if m.lag_learned else "medindo…",
                         c=lv(m.lag, 0.7, 1.1) if m.lag_learned else "off",
                         tip="Medido sozinho e já descontado do movimento"))
        if self.mode == "auto" and self.seen_hist:
            pct = 100 * sum(v for _, v in self.seen_hist) / len(self.seen_hist)
            rows.append(dict(n="Tempo com ele à vista", v=f"{pct:.0f}%", c=lv(-pct, -90, -70), tip="Último minuto"))
        mv = [u for t, u in list(self.moves) if now - t < 60]
        starts = turns = 0
        for i in (0, 1):
            last = prev = 0
            for u in mv:
                s = (u[i] > 0) - (u[i] < 0)
                starts += s != 0 and prev == 0
                if s:
                    turns += last != 0 and s != last
                    last = s
                prev = s
        rows.append(dict(n="Partidas do motor", v=f"{starts}/min", c=lv(starts, 45, 80), tip="Muitas partidas gastam a PTZ"))
        rows.append(dict(n="Trocas de direção", v=f"{turns}/min", c=lv(turns, 25, 45),
                         tip="Se ficar vermelho, use o estilo Suave"))
        e = self.ptz.stats()["errors"] if self.ptz else 0
        rows.append(dict(n="Falhas de comunicação", v=f"{e}/min", c=lv(e, 1, 6), tip="Confira cabo e rede"))
        return rows

    # ================================================================ laço
    def _load_yolo(self) -> None:
        try:
            path = self.model_name
            if "/" not in path and "\\" not in path:
                path = str(data_dir() / path)       # baixado uma vez, fica fora da pasta do programa
            self.yolo = PoseDetector(path, device=self.want_device)
            log.info("Detecção de pessoas pronta (%s)", self.yolo.device_name)
        except Exception as e:
            log.exception("Detector")
            self.detector_error = f"A detecção de pessoas não carregou: {e}"

    def _open(self) -> None:
        """Conecta na câmera configurada."""
        self._close()
        cam = dict(self.cfg["camera"])
        self.error, self.profiles = "", []
        if not cam["kind"]:
            self.phase = "sem_camera"
            return
        self.phase = "conectando"
        self._reset()
        if cam["kind"] == "onvif":
            from .video import FrameSource
            ptz = OnvifPTZ(cam["host"], cam["port"], cam["user"], cam["password"], cam["profile"])
            ptz.connect()
            self.profiles = [ptz.describe(i) for i in range(len(ptz.profiles))]
            source, det = FrameSource(cam["rtsp"] or ptz.stream_uri(), self.backend, hwaccel=self.hwaccel), None
        else:
            from . import sim
            if cam["kind"] == "video":
                world, det = sim.VideoWorld(cam["video"]), None
            else:
                world = sim.StageWorld(people=3, seed=int(time.time()))
                det = sim.StageDetector(world)
            ptz, source = sim.SimPTZ(world), sim.SimSource(world)
        ptz.invert = list(self.cfg["invert"]) if cam["kind"] == "onvif" else [False] * 3
        ptz.on_sent = self._sent
        ptz.start()
        source.start()
        if det is None and self.yolo is None and not self.detector_error:
            threading.Thread(target=self._load_yolo, daemon=True).start()
        with self.lock:
            self.ptz, self.source, self.detector = ptz, source, det
            self.opened_t = time.monotonic()
            self.phase = "sem_video"

    def _sent(self, t, u) -> None:
        self.cam_model.sent(t, u)
        self.moves.append((t, u))

    def _close(self) -> None:
        with self.lock:
            ptz, source = self.ptz, self.source
            self.ptz = self.source = self.detector = None
            self.mode = "manual"
        if ptz:
            ptz.close()
        if source:
            source.stop()

    def _run(self) -> None:
        seq, last, retry = -1, time.monotonic(), 0.0
        while not self.quit.is_set():
            if self.quit_at and time.monotonic() > self.quit_at:
                self.quit.set()
                break
            if self._connect.is_set() or (retry and time.monotonic() > retry):
                self._connect.clear()
                retry = 0.0
                try:
                    self._open()
                except Exception as e:
                    log.warning("Conexão: %s", e)
                    self.phase, self.error = "erro", str(e)
                    # senha errada NÃO é repetida: várias câmeras bloqueiam o acesso
                    if "senha" not in str(e).lower():
                        retry = time.monotonic() + 6
                seq = -1
                continue
            src = self.source
            if src is None:
                self._connect.wait(0.2)
                continue
            try:
                t0 = time.monotonic()
                frame, seq = src.read(seq, timeout=0.5)
                now = time.monotonic()
                if frame is None:
                    self._no_video(src, now)
                    continue
                self.phase, self.error, self.jpg_live = "ok", "", now
                self._step(frame, now, now - last)
                last = now
                time.sleep(max(0.0, 1 / MAX_FPS - (time.monotonic() - t0)))
            except Exception:
                log.exception("Erro no laço; câmera parada")
                if self.mode == "auto" and self.ptz:
                    self.ptz.stop()
                self.say("Erro interno (veja o registro). Continuando…")
                time.sleep(0.5)
        self._close()

    def _no_video(self, src, now) -> None:
        with self.lock:
            if self.mode == "auto" and self.ptz:
                self.ptz.stop()         # sem imagem não se mexe às cegas
                self.pilot.reset()
        last = max(self.jpg_live, getattr(self, "opened_t", now))
        if now - last > 25:                 # o leitor de vídeo pode ter travado: refaz tudo
            self.say("Vídeo parado; reconectando")
            self._connect.set()
        if now - getattr(self, "opened_t", now) > 6 or self.phase == "ok":
            self.phase = "sem_video"
            self.error = "O vídeo da câmera não está chegando. Tentando de novo…"

    def _step(self, frame, now: float, dt: float) -> None:
        self.fps = 0.9 * self.fps + 0.1 / max(dt, 1e-3) if self.fps else 10.0
        det = self.detector or self.yolo
        people = det.detect(frame) if det else []
        m = self.cam_model
        with self.lock:
            if self.ptz is None:
                return
            shift = m.motion(self.ego, frame, people, now, dt)
            self.tracker.update(people, shift, now, frame)
            for i, name in enumerate(("horizontal", "vertical", "do zoom")):
                if m.flipped[i]:
                    self._flip(i)
                    self.say(f"Percebi que o sentido {name} da câmera é invertido e corrigi")
            if self.real and m.lag_learned and abs((self.cfg["lag"] or 0) - m.lag) > 0.1:
                self.cfg["lag"] = round(float(m.lag), 2)
                self.cfg.save()
            if self.want_target and self.tracker.select_main():
                self.want_target = False
                self.pilot.reset()
            if self.mode == "auto":
                T = self.tracker.target
                o = self.pilot.step(now, dt, T, self.params, self.tracker.zoomed, clamp(self.fps / 8, 0.35, 1.0))
                self.out_state = o.state
                self.ptz.set_velocity(o.pan, o.tilt, o.zoom)
                self.seen_hist.append((now, T is not None and T.seen == now))
                while now - self.seen_hist[0][0] > 60:
                    self.seen_hist.popleft()
            else:
                self.out_state = "manual"
                self.seen_hist.clear()
        T, u = self.tracker.target, m.cmd_at(now)
        self.diag.append((round(now, 2), self.mode, self.out_state, len(people), *(
            (T.id, round(T.x, 3), round(T.y, 3), round(T.vx, 3), round(T.size or 0, 2), round(now - T.seen, 1))
            if T else ("",) * 6), *u, *(round(float(v), 4) for v in (shift.dx, shift.dy, shift.s)), int(shift.ok),
            *(round(float(v), 2) for v in (*m.gain, m.lag, m.floor[0], self.fps))))
        if now - self.view_t < 3 and now - self.jpg_t > 0.095:
            self.jpg_t = now
            self._publish(frame)

    def _publish(self, frame) -> None:
        h, w = frame.shape[:2]
        W = 640
        img = cv2.resize(frame, (W, int(h * W / w)), interpolation=cv2.INTER_AREA)
        H = img.shape[0]
        T = self.tracker.target if self.mode == "auto" else self._next()
        for t in self.tracker.visible():
            me = t is T
            color = ((80, 220, 60) if self.mode == "auto" else (0, 190, 255)) if me else (190, 190, 190)
            p = t.p
            cv2.rectangle(img, (int(p.x1 * W), int(p.y1 * H)), (int(p.x2 * W), int(p.y2 * H)), color,
                          3 if me else 1, cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            with self.jpg_cond:
                self.jpg, self.jpg_n = jpg.tobytes(), self.jpg_n + 1
                self.jpg_cond.notify_all()
