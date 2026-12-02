"""Controle PTZ via ONVIF (onvif-zeep) com envio assíncrono.

As chamadas SOAP levam dezenas de ms; rodam numa thread própria e o loop de visão
só atualiza a "velocidade desejada". Cada ContinuousMove leva Timeout curto: se o
programa travar, a câmera para sozinha.
"""
from __future__ import annotations

import logging
from collections import deque
import threading
import time
from typing import Optional
from urllib.parse import quote, urlparse, urlunparse

log = logging.getLogger("ptz.onvif")


def inject_credentials(url: str, user: str, password: str) -> str:
    u = urlparse(url)
    if u.username or not user:
        return url
    host = u.hostname or ""
    if u.port:
        host += f":{u.port}"
    netloc = f"{quote(user, safe='')}:{quote(password, safe='')}@{host}"
    return urlunparse(u._replace(netloc=netloc))


class OnvifPTZ:
    def __init__(self, host: str, port: int = 80, user: str = "", password: str = "",
                 profile: Optional[int] = None, invert_pan: bool = False,
                 invert_tilt: bool = False, rate_hz: float = 5.0,
                 stale_s: float = 1.0, use_zoom: bool = True,
                 move_timeout: str = "PT2S", wsdl_dir: Optional[str] = None) -> None:
        self.host, self.port, self.user, self.password = host, port, user, password
        self.profile_idx = profile
        self.invert_pan, self.invert_tilt = invert_pan, invert_tilt
        self.rate_hz = rate_hz
        self.stale_s = stale_s          # sem novo comando por esse tempo => para
        self.use_zoom = use_zoom
        self._target_t = time.monotonic()
        self.move_timeout = move_timeout
        self.wsdl_dir = wsdl_dir
        self.zoom_pos = 0.0
        self.pos = None                 # (pan, tilt) atuais, se a câmera informar
        self.limits = None              # (xmin, xmax, ymin, ymax) do perfil, se houver
        self.timeout_ok = True
        self._ev = {"cmd": deque(), "rev": deque(), "err": deque(), "lim": deque()}
        self._last_dir = (0, 0)
        self._target = (0.0, 0.0, 0.0)
        self._sent = (0.0, 0.0, 0.0)
        self._sent_t = 0.0
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.cam = self.media = self.ptz = None
        self.profiles = []
        self.token = None

    # ---------- conexão ----------
    def connect(self) -> None:
        from onvif import ONVIFCamera  # import tardio: só precisa quando há câmera
        kw = {"wsdl_dir": self.wsdl_dir} if self.wsdl_dir else {}
        last = None
        for adjust in (False, True):   # sem ajuste primeiro: algumas câmeras dão fault em GetSystemDateAndTime
            try:
                self.cam = ONVIFCamera(self.host, self.port, self.user, self.password,
                                       adjust_time=adjust, **kw)
                break
            except TypeError:           # versão antiga sem adjust_time
                self.cam = ONVIFCamera(self.host, self.port, self.user, self.password, **kw)
                break
            except Exception as e:
                last = e
                log.warning("Conexão ONVIF falhou (adjust_time=%s): %s", adjust, e)
        else:
            raise RuntimeError(
                f"Não consegui conectar ao ONVIF em {self.host}:{self.port}. Confira IP/porta "
                f"(80, 8080, 2020, 8000), se o ONVIF está ativado, e usuário/senha ONVIF. "
                f"Último erro: {last}")
        self.media = self.cam.create_media_service()
        self.ptz = self.cam.create_ptz_service()
        self.profiles = list(self.media.GetProfiles())
        if not self.profiles:
            raise RuntimeError("Câmera não retornou perfis ONVIF")
        idx = self._pick_profile()
        self.token = self.profiles[idx].token
        self.profile_idx = idx
        cfg = getattr(self.profiles[idx], "PTZConfiguration", None)
        if cfg is not None and getattr(cfg, "DefaultContinuousZoomVelocitySpace", None) is None:
            self.use_zoom = False       # lente fixa / sem zoom motorizado
        self.limits = self._read_limits(cfg)
        log.info("Limites pan/tilt: %s", self.limits or "não informados (firmware decide)")
        log.info("Zoom ONVIF: %s", "sim" if self.use_zoom else "não (desligado)")
        log.info("Perfil ONVIF %d: %s", idx, self.describe_profile(idx))
        self._move_req = self.ptz.create_type("ContinuousMove")
        self._move_req.ProfileToken = self.token
        self._stop_req = self.ptz.create_type("Stop")
        self._stop_req.ProfileToken = self.token
        self._stop_req.PanTilt = True
        self._stop_req.Zoom = True

    @staticmethod
    def _read_limits(cfg):
        try:
            r = cfg.PanTiltLimits.Range
            return (float(r.XRange.Min), float(r.XRange.Max), float(r.YRange.Min), float(r.YRange.Max))
        except Exception:
            return None

    def _clip_to_limits(self, p: float, t: float):
        """Não empurra contra o batente: zera o eixo que já está no limite."""
        if self.limits is None or self.pos is None:
            return p, t
        x, y = self.pos
        x0, x1, y0, y1 = self.limits
        mx, my = 0.03 * (x1 - x0), 0.03 * (y1 - y0)
        if (p > 0 and x >= x1 - mx) or (p < 0 and x <= x0 + mx):
            p = 0.0
        if (t > 0 and y >= y1 - my) or (t < 0 and y <= y0 + my):
            t = 0.0
        return p, t

    def _pick_profile(self) -> int:
        if self.profile_idx is not None:
            return self.profile_idx
        # padrão: primeiro perfil que tenha PTZ configurado
        for i, p in enumerate(self.profiles):
            if getattr(p, "PTZConfiguration", None) is not None:
                return i
        return 0

    def describe_profile(self, i: int) -> str:
        p = self.profiles[i]
        v = getattr(p, "VideoEncoderConfiguration", None)
        if v is None:
            return f"{p.Name}"
        res = getattr(v, "Resolution", None)
        wh = f"{res.Width}x{res.Height}" if res is not None else "?"
        return f"{p.Name} [{v.Encoding} {wh}]"

    def list_profiles(self) -> list[str]:
        return [f"{i}: {self.describe_profile(i)}" for i in range(len(self.profiles))]

    def stream_uri(self) -> str:
        setup = {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}}
        uri = self.media.GetStreamUri({"StreamSetup": setup, "ProfileToken": self.token}).Uri
        return inject_credentials(uri, self.user, self.password)

    # ---------- comandos ----------
    def set_velocity(self, pan: float, tilt: float, zoom: float) -> None:
        pan = -pan if self.invert_pan else pan
        tilt = -tilt if self.invert_tilt else tilt
        zoom = zoom if self.use_zoom else 0.0
        self._target = (max(-1, min(1, pan)), max(-1, min(1, tilt)), max(-1, min(1, zoom)))
        self._target_t = time.monotonic()

    def stop(self) -> None:
        self._target = (0.0, 0.0, 0.0)

    def home(self) -> None:
        self.stop()
        try:
            self.ptz.GotoHomePosition({"ProfileToken": self.token})
        except Exception as e:  # nem toda câmera tem home
            log.warning("GotoHomePosition falhou: %s", e)

    def _note(self, kind: str) -> None:
        self._ev[kind].append(time.monotonic())

    def stats(self) -> dict:
        """Eventos dos últimos 60 s: comandos/min, inversões de sentido, erros, bloqueios de limite."""
        now = time.monotonic()
        out = {}
        for k, q in self._ev.items():
            while q and now - q[0] > 60:
                q.popleft()
            out[k] = len(q)
        return out

    def start(self) -> None:
        self._thread = threading.Thread(target=self._worker, daemon=True, name="onvif-ptz")
        self._thread.start()

    def close(self) -> None:
        self._target = (0.0, 0.0, 0.0)
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2)
        try:
            self.ptz.Stop(self._stop_req)
        except Exception:
            pass

    # ---------- internos ----------
    def _send_move(self, p: float, t: float, z: float) -> None:
        vel = {"PanTilt": {"x": p, "y": t}}
        if self.use_zoom:
            vel["Zoom"] = {"x": z}
        self._move_req.Velocity = vel
        self._move_req.Timeout = self.move_timeout if self.timeout_ok else None
        try:
            self.ptz.ContinuousMove(self._move_req)
        except Exception:
            if not self.timeout_ok:
                raise
            log.warning("Câmera rejeitou Timeout; seguindo sem ele (só o watchdog local protege)")
            self.timeout_ok = False
            self._move_req.Timeout = None
            self.ptz.ContinuousMove(self._move_req)

    def _poll_zoom(self) -> None:
        try:
            st = self.ptz.GetStatus({"ProfileToken": self.token})
            pos = st.Position
            try:
                self.zoom_pos = float(pos.Zoom.x)
            except Exception:
                pass
            try:
                self.pos = (float(pos.PanTilt.x), float(pos.PanTilt.y))
            except Exception:
                pass
        except Exception:
            pass

    def _worker(self) -> None:
        period = 1.0 / self.rate_hz
        last_status = 0.0
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            tgt = self._target
            if t0 - self._target_t > self.stale_s:      # watchdog: laço principal travou
                tgt = (0.0, 0.0, 0.0)
            moving = any(abs(v) > 1e-3 for v in tgt)
            was_moving = any(abs(v) > 1e-3 for v in self._sent)
            if moving:
                clipped = self._clip_to_limits(tgt[0], tgt[1])
                if clipped != tgt[:2]:
                    self._note("lim")
                tgt = (*clipped, tgt[2])
                moving = any(abs(v) > 1e-3 for v in tgt)
            changed = max(abs(a - b) for a, b in zip(tgt, self._sent)) > 0.04
            try:
                if not moving and was_moving:
                    self.ptz.Stop(self._stop_req)
                    self._sent = (0.0, 0.0, 0.0)
                elif moving and (changed or t0 - self._sent_t > 0.8):
                    self._send_move(*tgt)
                    self._note("cmd")
                    d = tuple((v > 0.05) - (v < -0.05) for v in tgt[:2])
                    if any(a and b and a != b for a, b in zip(d, self._last_dir)):
                        self._note("rev")       # inverteu o sentido sem passar por parada
                    self._last_dir = d
                    self._sent, self._sent_t = tgt, t0
                if t0 - last_status > (0.5 if moving else 1.5):
                    self._poll_zoom()
                    last_status = t0
            except Exception as e:
                self._note("err")
                log.warning("Erro ONVIF: %s", e)
                time.sleep(0.5)
            dt = time.monotonic() - t0
            time.sleep(max(0.0, period - dt))
