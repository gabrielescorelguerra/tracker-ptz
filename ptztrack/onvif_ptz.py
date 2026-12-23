"""Controle PTZ via ONVIF (onvif-zeep) com envio assíncrono.

As chamadas SOAP levam dezenas de ms; rodam numa thread própria e o loop de visão
só atualiza a "velocidade desejada". Cada ContinuousMove leva Timeout curto: se o
programa travar, a câmera para sozinha.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import timedelta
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


class PTZBase:
    """Fila de envio para a câmera numa thread própria.

    * velocidade: só a mais recente importa; reenvia ao mudar e renova enquanto anda;
    * ações (ir/salvar posição): executadas em ordem;
    * se o programa parar de mandar velocidade por `stale_s`, manda Stop sozinho.
    Subclasses implementam _do_move, _do_stop, _do_goto, _do_save, _do_list.
    """
    MIN_GAP = 0.11          # s entre comandos (câmeras baratas engasgam com mais que isso)

    def __init__(self, stale_s: float = 0.7) -> None:
        self.invert = [False, False, False]    # pan, tilt, zoom
        self.stale_s = stale_s
        self.has_zoom = True
        self.on_sent = None             # callback(t, (pan, tilt, zoom)) no sentido LÓGICO
        self.error = ""
        self.sent_n: deque = deque(maxlen=2000)
        self.err_n: deque = deque(maxlen=200)
        self._target = (0.0, 0.0, 0.0)
        self._target_t = 0.0
        self._sent = (0.0, 0.0, 0.0)
        self._sent_t = 0.0
        self._jobs: deque = deque()
        self._wake = threading.Event()
        self._quit = False
        self._thread: Optional[threading.Thread] = None

    def _do_move(self, p, t, z) -> None: raise NotImplementedError
    def _do_stop(self) -> None: raise NotImplementedError
    def _do_goto(self, token) -> None: raise NotImplementedError
    def _do_save(self, name, token=None) -> str: raise NotImplementedError
    def _do_list(self) -> list: return []

    # ---- API (qualquer thread)
    def start(self) -> None:
        self._thread = threading.Thread(target=self._worker, daemon=True, name="ptz")
        self._thread.start()

    def set_velocity(self, pan: float, tilt: float, zoom: float) -> None:
        q = lambda v: round(max(-1.0, min(1.0, v)), 3)
        self._target = (q(pan), q(tilt), q(zoom) if self.has_zoom else 0.0)
        self._target_t = time.monotonic()
        self._wake.set()

    def stop(self) -> None:
        self.set_velocity(0, 0, 0)

    def goto(self, token) -> None:
        self.stop()
        self._jobs.append((self._do_goto, (token,), None))
        self._wake.set()

    def call(self, fn, *args, timeout: float = 8.0):
        """Roda fn na thread da câmera e devolve o resultado."""
        box, done = {}, threading.Event()
        self._jobs.append((fn, args, (box, done)))
        self._wake.set()
        if not done.wait(timeout):
            raise TimeoutError("a câmera não respondeu")
        if "e" in box:
            raise box["e"]
        return box["r"]

    def save(self, name: str, token=None) -> str:
        return self.call(self._do_save, name, token)

    def list_positions(self) -> list:
        return self.call(self._do_list)

    def close(self) -> None:
        self._quit = True
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=4)
        try:
            self._do_stop()
        except Exception:
            pass

    def stats(self) -> dict:
        now = time.monotonic()
        return dict(cmds=sum(now - t < 60 for t in list(self.sent_n)),
                    errors=sum(now - t < 60 for t in list(self.err_n)))

    # ---- thread
    def _worker(self) -> None:
        fails = 0
        while not self._quit:
            self._wake.wait(0.2)
            self._wake.clear()
            try:
                now = time.monotonic()
                tgt = self._target
                if now - self._target_t > self.stale_s:
                    tgt = (0.0, 0.0, 0.0)
                moving, was = any(tgt), any(self._sent)
                if was and not moving:
                    self._do_stop()
                    self._mark((0.0, 0.0, 0.0))
                    self._last_try = now
                while self._jobs:
                    fn, args, ret = self._jobs.popleft()
                    try:
                        r = fn(*args)
                        if ret:
                            ret[0]["r"] = r
                    except Exception as e:
                        if not ret:
                            raise
                        ret[0]["e"] = e
                    finally:
                        if ret:
                            ret[1].set()
                if moving and self._differs(tgt) or moving and now - self._sent_t > 0.8:
                    p, t, z = tgt
                    self._do_move(-p if self.invert[0] else p, -t if self.invert[1] else t,
                                  -z if self.invert[2] else z)
                    self._mark(tgt)
                    # respeita o intervalo mínimo sem perder um Stop
                    rest = self.MIN_GAP - (time.monotonic() - now)
                    if rest > 0:
                        time.sleep(rest)
                    self._wake.set()
                fails = 0
                self.error = ""
            except Exception as e:
                fails += 1
                self.err_n.append(time.monotonic())
                self.error = friendly_error(e)
                log.warning("Câmera: %s", e)
                time.sleep(min(2.0, 0.2 * fails))
                self._wake.set()

    def _differs(self, tgt) -> bool:
        for a, b in zip(tgt, self._sent):
            if (a == 0) != (b == 0) or a * b < 0 or abs(a - b) > max(0.012, 0.08 * abs(b)):
                return True
        return False

    def _mark(self, u) -> None:
        self._sent, self._sent_t = u, time.monotonic()
        self.sent_n.append(self._sent_t)
        if self.on_sent:
            self.on_sent(self._sent_t, u)


def friendly_error(e: Exception) -> str:
    s = f"{type(e).__name__} {e}".lower()
    if any(k in s for k in ("notauthorized", "not authorized", "401", "authority", "unauthorized", "sender not")):
        return "Usuário ou senha recusados pela câmera"
    if "timed out" in s or "timeout" in s:
        return "A câmera não respondeu (confira IP, porta e cabo)"
    if any(k in s for k in ("refused", "unreachable", "no route", "max retries", "10061", "10060")):
        return "Não achei a câmera nesse IP e porta"
    return str(e)[:160] or type(e).__name__


def discover(timeout: float = 2.5) -> list[dict]:
    """Procura câmeras ONVIF na rede (WS-Discovery)."""
    import re
    import socket
    import uuid
    msg = ('<?xml version="1.0" encoding="UTF-8"?><e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" '
           'xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
           'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
           'xmlns:dn="http://www.onvif.org/ver10/network/wsdl"><e:Header>'
           f'<w:MessageID>uuid:{uuid.uuid4()}</w:MessageID>'
           '<w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>'
           '<w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action></e:Header>'
           '<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>').encode()
    ips = {"0.0.0.0"}
    try:                                    # PC com Wi-Fi + cabo: pergunta por todas as placas
        ips |= {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        pass
    socks = []
    for ip in ips:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
            s.bind((ip, 0))
            s.setblocking(False)
            s.sendto(msg, ("239.255.255.250", 3702))
            socks.append(s)
        except OSError:
            continue
    import select
    found, end = {}, time.monotonic() + timeout
    while socks and time.monotonic() < end:
        for s in select.select(socks, [], [], max(0.0, end - time.monotonic()))[0]:
            try:
                data, addr = s.recvfrom(65535)
            except OSError:
                continue
            txt = data.decode("utf-8", "replace")
            name = re.search(r"onvif://www\.onvif\.org/name/([^\s<]+)", txt)
            for url in re.findall(r"http://[^\s<]+", txt):
                u = urlparse(url)
                if "onvif" in u.path and u.hostname == addr[0]:
                    from urllib.parse import unquote
                    found[addr[0]] = dict(host=addr[0], port=u.port or 80,
                                          name=unquote(name.group(1)) if name else "Câmera ONVIF")
    for s in socks:
        s.close()
    return sorted(found.values(), key=lambda d: d["host"])


class OnvifPTZ(PTZBase):
    def __init__(self, host: str, port: int = 2000, user: str = "", password: str = "",
                 profile: Optional[int] = None) -> None:
        super().__init__()
        self.host, self.port, self.user, self.password = host, port, user, password
        self.profile_idx = profile
        self.timeout_ok = True
        self.cam = self.media = self.ptz = None
        self.profiles = []
        self.token = None

    def connect(self) -> None:
        from onvif import ONVIFCamera
        from zeep.transports import Transport
        # sem limite de tempo, uma falha de rede deixaria a câmera andando sem Stop
        tr = Transport(timeout=5, operation_timeout=3)
        last = None
        for adjust in (False, True):    # True compensa relógio errado da câmera, mas nem toda aceita
            try:
                self.cam = ONVIFCamera(self.host, self.port, self.user, self.password,
                                       adjust_time=adjust, transport=tr)
                self.media = self.cam.create_media_service()
                self.profiles = list(self.media.GetProfiles())
                break
            except Exception as e:
                last = e
                log.warning("ONVIF (adjust_time=%s): %s", adjust, e)
        else:
            raise RuntimeError(friendly_error(last)) from last
        if not self.profiles:
            raise RuntimeError("A câmera não informou nenhum perfil de vídeo")
        self.profile_idx = self._pick_profile()
        prof = self.profiles[self.profile_idx]
        self.token = prof.token
        self.ptz = self.cam.create_ptz_service()
        cfg = getattr(prof, "PTZConfiguration", None)
        if cfg is None:
            # o perfil de vídeo leve às vezes vem sem PTZ: comanda por um que tenha
            for p in self.profiles:
                if getattr(p, "PTZConfiguration", None) is not None:
                    self.token, cfg = p.token, p.PTZConfiguration
                    break
        log.info("Perfil %d: %s", self.profile_idx, self.describe(self.profile_idx))
        self._move_req = self.ptz.create_type("ContinuousMove")
        self._move_req.ProfileToken = self.token
        self._stop_req = self.ptz.create_type("Stop")
        self._stop_req.ProfileToken = self.token
        self._stop_req.PanTilt = self._stop_req.Zoom = True

    def _pick_profile(self) -> int:
        """Vídeo menor com largura >= 640: suficiente para detectar e com menos atraso."""
        if self.profile_idx is not None and 0 <= self.profile_idx < len(self.profiles):
            return self.profile_idx
        def width(i):
            try:
                return int(self.profiles[i].VideoEncoderConfiguration.Resolution.Width)
            except Exception:
                return 99999
        idx = range(len(self.profiles))
        good = [i for i in idx if 640 <= width(i) < 99999]
        return min(good or idx, key=width)

    def describe(self, i: int) -> str:
        p = self.profiles[i]
        v = getattr(p, "VideoEncoderConfiguration", None)
        res = getattr(v, "Resolution", None)
        return f"{res.Width}x{res.Height} {v.Encoding}" if res is not None else str(p.Name)

    def stream_uri(self) -> str:
        setup = {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}}
        uri = self.media.GetStreamUri({"StreamSetup": setup,
                                       "ProfileToken": self.profiles[self.profile_idx].token}).Uri
        return inject_credentials(uri, self.user, self.password)

    # ---- comandos (na thread da câmera)
    def _do_move(self, p, t, z) -> None:
        r = self._move_req
        r.Velocity = {"PanTilt": {"x": p, "y": t}}
        if self.has_zoom:
            r.Velocity["Zoom"] = {"x": z}
        r.Timeout = timedelta(seconds=2) if self.timeout_ok else None
        try:
            self.ptz.ContinuousMove(r)
        except Exception as e:
            # só abre mão da proteção se a câmera RECUSOU; falha de rede não conta
            if not self.timeout_ok or "timed out" in str(e).lower() or "connection" in str(e).lower():
                raise
            r.Timeout = None
            self.ptz.ContinuousMove(r)
            self.timeout_ok = False
            log.warning("A câmera não aceita Timeout no movimento; seguindo sem")

    def _do_stop(self) -> None:
        self.ptz.Stop(self._stop_req)

    def _do_goto(self, token) -> None:
        self.ptz.GotoPreset({"ProfileToken": self.token, "PresetToken": token})

    def _do_save(self, name, token=None) -> str:
        req = {"ProfileToken": self.token, "PresetName": name}
        if token:
            req["PresetToken"] = token
        return str(self.ptz.SetPreset(req))

    def _do_list(self) -> list:
        return [(str(p.token), str(p.Name or p.token)) for p in self.ptz.GetPresets({"ProfileToken": self.token}) or []]
