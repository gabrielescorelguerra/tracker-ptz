"""Servidor do painel (só biblioteca padrão). Por padrão só atende este computador."""
from __future__ import annotations

import hmac
import json
import logging
import socket
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

log = logging.getLogger("ptz.web")
LOCAL = {"localhost", "127.0.0.1", "[::1]", "::1"}


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))         # não envia nada; só descobre a placa de rede
        return s.getsockname()[0]
    except OSError:
        return ""
    finally:
        s.close()


def make_server(engine, port: int = 8080) -> ThreadingHTTPServer:
    lan = bool(engine.cfg["lan"])
    page = (Path(__file__).parent / "ui.html").read_bytes()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 60

        def log_message(self, *a) -> None: ...

        def _send(self, body: bytes, ctype="application/json", code=200, extra=()) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200) -> None:
            self._send(json.dumps(obj, ensure_ascii=False).encode(), code=code)

        def _allowed(self) -> bool:
            """Neste PC: só pelo nome local (evita site malicioso apontando para cá).
            Na rede: precisa da chave do link."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
                return False
            if self.client_address[0] in ("127.0.0.1", "::1") and host in LOCAL:
                return True
            if not lan:
                return False
            key = engine.cfg["key"]
            q = parse_qs(urlparse(self.path).query).get("k", [""])[0]
            c = SimpleCookie(self.headers.get("Cookie") or "").get("ptzk")
            return any(hmac.compare_digest(v.encode(), key.encode()) for v in (q, c.value if c else ""))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if not self._allowed():
                return self._send("Acesso negado. Use o link completo mostrado no painel do PC.".encode(),
                                  "text/plain; charset=utf-8", 403)
            if path == "/":
                extra = [("X-Frame-Options", "SAMEORIGIN")]
                if "k=" in (urlparse(self.path).query or ""):
                    extra.append(("Set-Cookie", f"ptzk={engine.cfg['key']}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000"))
                return self._send(page, "text/html; charset=utf-8", extra=extra)
            if path == "/api/state":
                s = engine.state()
                local = self.client_address[0] in ("127.0.0.1", "::1")
                s["lan_url"] = f"http://{lan_ip()}:{port}/?k={engine.cfg['key']}" if lan and local else ""
                s["lan_on"] = lan
                return self._json(s)
            if path == "/video":
                return self._video()
            self._send(b"", "text/plain", 404)

        def _video(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.connection.settimeout(5)
            with engine.jpg_cond:
                engine.viewers += 1
            n = engine.jpg_n
            try:
                while not engine.quit.is_set():
                    with engine.jpg_cond:
                        engine.jpg_cond.wait_for(lambda: engine.jpg_n != n, 2)
                        if engine.jpg_n == n:
                            continue
                        n, jpg = engine.jpg_n, engine.jpg
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except OSError:
                pass
            finally:
                with engine.jpg_cond:
                    engine.viewers -= 1

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 65536:
                self.close_connection = True
                return self._json({"error": "grande demais"}, 413)
            body = self.rfile.read(n)
            # exigir JSON impede que outro site dispare comandos com um formulário
            if not self._allowed() or "application/json" not in (self.headers.get("Content-Type") or ""):
                return self._json({"error": "acesso negado"}, 403)
            if urlparse(self.path).path != "/api/do":
                return self._json({"error": "não existe"}, 404)
            try:
                a = json.loads(body)
                self._json({"ok": True, **engine.do(a)})
            except (KeyError, ValueError, TypeError, IndexError) as e:
                self._json({"error": f"pedido inválido: {e}"}, 400)
            except OSError:
                raise
            except Exception as e:
                self._json({"error": str(e)}, 409)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        # no Windows, "reusar endereço" deixaria duas cópias abertas na mesma porta
        allow_reuse_address = __import__("os").name != "nt"

        def handle_error(self, request, client_address) -> None:
            log.debug("conexão encerrada", exc_info=True)

    return Server(("0.0.0.0" if lan else "127.0.0.1", port), H)
