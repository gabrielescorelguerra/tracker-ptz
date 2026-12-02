"""UI web mínima (stdlib): vídeo MJPEG ao vivo + sliders. Clique na pessoa pra travar nela."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .params import SPECS, SharedParams

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>PTZ Tracker</title>
<style>
:root{color-scheme:dark light;--bg:#14171c;--fg:#e6e8eb;--mut:#8b93a0;--ac:#4c9aff;--card:#1d222a}
@media(prefers-color-scheme:light){:root{--bg:#f4f5f7;--fg:#1b1f24;--mut:#667;--card:#fff}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px;display:grid;gap:16px;grid-template-columns:2fr 1fr}
@media(max-width:800px){main{grid-template-columns:1fr}}
img{width:100%;border-radius:8px;cursor:crosshair;background:#000;display:block}
.card{background:var(--card);border-radius:10px;padding:14px}
label{display:flex;justify-content:space-between;color:var(--mut);font-size:13px;margin-top:10px}
input[type=range]{width:100%;accent-color:var(--ac)}
button{background:var(--ac);color:#fff;border:0;border-radius:6px;padding:8px 12px;margin:8px 6px 0 0;font:inherit;cursor:pointer}
#st{color:var(--mut);font-size:13px;margin-top:8px}
</style>
<main>
 <div><img id=v src="/stream.mjpg"><div id=st></div><div style="color:var(--mut);font-size:13px;margin-top:4px">Clique numa pessoa pra seguir só ela.</div></div>
 <div class=card id=ctl>
  <button onclick="cmd('toggle')" id=pb>Pausar</button><button onclick="cmd('auto')">Auto-seleção</button><button onclick="cmd('home')">Home</button>
  <div id=sl></div>
 </div>
</main>
<script>
const $=id=>document.getElementById(id);
async function j(u,o){return (await fetch(u,o)).json()}
function post(u,b){return j(u,{method:'POST',body:JSON.stringify(b)})}
function cmd(c){post('/api/cmd',{cmd:c})}
async function init(){
 const [specs,vals]=await Promise.all([j('/api/specs'),j('/api/params')]);
 $('sl').innerHTML='';
 for(const s of specs){
  const d=document.createElement('div');
  if(s.type==='bool'){d.innerHTML=`<label><span>${s.label}</span><input type=checkbox ${vals[s.name]?'checked':''}></label>`;
   d.querySelector('input').onchange=e=>post('/api/params',{[s.name]:e.target.checked});}
  else{d.innerHTML=`<label><span>${s.label}</span><b>${(+vals[s.name]).toFixed(2)}</b></label><input type=range min=${s.min} max=${s.max} step=${s.step} value=${vals[s.name]}>`;
   const i=d.querySelector('input'),b=d.querySelector('b');
   i.oninput=()=>{b.textContent=(+i.value).toFixed(2);post('/api/params',{[s.name]:+i.value})};}
  $('sl').appendChild(d);
 }
}
$('v').onclick=e=>{const r=e.target.getBoundingClientRect();post('/api/select',{x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height})};
setInterval(async()=>{try{const s=await j('/api/status');$('st').textContent=
 `${s.state} · ${s.fps.toFixed(0)} fps · zoom ${s.zoom.toFixed(2)} · ${s.health?`cmds/min ${s.health.cmd} · inversões ${s.health.rev} · erros ${s.health.err} · limite ${s.health.lim} · `:''} pan ${s.pan.toFixed(2)} tilt ${s.tilt.toFixed(2)}`;
 $('pb').textContent=s.paused?'Retomar':'Pausar'}catch(e){}},500);
init();
</script>"""


class Hub:
    """Estado compartilhado entre loop principal e servidor web."""

    def __init__(self, params: SharedParams) -> None:
        self.params = params
        self.jpeg: bytes = b""
        self.cond = threading.Condition()
        self.status: dict = {"state": "idle", "fps": 0.0, "zoom": 0.0, "pan": 0.0, "tilt": 0.0,
                             "paused": False}
        self.actions: list = []     # fila de comandos para o loop principal

    def publish(self, jpeg: bytes) -> None:
        with self.cond:
            self.jpeg = jpeg
            self.cond.notify_all()


def serve(hub: Hub, host: str = "0.0.0.0", port: int = 8080) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/":
                b = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif self.path == "/api/specs":
                self._json(SPECS)
            elif self.path == "/api/params":
                self._json(hub.params.snapshot())
            elif self.path == "/api/status":
                self._json({**hub.status, "paused": hub.params.snapshot()["paused"]})
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                try:
                    last = None
                    while True:
                        with hub.cond:
                            hub.cond.wait(2)
                            jpg = hub.jpeg
                        if not jpg or jpg is last:
                            continue
                        last = jpg
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self._json({"error": "json inválido"}, 400)
            if self.path == "/api/params":
                hub.params.update(**body)
                self._json(hub.params.snapshot())
            elif self.path == "/api/select":
                hub.actions.append(("select", float(body["x"]), float(body["y"])))
                self._json({"ok": True})
            elif self.path == "/api/cmd":
                c = body.get("cmd")
                if c == "toggle":
                    hub.params.update(paused=not hub.params.snapshot()["paused"])
                elif c in ("auto", "home"):
                    hub.actions.append((c,))
                self._json({"ok": True})
            else:
                self.send_error(404)

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True, name="web").start()
    return srv
