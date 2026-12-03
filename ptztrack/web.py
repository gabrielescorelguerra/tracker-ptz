"""UI web mínima (stdlib): vídeo MJPEG ao vivo + sliders. Clique na pessoa pra travar nela."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .params import PRESETS, SPECS, SharedParams

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>PTZ Tracker</title>
<style>
:root{color-scheme:dark;--bg:#14171c;--fg:#e6e8eb;--mut:#8b93a0;--ac:#4c9aff;--card:#1d222a;--line:#2b313b;
 --ok:#2fbf71;--warn:#f0b429;--bad:#ef4e4e;--na:#5b6573}
@media(prefers-color-scheme:light){:root{color-scheme:light;--bg:#f4f5f7;--fg:#1b1f24;--mut:#5f6773;--card:#fff;--line:#e3e6ea;
 --ok:#1a9b57;--warn:#b7791f;--bad:#d64045;--na:#9aa3ae}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px system-ui,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px;display:grid;gap:16px;grid-template-columns:minmax(0,2fr) minmax(0,1fr)}
@media(max-width:860px){main{grid-template-columns:minmax(0,1fr)}}
img{width:100%;border-radius:8px;cursor:crosshair;background:#000;display:block}
.card{background:var(--card);border-radius:10px;padding:14px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut);margin:16px 0 4px}
h2:first-child{margin-top:0}
label{display:flex;justify-content:space-between;gap:8px;color:var(--mut);font-size:13px;margin-top:10px}
input[type=range]{width:100%;accent-color:var(--ac)}
button{background:var(--ac);color:#fff;border:0;border-radius:6px;padding:8px 12px;margin:6px 6px 0 0;font:inherit;cursor:pointer}
button.ghost{background:transparent;color:var(--fg);border:1px solid var(--line)}
button.ghost.on{border-color:var(--ac);color:var(--ac);font-weight:600}
#pdesc{color:var(--mut);font-size:13px;min-height:1.2em;margin:8px 0 18px}
#st{color:var(--mut);font-size:13px;margin-top:8px}
table{width:100%;border-collapse:collapse;font-size:14px;margin-top:4px}
th,td{text-align:left;padding:8px 6px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:500;font-size:12px;white-space:nowrap}
td.v{font-variant-numeric:tabular-nums;white-space:nowrap}
.pill{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.dot{width:10px;height:10px;border-radius:50%;background:var(--na)}
.ok .dot{background:var(--ok)}.warn .dot{background:var(--warn)}.bad .dot{background:var(--bad)}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.hint{color:var(--mut);font-size:12px}
#hsum{float:right;font-size:13px}
@media(max-width:600px){.ref,.hcol{display:none}}
</style>
<main>
 <div>
  <img id=v src="/stream.mjpg" alt="vídeo da câmera">
  <div id=st></div>
  <div class=hint style="margin-top:4px">Clique numa pessoa pra seguir só ela.</div>
  <div class=card style="margin-top:16px">
   <h2>Saúde da PTZ <span id=hsum></span></h2>
   <table><thead><tr><th>Métrica</th><th>Últimos 60 s</th><th class=ref>Normal</th><th>Situação</th><th class=hcol>O que fazer</th></tr></thead>
   <tbody id=ht></tbody></table>
  </div>
 </div>
 <div class=card id=ctl>
  <button onclick="cmd('toggle')" id=pb>Pausar</button><button class=ghost onclick="cmd('auto')">Auto-seleção</button><button class=ghost onclick="cmd('home')">Home</button>
  <h2 style="margin-top:16px">Presets</h2>
  <div id=pr></div><div id=pdesc></div>
  <div id=sl></div>
 </div>
</main>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function j(u,o){return (await fetch(u,o)).json()}
function post(u,b){return j(u,{method:'POST',body:JSON.stringify(b)})}
function cmd(c){post('/api/cmd',{cmd:c})}
let presets={};
function markPreset(name){
 for(const b of $('pr').children) b.classList.toggle('on',b.dataset.k===name);
 $('pdesc').textContent=name&&presets[name]?presets[name].desc:'Personalizado';
}
async function sliders(){
 const [specs,vals]=await Promise.all([j('/api/specs'),j('/api/params')]);
 $('sl').innerHTML='';let g='';
 for(const s of specs){
  if(s.group!==g){g=s.group;const h=document.createElement('h2');h.textContent=g;$('sl').appendChild(h)}
  const d=document.createElement('div');const f=v=>(+v).toFixed(s.step>=1?0:2);
  if(s.type==='bool'){d.innerHTML=`<label><span>${esc(s.label)}</span><input type=checkbox ${vals[s.name]?'checked':''}></label>`;
   d.querySelector('input').onchange=e=>{post('/api/params',{[s.name]:e.target.checked});markPreset('')};}
  else{d.innerHTML=`<label><span>${esc(s.label)}</span><b>${f(vals[s.name])}</b></label><input type=range min=${s.min} max=${s.max} step=${s.step} value=${vals[s.name]}>`;
   const i=d.querySelector('input'),b=d.querySelector('b');
   i.oninput=()=>{b.textContent=f(i.value);post('/api/params',{[s.name]:+i.value});markPreset('')};}
  $('sl').appendChild(d);
 }
 markPreset(vals.preset);
}
async function init(){
 presets=await j('/api/presets');
 for(const [k,p] of Object.entries(presets)){
  const b=document.createElement('button');b.className='ghost';b.dataset.k=k;b.textContent=p.label;b.title=p.desc;
  b.onclick=async()=>{await post('/api/preset',{name:k});sliders()};
  $('pr').appendChild(b);
 }
 sliders();
}
const fmt=v=>v==null?'—':(Number.isInteger(v)?v:v.toFixed(1));
const LV={ok:'Normal',warn:'Atenção',bad:'Crítico',na:'—'};
function health(rows,lv){
 $('ht').innerHTML=rows.map(r=>`<tr><td>${esc(r.label)}</td><td class=v>${fmt(r.value)} ${esc(r.unit)}</td>
  <td class="v ref hint">${esc(r.ref)}</td><td><span class="pill ${r.level}"><span class=dot></span>${LV[r.level]}</span></td>
  <td class="hint hcol">${esc(r.hint)}</td></tr>`).join('');
 $('hsum').className='pill '+lv;$('hsum').innerHTML=`<span class=dot></span>${LV[lv]}`;
}
$('v').onclick=e=>{const r=e.target.getBoundingClientRect();post('/api/select',{x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height})};
const STATE={tracking:'seguindo',predicting:'prevendo trajetória',lost:'perdeu o alvo',idle:'procurando',paused:'pausado'};
setInterval(async()=>{try{const s=await j('/api/status');
 $('st').textContent=`${STATE[s.state]||s.state} · alvo: ${s.target||'—'} · zoom ${s.zoom.toFixed(2)} · pan ${s.pan.toFixed(2)} · tilt ${s.tilt.toFixed(2)}`;
 $('pb').textContent=s.paused?'Retomar':'Pausar';
 if(s.health)health(s.health,s.health_level);}catch(e){}},700);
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
            elif self.path == "/api/presets":
                self._json({k: {"label": v["label"], "desc": v["desc"]} for k, v in PRESETS.items()})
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
            elif self.path == "/api/preset":
                ok = hub.params.apply_preset(str(body.get("name", "")))
                self._json(hub.params.snapshot(), 200 if ok else 400)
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
