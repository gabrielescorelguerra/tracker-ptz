import http.client
import json
import threading
import time

import pytest

from ptztrack.config import Config
from ptztrack.engine import Engine
from ptztrack.web import make_server


def wait(fn, t=12):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def app(tmp_path):
    cfg = Config(tmp_path / "c.json")
    cfg["camera"]["kind"] = "sim"
    e = Engine(cfg)
    srv = make_server(cfg, 0)
    srv.engine = e
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    e.start()
    assert wait(lambda: e.phase == "ok" and e.tracker.visible())

    def req(method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
        h = {"Host": f"localhost:{srv.server_address[1]}", "Content-Type": "application/json"} | (headers or {})
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        return r.status, r.read()
    e.req = req
    yield e
    e.quit.set()
    e.thread.join(5)
    srv.shutdown()


def test_follow_joystick_manual_until_asked(app):
    app.req("POST", "/api/do", {"a": "seguir"})
    assert app.mode == "auto"
    assert wait(lambda: app.tracker.target is not None)
    cam = app.source.world.cam
    x = cam.x
    for _ in range(10):
        assert app.req("POST", "/api/do", {"a": "joy", "x": 1, "y": 0, "z": 0})[0] == 200
        time.sleep(0.1)
    assert app.mode == "manual"
    assert cam.x > x + 0.01
    assert wait(lambda: abs(cam.v[0]) < 0.01, 3)    # parou de receber: para sozinha
    time.sleep(1)
    assert app.mode == "manual" and app.ptz._sent == (0, 0, 0)


def test_joystick_ignores_late_messages(app):
    app.do({"a": "joy", "x": 1, "n": 10, "id": "a"})
    app.do({"a": "joy", "x": 0, "n": 12, "id": "a"})
    app.do({"a": "joy", "x": 1, "n": 11, "id": "a"})
    assert app.joy_goal == (0, 0, 0)


def test_joystick_ramp_and_diagonal(app):
    sent, real = [], app.ptz.set_velocity
    app.ptz.set_velocity = lambda *u: (sent.append(u), real(*u))
    for _ in range(14):
        app.do({"a": "joy", "x": 0.7, "y": 0.7})
        time.sleep(0.06)
    top = app.cfg["joy_max"]
    steps = [abs(b[0] - a[0]) for a, b in zip([(0, 0, 0)] + sent, sent)]
    assert max(steps) < 0.25 * top                          # sai sem tranco
    p, t = sent[-1][:2]
    ratio = app.joy_scale[1]
    assert p > 0.4 * top and t / p == pytest.approx(ratio, rel=0.05)    # direção da mão
    n = len(sent)
    app.do({"a": "joy"})
    assert wait(lambda: not app.joy_on, 1) and sent[-1] == (0, 0, 0)
    assert len(sent) - n < 12                               # para rápido, em rampa


def test_joystick_same_speed_every_time(app):
    app.cam_model.learned = [False] * 3
    app.joy_scale = app._joy_calib()
    a = app._joy_curve(1, 0, 0)
    app.cam_model.gain = [0.4, 0.4, 0.3]
    app.joy_scale = app._joy_calib()
    assert app._joy_curve(1, 0, 0) == a and a[0] == app.cfg["joy_max"]


def test_record_my_framing(app):
    assert wait(lambda: app._next() is not None)
    app.do({"a": "frame_now"})
    s = app.state()
    assert s["framing"] == "meu" and s["params"]["framing"] == app.cfg["my_framing"][0]


def test_image_recovers_after_viewer_pause(app):
    get = lambda n: app.req("GET", f"/frame?n={n}")
    assert wait(lambda: get(-1)[0] == 200)
    time.sleep(3.5)                     # doca escondida: ninguém pede imagem
    n = app.jpg_n
    code, jpg = get(n)
    assert code == 200 and jpg[:2] == b"\xff\xd8" and app.jpg_n > n


def test_diagnostic_has_no_secrets(app):
    assert wait(lambda: len(app.diag) > 5)
    app.cfg["camera"].update(password="segredo", host="10.9.9.9")
    text = app.req("GET", "/diagnostico.csv")[1].decode()
    assert "segredo" not in text and "10.9.9.9" not in text and text.count("\n") > 3


def test_positions(app):
    cam = app.source.world.cam
    app.do({"a": "save_pos", "name": "Púlpito"})
    x = cam.x
    for _ in range(8):
        app.do({"a": "joy", "x": -1})
        time.sleep(0.1)
    app.do({"a": "joy"})
    time.sleep(0.8)
    assert abs(cam.x - x) > 0.02
    app.do({"a": "seguir"})
    app.do({"a": "goto", "i": 0})
    assert app.mode == "manual"
    assert wait(lambda: abs(cam.x - x) < 0.002, 5)


def test_follow_takes_the_highlighted_person(app):
    assert wait(lambda: app._next() is not None)
    marked = app._next().id
    app.do({"a": "seguir"})
    assert app.tracker.target.id == marked


def test_rename_and_reset(app):
    app.do({"a": "save_pos", "name": "A"})
    n = len(app.ptz.saved)
    app.do({"a": "rename_pos", "i": 0, "name": " Púlpito "})
    assert app.state()["positions"] == ["Púlpito"] and len(app.ptz.saved) == n
    app.do({"a": "params", "v": {"speed": 1.1, "offset_x": 0.2}})
    app.do({"a": "padrao"})
    s = app.state()
    assert s["params"]["offset_x"] == 0 and s["params"]["speed"] == 0.26 and s["style"] == "natural"


def test_web_security(app):
    code, body = app.req("GET", "/api/state")
    assert code == 200 and b'"password"' not in body
    assert app.req("GET", "/api/state", headers={"Host": "site-mau.com"})[0] == 403
    go = {"a": "seguir"}
    assert app.req("POST", "/api/do", go, {"Origin": "http://site-mau.com"})[0] == 403
    assert app.req("POST", "/api/do", go, {"Content-Type": "text/plain"})[0] == 403
    assert app.req("POST", "/api/do", {"a": "nada"})[0] == 400
    assert app.mode == "manual"


def test_config_survives_restart_and_corruption(tmp_path):
    p = tmp_path / "c.json"
    c = Config(p)
    c["camera"]["host"] = "10.0.0.5"
    c["positions"].append({"name": "Púlpito", "token": "1"})
    c.save()
    assert Config(p)["camera"]["host"] == "10.0.0.5" and Config(p)["positions"][0]["name"] == "Púlpito"
    p.write_text("{quebrado")
    assert Config(p)["camera"]["port"] == 2000


def test_password_not_sent_to_another_camera(tmp_path):
    c = Config(tmp_path / "c.json")
    c["camera"].update(host="10.0.0.5", password="segredo")
    e = Engine(c)
    e.do({"a": "camera", "v": {"host": "10.0.0.5", "user": "admin"}})
    assert c["camera"]["password"] == "segredo"
    e.do({"a": "camera", "v": {"host": "10.0.0.9", "user": "admin"}})
    assert c["camera"]["password"] == ""
