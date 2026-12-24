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
    assert app.ptz._target == (0, 0, 0)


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
    assert s["params"]["offset_x"] == 0 and s["params"]["speed"] == 0.45 and s["style"] == "natural"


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
