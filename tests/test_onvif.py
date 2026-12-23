import time

import pytest

pytest.importorskip("onvif")
from fake_onvif import FakeCamera  # noqa: E402

from ptztrack.onvif_ptz import OnvifPTZ  # noqa: E402


def connect(cam):
    p = OnvifPTZ("127.0.0.1", cam.port, "admin", "x")
    p.connect()
    p.start()
    return p


def test_connect_move_stop_and_positions():
    cam = FakeCamera()
    p = connect(cam)
    assert p.profile_idx == 1 and p.describe(1) == "640x480 H264"
    assert p.stream_uri() == "rtsp://admin:x@127.0.0.1:1/live"
    assert not cam.ops("GetSystemDateAndTime")
    p.set_velocity(0.5, -0.25, 0.1)
    time.sleep(0.35)
    assert cam.ops("ContinuousMove")[0][2] == (0.5, -0.25, 0.1)
    p.stop()
    time.sleep(0.25)
    assert cam.log[-1][1] == "Stop"
    tok = p.save("Púlpito")
    assert p.list_positions() == [(tok, "Púlpito")]
    p.goto(tok)
    time.sleep(0.3)
    assert cam.log[-1][1] == "GotoPreset"       # nada depois dele, senão cancela
    p.close()


def test_stops_alone_if_program_freezes():
    cam = FakeCamera()
    p = connect(cam)
    p.set_velocity(0.4, 0, 0)
    time.sleep(1.4)
    assert cam.log[-1][1] == "Stop"
    p.close()


def test_does_not_flood_camera():
    cam = FakeCamera()
    p = connect(cam)
    n = len(cam.log)
    for i in range(100):
        p.set_velocity(0.3 + 0.2 * (i % 2), 0, 0)
        time.sleep(0.01)
    assert len(cam.log) - n <= 12
    p.close()


def test_camera_without_timeout_support():
    cam = FakeCamera(reject_timeout=True)
    p = connect(cam)
    p.set_velocity(0.4, 0, 0)
    time.sleep(0.4)
    assert not p.timeout_ok and not p.error
    p.close()


def test_wrong_password_message():
    with pytest.raises(RuntimeError, match="senha"):
        OnvifPTZ("127.0.0.1", FakeCamera(bad_password=True).port, "admin", "x").connect()


def test_offline_message():
    with pytest.raises(RuntimeError, match="IP"):
        OnvifPTZ("127.0.0.1", 9, "admin", "x").connect()
