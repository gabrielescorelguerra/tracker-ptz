"""Câmera virtual com atraso, inércia e defeitos; mede o que importa numa transmissão."""
import numpy as np
import pytest

from ptztrack.controller import STYLES, Autopilot, CameraModel, Params, set_params
from ptztrack.sim import StageWorld
from ptztrack.vision import EgoMotion, SceneTracker


def follow(style="natural", secs=45, seed=0, framing=0.8, people=3, before=None, **cam):
    w = StageWorld(people=people, seed=seed, **cam)
    m, tr, ego, p = CameraModel(), SceneTracker(), EgoMotion(), Params()
    a = Autopilot(m, seed)
    set_params(p, STYLES[style])
    p.framing = framing
    dt, t, last = 1 / 12, 0.0, (0, 0, 0)
    r = dict(seen=[], err=[], size=[], zoom_turns=0, flips=0, states=set())
    zdir = 0
    for i in range(int(secs / dt)):
        for _ in range(4):
            w.step(dt / 4)
        t += dt
        if before:
            before(w, t)
        det, img = w.detect(), w.frame()
        sh = ego.update(img, det)
        tr.update(det, sh, t, img)
        m.observe(t, dt, sh)
        if m.flipped[0]:
            w.cam.inv *= -1
            m.unflip(0)
            r["flips"] += 1
        x, y, h = w.target_view()
        if tr.target is None and i > 5:
            tr.select_at(x, y + 0.3 * h)
        o = a.step(t, dt, tr.target, p, tr.zoomed)
        u = (o.pan, o.tilt, o.zoom)
        if u != last:
            w.cam.command(u)
            m.sent(t, u)
            last = u
        r["states"].add(o.state)
        if t > 12:
            r["seen"].append(0 < x < 1 and -0.05 < y < 0.8)
            r["err"].append(abs(x - 0.5))
            r["size"].append(h)
            z = (o.zoom > 0.02) - (o.zoom < -0.02)
            r["zoom_turns"] += bool(z and zdir and z != zdir)
            zdir = z or zdir
    r["model"], r["world"], r["tracker"] = m, w, tr
    return r


@pytest.mark.parametrize("cam", [
    dict(), dict(lag=0.7), dict(gain=(2.2, 2, 1)), dict(gain=(0.3, 0.3, 0.2)),
    dict(min_speed=0.12), dict(speed=0.09)], ids=["normal", "atrasada", "rapida", "lenta", "travada", "ele-corre"])
@pytest.mark.parametrize("style", list(STYLES))
def test_keeps_minister_framed(cam, style):
    r = follow(style, **cam)
    assert np.mean(r["seen"]) > 0.99
    assert np.median(r["err"]) < 0.09           # perto do centro
    assert r["zoom_turns"] <= 1                 # zoom não fica indo e voltando
    assert 0.6 < np.median(r["size"]) < 1.05


def test_learns_delay():
    assert 0.55 < follow(lag=0.6)["model"].lag < 0.85


def test_finds_inverted_axis_and_only_then():
    assert follow(invert_pan=True)["flips"] == 1
    assert follow()["flips"] == 0


def test_lost_waits_then_opens_and_finds_again():
    zoom = {}

    def hide(w, t):
        w.people[0].hidden = 18 < t < 32
        zoom[round(t, 1)] = w.cam.mag

    r = follow(framing=1.45, people=2, secs=50, before=hide)
    at = lambda t: zoom[min(zoom, key=lambda k: abs(k - t))]
    assert abs(at(22) / at(18.5) - 1) < 0.12    # espera parada
    assert at(31) < 0.6 * at(22)                # depois abre
    assert {"perdido", "abrindo", "procurando"} <= r["states"]
    assert r["tracker"].lost_for() < 1
    x = r["world"].target_view()[0]
    assert abs(r["tracker"].target.x - x) < 0.08     # é ele, não o outro


def test_never_adopts_the_other_person():
    def leave(w, t):
        w.people[0].hidden = t > 15

    r = follow(people=3, before=leave, secs=40)
    assert r["tracker"].lost_for() > 20


def test_picks_minister_behind_pulpit():
    """O púlpito esconde as pernas: a caixa dele fica menor, mas ele continua sendo o principal."""
    from ptztrack.vision import Person, Shift
    tr = SceneTracker()
    for i in range(8):
        him = Person(0.45, 0.3, 0.55, 0.55, 0.9)
        him.ax, him.eye_y, him.body_h = 0.5, 0.33, 0.5
        other = Person(0.7, 0.32, 0.8, 0.8, 0.9)
        other.ax, other.eye_y, other.body_h = 0.75, 0.35, 0.48
        tr.update([him, other], Shift(), i / 12)
    assert abs(tr.main().x - 0.5) < 0.05
