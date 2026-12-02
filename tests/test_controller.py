import statistics

from ptztrack.controller import Detection, PTZController
from ptztrack.params import Params
from ptztrack.sim import SimWorld


def det(cx, cy, h, w=0.1):
    return Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def test_deadzone_no_motion():
    c, p = PTZController(seed=1), Params(humanize=0, reaction_ms=0)
    for _ in range(50):
        cmd = c.update(0.05, det(0.5, 0.5, 0.55), p)
    assert cmd.pan == 0 and cmd.tilt == 0


def test_direction_signs():
    c, p = PTZController(seed=1), Params(humanize=0, reaction_ms=0, smoothness=0.1)
    for _ in range(20):
        cmd = c.update(0.05, det(0.85, 0.2, 0.55), p)      # direita e acima
    assert cmd.pan > 0 and cmd.tilt > 0


def test_reaction_delay():
    c, p = PTZController(seed=1), Params(humanize=0, reaction_ms=500, smoothness=0)
    cmd = c.update(0.05, det(0.9, 0.4, 0.55), p)
    for _ in range(5):
        cmd = c.update(0.05, det(0.9, 0.4, 0.55), p)
    assert cmd.pan == 0                                     # ainda reagindo
    for _ in range(15):
        cmd = c.update(0.05, det(0.9, 0.4, 0.55), p)
    assert cmd.pan > 0


def test_zoom_in_when_far_and_not_when_off_center():
    p = Params(humanize=0, reaction_ms=0, smoothness=0.1, closeness=0.7)
    c = PTZController(seed=1)
    for _ in range(40):
        cmd = c.update(0.05, det(0.5, 0.4, 0.2), p)
    assert cmd.zoom > 0
    c = PTZController(seed=1)
    for _ in range(40):
        cmd = c.update(0.05, det(0.85, 0.4, 0.2), p)
    assert cmd.zoom == 0


def test_zoom_out_when_too_close():
    p = Params(humanize=0, reaction_ms=0, smoothness=0.1, closeness=0.4)
    c = PTZController(seed=1)
    for _ in range(40):
        cmd = c.update(0.05, det(0.5, 0.4, 0.9), p)
    assert cmd.zoom < 0


def test_lost_stops_and_reacquires():
    p = Params(humanize=0, reaction_ms=0, smoothness=0.1, reacquire_after_s=1.0)
    c = PTZController(seed=1)
    for _ in range(20):
        c.update(0.05, det(0.9, 0.4, 0.55), p)
    for _ in range(40):
        cmd = c.update(0.05, None, p)
    assert cmd.pan == 0 and cmd.state in ("lost", "idle")


def test_accel_limit():
    p = Params(humanize=0, reaction_ms=0, smoothness=1.0, speed=1.0)
    c = PTZController(seed=1)
    cmd = c.update(0.05, det(0.95, 0.4, 0.55), p)
    for _ in range(3):
        cmd = c.update(0.05, det(0.95, 0.4, 0.55), p)
    assert abs(cmd.pan) < 0.3                               # arranca devagar


def run_sim(p: Params, secs=60, dt=0.05, seed=3):
    w, c = SimWorld(seed=seed), PTZController(seed=seed)
    errs, vis, hs, jerk, last = [], [], [], [], 0.0
    for i in range(int(secs / dt)):
        w.step(dt)
        d = w.detect()
        cmd = c.update(dt, d[0] if d else None, p, w.zoom_pos)
        w.set_velocity(cmd.pan, cmd.tilt, cmd.zoom)
        if w.t > 15:
            t = w.truth()
            errs.append(abs(t.cx - 0.5))
            vis.append(w.visible_fraction())
            hs.append(t.h)
            jerk.append(abs(cmd.pan - last))
        last = cmd.pan
    return errs, vis, hs, jerk


def test_sim_keeps_person_in_frame():
    errs, vis, hs, _ = run_sim(Params())
    assert statistics.mean(v > 0.9 for v in vis) > 0.9
    assert statistics.median(errs) < 0.15
    assert abs(statistics.median(hs) - 0.55) < 0.2


def test_smoothness_reduces_jerk():
    _, _, _, j_low = run_sim(Params(smoothness=0.05))
    _, _, _, j_high = run_sim(Params(smoothness=0.9))
    assert statistics.mean(j_high) < statistics.mean(j_low)
