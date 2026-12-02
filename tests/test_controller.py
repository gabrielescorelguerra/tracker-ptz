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


def test_head_focus_when_close():
    # pessoa grande (zoom alto): cabeça (topo da caixa) deve ir para head_y
    def settle(h, hf):
        p = Params(humanize=0, reaction_ms=0, smoothness=0, head_focus=hf, head_y=0.30,
                   frame_y=0.40, zoom_enabled=False, deadzone=0.0)
        c = PTZController(seed=1)
        for _ in range(5):
            cmd = c.update(0.05, det(0.5, 0.3 + h / 2 - 0.0, h), p)
        return cmd.err_y
    # mesma caixa: com foco na cabeça o erro vertical muda de forma coerente com o topo
    top_y = 0.3
    e_head = settle(0.9, 1.0)       # mira = topo + 0.08*0.9 = 0.372 ; alvo 0.30
    e_chest = settle(0.9, 0.0)      # mira = topo + 0.25*0.9 = 0.525 ; alvo 0.40
    assert abs(e_head - (top_y + 0.08 * 0.9 - 0.30)) < 1e-6
    assert abs(e_chest - (top_y + 0.25 * 0.9 - 0.40)) < 1e-6


def test_no_head_switch_when_far():
    p = Params(humanize=0, reaction_ms=0, smoothness=0, head_focus=1.0, zoom_enabled=False)
    c = PTZController(seed=1)
    for _ in range(5):
        cmd = c.update(0.05, det(0.5, 0.5, 0.2), p)
    assert abs(cmd.err_y - ((0.5 - 0.1 + 0.25 * 0.2) - p.frame_y)) < 1e-6


def test_prediction_keeps_panning_after_fast_exit():
    p = Params(humanize=0, reaction_ms=0, smoothness=0.2, predict_s=1.0, tremor=0)
    c = PTZController(seed=1)
    x = 0.5
    for _ in range(20):                     # correndo para a direita, rápido
        x += 0.02
        cmd = c.update(0.05, det(min(x, 0.95), 0.4, 0.5), p)
    for _ in range(10):                     # sumiu
        cmd = c.update(0.05, None, p)
    assert cmd.state == "predicting" and cmd.pan > 0.2
    for _ in range(30):                     # passou do tempo de previsão: para
        cmd = c.update(0.05, None, p)
    assert cmd.pan == 0


def test_no_prediction_when_disabled():
    p = Params(humanize=0, reaction_ms=0, smoothness=0.2, predict_s=0.0, tremor=0)
    c = PTZController(seed=1)
    x = 0.5
    for _ in range(20):
        x += 0.02
        c.update(0.05, det(min(x, 0.95), 0.4, 0.5), p)
    for _ in range(10):
        cmd = c.update(0.05, None, p)
    assert cmd.state == "lost" and cmd.pan < 0.2


def test_humanize_varies_reaction():
    # reação deve variar entre movimentos com humanize alto, e ser fixa com 0
    def reactions(hz):
        p = Params(humanize=hz, reaction_ms=400, smoothness=0, tremor=0, zoom_enabled=False,
                   deadzone=0.05)
        c = PTZController(seed=7)
        out = []
        for _ in range(12):
            for _ in range(40):              # parado no centro: desengata
                c.update(0.02, det(0.5, 0.45, 0.5), p)
            n = 0
            while c.update(0.02, det(0.8, 0.45, 0.5), p).pan == 0 and n < 500:
                n += 1
            out.append(n)
        return out
    fixed, human = reactions(0.0), reactions(1.0)
    assert len(set(fixed)) <= 2
    assert max(human) - min(human) >= 10


def test_tremor_makes_micro_corrections_only_when_enabled():
    def moves(tr):
        p = Params(humanize=0, reaction_ms=0, smoothness=0.3, tremor=tr, zoom_enabled=False,
                   head_focus=0)
        c = PTZController(seed=3)
        # pessoa parada dentro da zona morta (mira do peito exatamente em frame_y)
        return sum(c.update(0.05, det(0.51, 0.525, 0.5), p).pan != 0 for _ in range(600))
    assert moves(0.0) == 0
    assert moves(1.0) > 0


def test_sim_fast_person_prediction_helps():
    def visible(predict):
        r = []
        for seed in range(4):
            w, c = SimWorld(seed=seed, walk_speed=3.5), PTZController(seed=seed)
            p = Params(predict_s=predict, zoom_enabled=False, humanize=0, speed=0.9)
            for _ in range(int(60 / 0.05)):
                w.step(0.05)
                d = w.detect()
                cmd = c.update(0.05, d[0] if d else None, p, w.zoom_pos)
                w.set_velocity(cmd.pan, cmd.tilt, cmd.zoom)
                r.append(w.visible_fraction() > 0.4)
        return statistics.mean(r)
    assert visible(1.5) >= visible(0.0)
