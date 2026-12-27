"""Visão: detecção com pose, movimento da câmera medido pelo fundo e rastreio do alvo.

Tudo em coordenadas normalizadas do quadro (0..1 em cada eixo).

Ideia central: a câmera se mexe o tempo todo, então "onde a pessoa estava no quadro"
não diz quase nada. `EgoMotion` mede quanto o FUNDO andou entre dois quadros; com isso
as pessoas são rastreadas em relação ao cenário, e o controlador aprende como a câmera
de verdade responde aos comandos.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("ptz.vision")


# ------------------------------------------------------------------ pessoa

@dataclass
class Person:
    """Uma detecção. `eye_*`/`body_h` vêm da pose quando ela é confiável."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0
    kpts: Optional[np.ndarray] = None       # 17x3 (x, y, conf) COCO
    ax: float = 0.0                         # âncora horizontal (cabeça + tronco)
    eye_y: float = 0.0                      # altura dos olhos
    body_h: Optional[float] = None          # altura estimada do corpo INTEIRO (pode ser > 1)
    hist: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        w, h = self.x2 - self.x1, self.y2 - self.y1
        self.ax = (self.x1 + self.x2) / 2
        self.eye_y = self.y1 + 0.07 * h
        # caixa encostada embaixo = corpo cortado: a altura dela não diz o tamanho da pessoa
        self.body_h = h if self.y2 < 0.97 and self.y1 > 0.01 else None
        if self.kpts is not None:
            self._from_pose(w, h)

    def _from_pose(self, w: float, h: float) -> None:
        k = self.kpts
        ok = k[:, 2] > 0.5
        mean = lambda idx, c: float(np.mean([k[i, c] for i in idx if ok[i]]))
        head = [i for i in range(5) if ok[i]]
        sh, hip, ank = [5, 6], [11, 12], [15, 16]
        has_sh, has_hip = ok[5] and ok[6], ok[11] and ok[12]
        if head:
            self.eye_y = mean(head, 1)
        elif has_sh:
            self.eye_y = max(self.y1, mean(sh, 1) - 0.11 * h)
        xs = []                             # braço aberto alarga a caixa, mas não mexe nisto
        if head:
            xs.append((mean(head, 0), 0.35))
        if has_sh:
            xs.append((mean(sh, 0), 0.4))
        if has_hip:
            xs.append((mean(hip, 0), 0.25))
        if xs:
            self.ax = sum(x * p for x, p in xs) / sum(p for _, p in xs)
        # Tamanho pelo corpo, não pela caixa: não muda quando o púlpito esconde as pernas
        # nem quando ele levanta os braços.
        est = []
        if has_sh and has_hip:
            est.append((mean(hip, 1) - mean(sh, 1)) / 0.295)
        if head and any(ok[i] for i in ank):
            est.append((mean(ank, 1) - mean(head, 1)) / 0.89)
        if not est and head and has_sh:
            est.append((mean(sh, 1) - mean(head, 1)) / 0.125)
        est = [e for e in est if e > 0.03]
        self.body_h = float(np.mean(est)) if est else None

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1


def clothes(frame, p: Person) -> Optional[np.ndarray]:
    """Assinatura de cor do peito/barriga e da cabeça (HSV).

    As regiões são medidas pelo CORPO (olhos + altura estimada), não pela caixa: assim a
    assinatura é a mesma com as pernas atrás do púlpito ou com os braços abertos.
    """
    fh, fw = frame.shape[:2]
    H = p.body_h or p.h
    half = 0.085 * H * fh / fw              # meia largura do tronco
    out = []
    for (a, b, k, weight) in ((-0.07, 0.05, 0.6, 0.2), (0.13, 0.36, 1.0, 0.8)):
        x1, x2 = int((p.ax - k * half) * fw), int((p.ax + k * half) * fw)
        y1, y2 = int((p.eye_y + a * H) * fh), int((p.eye_y + b * H) * fh)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
        if x2 - x1 < 3 or y2 - y1 < 3:
            return None
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        # tom só vale onde há cor; roupa preta/branca/cinza é descrita pelo brilho
        color = cv2.calcHist([hsv], [0], (hsv[..., 1] > 60).astype(np.uint8), [12], [0, 180]).ravel()
        light = cv2.calcHist([hsv], [2], None, [10], [0, 256]).ravel()
        light = np.convolve(light, (0.2, 0.6, 0.2), "same")     # tolera mudança de luz
        n = (y2 - y1) * (x2 - x1)
        v = np.concatenate([color, light]) / (2.0 * n)
        v = np.append(v, max(0.0, 1.0 - v.sum()))
        out.append(v * weight)
    return np.concatenate(out).astype(np.float32)


def clothes_dist(a, b) -> float:
    """0 = igual, 1 = nada a ver (Hellinger). `a` pode ser uma lista de amostras."""
    if a is None or b is None or (isinstance(a, list) and not a):
        return 0.35
    if isinstance(a, list):
        return min(clothes_dist(x, b) for x in a)
    return math.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(a * b)))))


class PoseDetector:
    def __init__(self, model: str = "yolo11n-pose.pt", imgsz: int = 640, conf: float = 0.35,
                 device: Optional[str] = None) -> None:
        import torch
        from ultralytics import YOLO
        if not device:
            device = "cuda:0" if torch.cuda.is_available() else (
                "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        if device != "cpu":
            try:                        # placa muito antiga aparece como disponível mas não calcula
                (torch.zeros(8, device=device) + 1).sum().item()
            except Exception as e:
                log.warning("A placa de vídeo não serve para a detecção (%s); usando o processador", e)
                device = "cpu"
        if device == "cpu":
            # deixa processador livre para o OBS
            torch.set_num_threads(max(1, min(4, torch.get_num_threads() // 2)))
        self.device = device
        self.device_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else device.upper()
        self.model = YOLO(model)
        self.imgsz, self.conf = imgsz, conf

    def detect(self, frame) -> list[Person]:
        r = self.model.predict(frame, classes=[0], imgsz=self.imgsz, conf=self.conf, iou=0.6,
                               device=self.device, verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return []
        boxes = r.boxes.xyxyn.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        kp = r.keypoints.data.cpu().numpy().copy() if r.keypoints is not None else None
        h, w = frame.shape[:2]
        out = []
        for i, (b, c) in enumerate(zip(boxes, confs)):
            k = None
            if kp is not None and kp.shape[1] == 17:
                k = kp[i]
                k[:, 0] /= w
                k[:, 1] /= h
            out.append(Person(*map(float, b), float(c), k))
        return out


# ------------------------------------------------------------------ movimento da câmera

@dataclass
class Shift:
    """Como o fundo andou de um quadro para o outro: p' = 0.5 + s*(p-0.5) + (dx, dy)."""
    dx: float = 0.0
    dy: float = 0.0
    s: float = 1.0
    ok: bool = False

    def pt(self, x: float, y: float) -> tuple[float, float]:
        return 0.5 + self.s * (x - 0.5) + self.dx, 0.5 + self.s * (y - 0.5) + self.dy


class EgoMotion:
    def __init__(self, width: int = 320) -> None:
        self.width = width
        self.prev = None
        self.prev_boxes: list = []

    def reset(self) -> None:
        self.prev = None

    def update(self, frame, boxes: list[Person], idle: bool = False, zoom_idle: bool = False,
               expect: Optional[Shift] = None) -> Shift:
        """idle: nada foi pedido à câmera há tempo suficiente, então ela está parada.
        expect: movimento previsto pelos comandos; desempata quando há telão ou plateia mexendo."""
        sh = self._measure(frame, boxes, Shift() if idle else expect)
        w = self.width
        small = abs(sh.dx) * w < 1.0 and abs(sh.dy) * w < 1.0 and abs(sh.s - 1) < 0.006
        if idle and (small or not sh.ok):
            return Shift(0.0, 0.0, 1.0, True)
        if sh.ok and zoom_idle and abs(sh.s - 1) < 0.01:
            sh.s = 1.0                              # sem isto o ruído se acumula durante o culto
        return sh

    def _measure(self, frame, boxes, expect) -> Shift:
        h0, w0 = frame.shape[:2]
        w, h = self.width, max(16, int(round(self.width * h0 / w0)))
        gray = cv2.cvtColor(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        prev, prev_boxes = self.prev, self.prev_boxes
        self.prev, self.prev_boxes = gray, boxes
        if prev is None or prev.shape != gray.shape:
            return Shift()
        mask = np.full(gray.shape, 255, np.uint8)
        for b in prev_boxes:                # pessoas se mexem sozinhas: não são fundo
            mx, my = 0.15 * b.w, 0.04 * b.h
            cv2.rectangle(mask, (int((b.x1 - mx) * w), int((b.y1 - my) * h)),
                          (int((b.x2 + mx) * w), int((b.y2 + my) * h)), 0, -1)
        # pontos espalhados pela imagem: senão um telão brilhante fica com todos
        eig = cv2.cornerMinEigenVal(cv2.GaussianBlur(prev, (3, 3), 0), 5)
        eig[mask == 0] = 0
        eig[(eig < cv2.dilate(eig, np.ones((7, 7)))) | (eig < 1.5e-4)] = 0
        eig[:6], eig[-6:], eig[:, :6], eig[:, -6:] = 0, 0, 0, 0
        pts = []
        ch, cw = h // 4 + 1, w // 6 + 1
        for y in range(0, h, ch):
            for x in range(0, w, cw):
                c = eig[y:y + ch, x:x + cw]
                k = np.argpartition(c.ravel(), -9)[-9:] if c.size > 9 else np.arange(c.size)
                k = k[c.ravel()[k] > 0]
                pts += [(x + i % c.shape[1], y + i // c.shape[1]) for i in k]
        if len(pts) < 8:
            return Shift()
        pts = np.float32(pts).reshape(-1, 1, 2)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(17, 17), maxLevel=4)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, winSize=(17, 17), maxLevel=4)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.abs(back - pts).reshape(-1, 2).max(1) < 0.8)
        a, b = pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]
        n = len(a)
        found = []
        for _ in range(3):                  # até 3 movimentos diferentes na mesma imagem
            if len(a) < 8:
                break
            m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.0)
            if m is None:
                break
            inl = inl.ravel() == 1
            s = math.hypot(m[0, 0], m[1, 0])
            c = m @ np.array([w / 2, h / 2, 1.0])
            if inl.sum() >= 8 and 0.7 < s < 1.4 and abs(m[1, 0]) < 0.05:
                found.append((inl.sum() / n, Shift(float(c[0] / w - 0.5), float(c[1] / h - 0.5), s, True)))
            a, b = a[~inl], b[~inl]
        if not found or found[0][0] < 0.35 and len(found) < 2:
            return Shift()
        share, best = found[0]
        if expect is not None:
            far = lambda q: math.hypot(q.dx - expect.dx, q.dy - expect.dy) * w + abs(q.s - expect.s) * w / 2
            for sh2, q in found[1:]:
                if sh2 > max(0.15, 0.3 * share) and far(q) + 0.5 < 0.6 * far(best):
                    share, best = sh2, q
        return best


# ------------------------------------------------------------------ rastreio

@dataclass
class Track:
    id: int
    p: Person
    born: float
    seen: float
    vx: float = 0.0                 # velocidade em relação ao CENÁRIO (quadros/s)
    vy: float = 0.0
    x: float = 0.0                  # âncora filtrada
    y: float = 0.0                  # olhos, filtrado
    size: Optional[float] = None    # altura do corpo, filtrada devagar
    hist: list = field(default_factory=list)    # amostras de roupa (luz/ângulos diferentes)
    odd: int = 0                    # quadros seguidos sem parecer a mesma pessoa
    hits: int = 1
    recent_sizes: list = field(default_factory=list)
    ref: Optional[list] = None      # [altura do corpo, altura dos olhos] de quando estava sem ninguém encostado


class SceneTracker:
    """Rastreia todos no quadro (para não confundir quem se cruza) e guarda o alvo.

    Regras contra troca de pessoa:
      * quem já aparecia AO MESMO TEMPO que o alvo nunca pode virar o alvo;
      * ao reencontrar, exige roupa parecida e posição plausível no cenário;
      * o alvo só muda quando o operador escolhe outro.
    """
    KEEP = 1.5              # s que uma faixa comum sobrevive sem ser vista

    def __init__(self) -> None:
        self.tracks: list[Track] = []
        self.next_id = 1
        self.target: Optional[Track] = None
        self.not_target: set[int] = set()
        self.zoomed = 1.0           # quanto o cenário mudou de escala desde que perdeu

    # ---- alvo
    def clear(self) -> None:
        self.target = None
        self.not_target.clear()

    def select_at(self, x: float, y: float) -> bool:
        hit = [t for t in self.visible() if t.p.x1 <= x <= t.p.x2 and t.p.y1 <= y <= t.p.y2]
        if not hit:
            return False
        self._set(min(hit, key=lambda t: abs(t.p.ax - x) + 0.3 * abs(t.p.eye_y - y)))
        return True

    def main(self) -> Optional[Track]:
        """Quem parece ser o ministro: grande, em pé e perto do centro."""
        c = [t for t in self.visible() if t.hits >= 6 and t.p.conf > 0.5 and t.size]
        return max(c, key=lambda t: t.size * (1.15 - min(1.0, 1.6 * abs(t.p.ax - 0.5))) * t.p.conf, default=None)

    def select_main(self) -> bool:
        t = self.main()
        if t is not None:
            self._set(t)
        return t is not None

    def _set(self, t: Track) -> None:
        self.target = t
        self.not_target = {o.id for o in self.visible() if o.id != t.id}

    def visible(self) -> list[Track]:
        return [t for t in self.tracks if t.seen == self.now]

    now = -1.0
    prev_now = -1.0

    def lost_for(self) -> float:
        return self.now - self.target.seen if self.target else 0.0

    # ---- atualização por quadro
    def update(self, people: list[Person], shift: Shift, now: float, frame=None) -> Optional[Track]:
        dt = max(1e-3, min(0.5, now - self.now)) if self.now >= 0 else 0.05
        self.prev_now, self.now = self.now, now
        if frame is not None:
            for p in people:
                p.hist = clothes(frame, p)
        for t in self.tracks + ([self.target] if self.target and self.target not in self.tracks else []):
            self._predict(t, shift, dt)

        pairs = []
        for t in self.tracks:
            for j, p in enumerate(people):
                c = self._cost(t, p)
                if (c is not None and t is self.target and now - t.seen > 0.25 and t.hist
                        and clothes_dist(t.hist, p.hist) > 0.45):
                    c = None        # sumiu atrás de alguém: não adota quem ficou na frente
                if c is not None:
                    # quando dois viram uma caixa só, ela é de quem já estava à vista (o da
                    # frente); na dúvida, do alvo
                    c += 0.45 if t.seen < self.prev_now else 0.0
                    c -= 0.30 if t is self.target else 0.0
                    pairs.append((c, t.id, j))
        used_t, used_p = set(), set()
        byid = {t.id: t for t in self.tracks}
        for c, tid, j in sorted(pairs):
            if tid in used_t or j in used_p:
                continue
            used_t.add(tid); used_p.add(j)
            q = people[j]
            crowded = any(o is not q and min(o.x2, q.x2) > max(o.x1, q.x1) for o in people)
            self._correct(byid[tid], q, dt, crowded)

        for j, p in enumerate(people):
            if j in used_p:
                continue
            t = Track(self.next_id, p, now, now, x=p.ax, y=p.eye_y, size=p.body_h,
                      hist=[p.hist] if p.hist is not None else [])
            self.next_id += 1
            self.tracks.append(t)
        self.tracks = [t for t in self.tracks if now - t.seen <= self.KEEP]

        if self.target is not None:
            if self.target.seen == now:
                self._check_swap()
                # quem está em cena junto com ele não é ele
                # (menos caixa dupla em cima dele mesmo, que o detector às vezes gera)
                me = self.target.p
                self.not_target |= {t.id for t in self.visible() if t.id != self.target.id and t.hits >= 3
                                    and abs(t.p.cx - me.cx) > 0.35 * me.w}
                self.zoomed = 1.0
            else:
                self.zoomed *= shift.s if shift.ok else 1.0
                self._reacquire(now)
        return self.target

    def _check_swap(self) -> None:
        """Num cruzamento a faixa pode pular para o vizinho: a roupa denuncia."""
        T = self.target
        if T.odd < 6:
            return
        mine = clothes_dist(T.hist, T.p.hist)
        for t in self.visible():
            if t.id != T.id and mine - clothes_dist(T.hist, t.p.hist) > 0.25:
                log.info("Troca de pessoa detectada pela roupa; corrigindo")
                t.hist, T.hist = T.hist, t.hist
                T.odd = t.odd = 0
                self.not_target.discard(t.id)
                self.target = t
                return

    def _predict(self, t: Track, sh: Shift, dt: float) -> None:
        fade = 1.0 if self.now - t.seen < 0.4 else 0.0      # sumido: não inventa trajetória longa
        mx, my = t.vx * dt * fade, t.vy * dt * fade
        p = t.p
        p.x1, p.y1 = sh.pt(p.x1, p.y1)
        p.x2, p.y2 = sh.pt(p.x2, p.y2)
        p.x1 += mx; p.x2 += mx; p.y1 += my; p.y2 += my
        t.x, t.y = sh.pt(t.x, t.y)
        t.x += mx; t.y += my
        if t.ref:
            t.ref = [t.ref[0] * sh.s, sh.pt(0.5, t.ref[1])[1]]
        if t.size:
            t.size *= sh.s
            t.recent_sizes = [v * sh.s for v in t.recent_sizes]

    @staticmethod
    def _cost(t: Track, p: Person) -> Optional[float]:
        a = t.p
        ix = max(0.0, min(a.x2, p.x2) - max(a.x1, p.x1))
        iy = max(0.0, min(a.y2, p.y2) - max(a.y1, p.y1))
        inter = ix * iy
        iou = inter / max(1e-9, a.w * a.h + p.w * p.h - inter)
        # distância medida em larguras de corpo; a cabeça manda (a caixa muda com gestos)
        size = max(0.02, 0.5 * (min(a.w, a.h) + min(p.w, p.h)))
        dist = math.hypot(t.x - p.ax, 0.7 * (t.y - p.eye_y)) / size
        if dist > 1.6 and iou < 0.15:
            return None
        look = clothes_dist(t.hist, p.hist)
        if look > 0.6 and dist > 0.35:
            return None
        # roupa igual não basta: quem está em outra profundidade do palco tem outro tamanho na
        # imagem e os olhos em outra altura
        body = 0.0
        if t.ref and p.body_h:
            body = max(0.0, abs(math.log(p.body_h / t.ref[0])) - 0.04) + 1.5 * max(0.0, abs(p.eye_y - t.ref[1]) / t.ref[0] - 0.03)
        return 0.8 * min(dist, 2.0) + 0.6 * (1 - iou) + 1.6 * look + 2.5 * min(0.35, body)

    def _correct(self, t: Track, p: Person, dt: float, crowded: bool = False) -> None:
        gap = self.now - t.seen
        if gap > 0.6:
            t.x, t.y, t.vx, t.vy = p.ax, p.eye_y, 0.0, 0.0
        else:
            ex, ey = p.ax - t.x, p.eye_y - t.y
            a = 1 - math.exp(-dt / 0.10)
            b = 1 - math.exp(-dt / 0.45)
            t.x += a * ex
            t.y += a * ey
            # ex já é o que sobrou depois de descontar câmera e velocidade prevista
            lim = 1.5
            t.vx = max(-lim, min(lim, t.vx + a * b * ex / dt))
            t.vy = max(-lim, min(lim, t.vy + a * b * ey / dt))
        if p.body_h:
            t.recent_sizes = (t.recent_sizes + [p.body_h])[-15:]
            med = float(np.median(t.recent_sizes))
            t.size = med if not t.size else t.size + (1 - math.exp(-dt / 0.5)) * (med - t.size)
        if p.body_h and not crowded:
            k = 1 - math.exp(-dt / 1.2)
            t.ref = [t.ref[0] + k * (p.body_h - t.ref[0]), t.ref[1] + k * (p.eye_y - t.ref[1])] if t.ref \
                else [p.body_h, p.eye_y]
        if p.hist is not None:
            d = clothes_dist(t.hist, p.hist)
            t.odd = t.odd + 1 if d > 0.5 else 0
            # só aprende sem ninguém encostado, senão mistura a roupa dos dois
            if not crowded and (not t.hist or 0.16 < d < 0.42 and t.hits % 5 == 0):
                t.hist = t.hist[:1] + (t.hist[1:] + [p.hist])[-5:]  # a 1ª amostra fica para sempre
        # guarda uma cópia: as coordenadas do Track são movidas a cada quadro
        t.p = Person(p.x1, p.y1, p.x2, p.y2, p.conf, p.kpts, hist=p.hist)
        t.seen = self.now
        t.hits += 1

    def _reacquire(self, now: float) -> None:
        old = self.target
        gone = now - old.seen
        # Tolerâncias crescem com o tempo: ele pode ter andado, e a luz pode ter mudado.
        look_max = 0.34 + 0.16 * min(1.0, gone / 12.0)
        reach = 0.18 + 0.30 * gone if gone < 4 else 9.0
        best, score, second = None, 1e9, 1e9
        for t in self.visible():
            if (t.id in self.not_target and gone < 15) or t.id == old.id or t.hits < 3:
                continue
            if old.hist and t.p.hist is None:
                continue                # na borda, sem dar para ver a roupa: não arrisca
            look = clothes_dist(old.hist, t.p.hist)
            dist = math.hypot(t.x - old.x, 0.6 * (t.y - old.y))
            if look > look_max or dist > reach:
                continue
            if gone < 4 and old.size and t.size and not 0.55 < t.size / old.size < 1.8:
                continue
            s = look * 2 + min(dist, 1.0)
            if s < score:
                best, score, second = t, s, score
            else:
                second = min(second, s)
        if best is not None and second - score < 0.08:
            return              # dois parecidos: melhor esperar do que seguir a pessoa errada
        if best is not None:
            log.info("Alvo reencontrado após %.1fs", gone)
            best.hist = old.hist or best.hist
            best.size = best.size or old.size
            self.target = best
