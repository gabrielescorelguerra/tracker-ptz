"""Detecção de pessoas (YOLO + BoT-SORT) e escolha/travamento do alvo.

Para não trocar de pessoa:
  * BoT-SORT com compensação de movimento da câmera (GMC) e buffer longo, porque a
    PTZ se mexe o tempo todo e isso quebra os IDs do rastreador comum;
  * "assinatura" de cor da roupa (histograma HSV do tronco) do alvo: ao perder o ID,
    só aceita de volta alguém parecido, de tamanho compatível e perto da posição prevista;
  * mesmo com o ID batendo, se a roupa não confere por vários frames, desconfia
    (o rastreador trocou as pessoas num cruzamento);
  * só troca para outra pessoa depois de `switch_after_s` sem o alvo — e nunca
    sozinho se o alvo foi escolhido com clique.
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from typing import Optional

from .controller import Detection

log = logging.getLogger("ptz.detector")


def _tracker_cfg() -> str:
    """BoT-SORT da versão instalada do ultralytics, ajustado para câmera em movimento."""
    try:
        import yaml
        import ultralytics
        base = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", "botsort.yaml")
        with open(base, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg.update(track_buffer=90,             # ~3-4 s guardando a pessoa sumida
                   gmc_method="sparseOptFlow",  # compensa o pan/tilt/zoom da câmera
                   match_thresh=0.85)
        path = os.path.join(tempfile.gettempdir(), "ptztrack_botsort.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)
        return path
    except Exception as e:
        log.warning("Usando bytetrack padrão (%s)", e)
        return "bytetrack.yaml"


class YoloPersonDetector:
    def __init__(self, model: str = "yolo11n.pt", imgsz: int = 640, conf: float = 0.35,
                 device: Optional[str] = None) -> None:
        from ultralytics import YOLO
        self.model = YOLO(model)
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.tracker = _tracker_cfg()
        log.info("Rastreador: %s", self.tracker)

    def detect(self, frame) -> list[Detection]:
        r = self.model.track(frame, classes=[0], persist=True, tracker=self.tracker,
                             imgsz=self.imgsz, conf=self.conf, device=self.device,
                             verbose=False)[0]
        out = []
        if r.boxes is None:
            return out
        xyxyn = r.boxes.xyxyn.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(xyxyn)
        for b, c, i in zip(xyxyn, confs, ids):
            out.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c),
                                 None if i is None else int(i)))
        return out


class HogPersonDetector:
    """Fallback sem dependências pesadas (menos preciso, sem IDs)."""

    def __init__(self) -> None:
        import cv2
        self.cv2 = cv2
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame) -> list[Detection]:
        cv2 = self.cv2
        h0, w0 = frame.shape[:2]
        scale = 640 / w0
        small = cv2.resize(frame, (640, int(h0 * scale)))
        rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), scale=1.05)
        hs, ws = small.shape[:2]
        return [Detection(x / ws, y / hs, (x + w) / ws, (y + h) / hs, float(c))
                for (x, y, w, h), c in zip(rects, weights)]


def make_detector(kind: str = "yolo", **kw):
    if kind == "yolo":
        try:
            return YoloPersonDetector(**kw)
        except ImportError:
            log.warning("ultralytics não instalado — usando HOG (pip install ultralytics)")
    return HogPersonDetector()


def appearance(frame, d: Detection):
    """Histograma HSV do tronco (onde a roupa é mais estável). None se não der."""
    if frame is None:
        return None
    import cv2
    h, w = frame.shape[:2]
    bw, bh = d.x2 - d.x1, d.y2 - d.y1
    x1, x2 = int((d.x1 + 0.2 * bw) * w), int((d.x2 - 0.2 * bw) * w)
    y1, y2 = int((d.y1 + 0.18 * bh) * h), int((d.y1 + 0.55 * bh) * h)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    return hist


def appearance_dist(a, b) -> float:
    """0 = idêntico, 1 = nada a ver. 0.5 se não dá pra comparar."""
    if a is None or b is None:
        return 0.5
    import cv2
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


class TargetSelector:
    """Escolhe uma pessoa e se mantém nela."""

    APP_OK = 0.45        # distância de aparência aceitável pra "é a mesma pessoa"
    APP_BAD = 0.65       # acima disso, com ID batendo, é suspeito

    def __init__(self, switch_after_s: float = 6.0) -> None:
        self.switch_after_s = switch_after_s
        self.locked_id: Optional[int] = None
        self.last: Optional[Detection] = None
        self.last_seen = 0.0
        self.vel = (0.0, 0.0)           # velocidade no quadro (para prever onde reaparece)
        self.hist = None                # assinatura de roupa do alvo
        self.manual = False             # escolhido por clique: nunca troca sozinho
        self.auto = True
        self.suspect = 0                # frames seguidos com ID batendo e roupa não
        self.click: Optional[tuple[float, float]] = None
        self.status = "procurando"

    # compat
    @property
    def lock_lost_s(self) -> float:
        return self.switch_after_s

    def request_click(self, x: float, y: float) -> None:
        self.click = (x, y)

    def clear(self) -> None:
        self.locked_id, self.last, self.hist = None, None, None
        self.manual, self.auto, self.suspect = False, True, 0

    def pick(self, dets: list[Detection], now: Optional[float] = None,
             frame=None) -> Optional[Detection]:
        now = time.monotonic() if now is None else now

        # 1) clique do usuário
        if self.click is not None:
            x, y = self.click
            self.click = None
            hit = [d for d in dets if d.x1 <= x <= d.x2 and d.y1 <= y <= d.y2]
            if hit:
                best = min(hit, key=lambda d: abs(d.cx - x) + abs(d.cy - y))
                self.hist = None
                self.manual = True
                self._lock(best, now, frame, fresh=True)
                return best

        if self.last is not None and dets:
            gone = now - self.last_seen
            # 2) mesmo ID do rastreador — conferindo a roupa
            if self.locked_id is not None:
                same = next((d for d in dets if d.track_id == self.locked_id), None)
                if same is not None:
                    dist = appearance_dist(self.hist, appearance(frame, same))
                    if self.hist is not None and dist > self.APP_BAD:
                        # ID igual mas roupa diferente: o rastreador provavelmente trocou
                        # as pessoas num cruzamento. Alguém perto tem a roupa certa?
                        alt = self._best_by_appearance(dets, same, frame)
                        if alt is not None:
                            log.debug("ID %s trocado; voltando para a roupa certa", self.locked_id)
                            self.locked_id = alt.track_id
                            self._lock(alt, now, frame)
                            return alt
                        self.suspect += 1
                        if dist > 0.8 or self.suspect >= 8:
                            # claramente outra pessoa: não segue (melhor parar que errar)
                            self.locked_id = None if self.suspect >= 8 else self.locked_id
                            self.status = "conferindo alvo"
                            return None
                    else:
                        self.suspect = 0
                    self._lock(same, now, frame, update_hist=dist < self.APP_OK)
                    return same

            # 3) reencontrar por posição prevista + tamanho + roupa
            px = self.last.cx + self.vel[0] * min(gone, 1.0)
            py = self.last.cy + self.vel[1] * min(gone, 1.0)
            radius = 0.25 + 0.35 * min(1.0, gone / 1.5)
            best, best_score = None, 1e9
            for d in dets:
                if d.track_id is not None and d.track_id == self.locked_id:
                    continue
                pos = abs(d.cx - px) + abs(d.cy - py)
                ratio = d.h / max(self.last.h, 1e-3)
                if pos > radius or not (0.5 < ratio < 2.0):
                    continue
                app = appearance_dist(self.hist, appearance(frame, d))
                if self.hist is not None and app > self.APP_OK:
                    continue
                score = pos / radius + 1.5 * app
                if score < best_score:
                    best, best_score = d, score
            if best is not None:
                self._lock(best, now, frame)
                return best

        # 4) alvo perdido há muito tempo: libera para outra pessoa (só no automático)
        if self.last is not None:
            gone = now - self.last_seen
            self.status = "aguardando alvo"
            if not self.manual and gone > self.switch_after_s:
                self.last, self.locked_id, self.hist = None, None, None
        if self.last is None and dets and self.auto and not self.manual:
            best = max(dets, key=lambda d: d.h * (1 - abs(d.cx - 0.5)))
            self._lock(best, now, frame, fresh=True)
            return best
        if self.last is None:
            self.status = "procurando"
        return None

    def _best_by_appearance(self, dets, exclude, frame) -> Optional[Detection]:
        best, best_d = None, self.APP_OK
        for d in dets:
            if d is exclude:
                continue
            if abs(d.cx - self.last.cx) + abs(d.cy - self.last.cy) > 0.4:
                continue
            ad = appearance_dist(self.hist, appearance(frame, d))
            if ad < best_d:
                best, best_d = d, ad
        return best

    def _lock(self, d: Detection, now: float, frame=None, fresh: bool = False,
              update_hist: bool = True) -> None:
        if fresh:
            self.locked_id, self.hist, self.vel, self.suspect = None, None, (0.0, 0.0), 0
        elif self.last is not None:
            dt = max(now - self.last_seen, 1e-3)
            if dt < 0.5:
                k = min(1.0, dt / 0.4)
                self.vel = (self.vel[0] + k * ((d.cx - self.last.cx) / dt - self.vel[0]),
                            self.vel[1] + k * ((d.cy - self.last.cy) / dt - self.vel[1]))
        if d.track_id is not None:
            self.locked_id = d.track_id
        if update_hist:
            h = appearance(frame, d)
            if h is not None:
                # assinatura se adapta devagar (luz muda), mas não "esquece" a pessoa
                self.hist = h if self.hist is None else (0.9 * self.hist + 0.1 * h).astype(h.dtype)
        self.last, self.last_seen = d, now
        self.status = "travado (clique)" if self.manual else "travado"
