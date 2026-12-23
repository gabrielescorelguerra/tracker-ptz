"""Captura RTSP (H.264/H.265) mantendo só o frame mais recente (baixa latência).

Backends:
  opencv : cv2.VideoCapture + FFmpeg embutido (H.265 funciona nas wheels oficiais)
  ffmpeg : subprocesso `ffmpeg` -> rawvideo; aceita aceleração por hardware
           (--hwaccel auto|cuda|vaapi|qsv|videotoolbox), bom p/ 4K/5MP H.265
"""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from typing import Optional

import numpy as np

log = logging.getLogger("ptz.video")


class FrameSource:
    def __init__(self, url: str, backend: str = "opencv", size: tuple[int, int] = (960, 540),
                 hwaccel: Optional[str] = None) -> None:
        self.url, self.backend, self.size, self.hwaccel = url, backend, size, hwaccel
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self.error = ""
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="video")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._proc:
            self._proc.kill()
        if self._thread:
            self._thread.join(timeout=2)

    def read(self, last_seq: int = -1, timeout: float = 1.0):
        """Espera um frame mais novo que last_seq. Retorna (frame, seq) ou (None, last_seq)."""
        with self._cond:
            if self._seq == last_seq or self._frame is None:
                self._cond.wait(timeout)
            if self._seq == last_seq or self._frame is None:
                return None, last_seq
            return self._frame, self._seq

    def _publish(self, frame: np.ndarray) -> None:
        with self._cond:
            self._frame = frame
            self._seq += 1
            self.error = ""
            self._cond.notify_all()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                (self._run_ffmpeg if self.backend == "ffmpeg" else self._run_opencv)()
            except Exception as e:
                self.error = str(e)
                log.warning("Falha na captura: %s", e)
            if not self._stop.is_set():
                log.info("Reconectando em 1s...")
                self._stop.wait(1.0)

    def _run_opencv(self) -> None:
        import cv2
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|timeout;5000000|fflags;nobuffer|flags;low_delay|max_delay;500000")
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
        if not cap.isOpened():
            raise RuntimeError("não abriu o stream (confira URL/credenciais/codec)")
        log.info("Stream aberto (opencv)")
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("stream caiu")
                self._publish(frame)
        finally:
            cap.release()

    def _run_ffmpeg(self) -> None:
        w, h = self.size
        cmd = ["ffmpeg", "-loglevel", "error"]
        if self.hwaccel:
            cmd += ["-hwaccel", self.hwaccel]
        cmd += ["-rtsp_transport", "tcp", "-fflags", "nobuffer", "-flags", "low_delay",
                "-i", self.url, "-an", "-vf", f"scale={w}:{h}",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 2,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log.info("Stream aberto (ffmpeg %dx%d, hwaccel=%s)", w, h, self.hwaccel)
        n = w * h * 3
        try:
            while not self._stop.is_set():
                buf = self._proc.stdout.read(n)
                if len(buf) < n:
                    raise RuntimeError("ffmpeg terminou")
                self._publish(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
        finally:
            self._proc.kill()
            self._proc = None
