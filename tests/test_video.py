import shutil
import subprocess

import pytest

from ptztrack.video import FrameSource


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="precisa do ffmpeg para gerar o vídeo")
@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_h264_and_h265(tmp_path, codec):
    f = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:d=3", "-pix_fmt", "yuv420p",
                    "-c:v", codec, str(f)], check=True, capture_output=True)
    s = FrameSource(str(f))
    s.start()
    try:
        frame, n = s.read(-1, 5)
        assert frame is not None and frame.shape == (360, 640, 3) and n >= 1
    finally:
        s.stop()
