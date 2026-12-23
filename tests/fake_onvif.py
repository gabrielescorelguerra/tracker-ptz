"""Câmera ONVIF de mentira: responde SOAP de verdade, para testar o cliente inteiro."""
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NS = ('xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:tds="http://www.onvif.org/ver10/device/wsdl" '
      'xmlns:trt="http://www.onvif.org/ver10/media/wsdl" xmlns:tptz="http://www.onvif.org/ver20/ptz/wsdl" '
      'xmlns:tt="http://www.onvif.org/ver10/schema"')


def _profile(i, w, h, ptz=True):
    p = (f'<tt:PTZConfiguration token="z"><tt:Name>z</tt:Name><tt:UseCount>1</tt:UseCount>'
         f'<tt:NodeToken>n</tt:NodeToken></tt:PTZConfiguration>') if ptz else ""
    return (f'<trt:Profiles token="PROFILE_{i:03d}" fixed="true"><tt:Name>PROFILE_{i:03d}</tt:Name>'
            f'<tt:VideoEncoderConfiguration token="v{i}"><tt:Name>v</tt:Name><tt:UseCount>1</tt:UseCount>'
            f'<tt:Encoding>H264</tt:Encoding><tt:Resolution><tt:Width>{w}</tt:Width><tt:Height>{h}</tt:Height>'
            f'</tt:Resolution><tt:Quality>1</tt:Quality></tt:VideoEncoderConfiguration>{p}</trt:Profiles>')


class FakeCamera:
    def __init__(self, reject_timeout=False, bad_password=False):
        self.log, self.presets = [], {}
        self.reject_timeout, self.bad_password, self.hang = reject_timeout, bad_password, 0.0
        cam = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): ...

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"])).decode()
                op = re.search(r"<(?:[\w-]+:)?Body[^>]*>\s*<(?:[\w-]+:)?(\w+)", body).group(1)
                time.sleep(cam.hang)
                code, xml = cam.answer(op, body)
                out = f'<?xml version="1.0"?><s:Envelope {NS}><s:Body>{xml}</s:Body></s:Envelope>'.encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/soap+xml")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def fault(self, text):
        return 400, (f'<s:Fault><s:Code><s:Value>s:Sender</s:Value></s:Code><s:Reason>'
                     f'<s:Text xml:lang="en">{text}</s:Text></s:Reason></s:Fault>')

    def answer(self, op, body):
        num = lambda tag, k: float(m.group(1)) if (m := re.search(rf'<[\w-]+:{tag}[^>]*\b{k}="([^"]+)"', body)) else None
        url = f"http://127.0.0.1:{self.port}/onvif"
        self.log.append((time.monotonic(), op, (num("PanTilt", "x"), num("PanTilt", "y"), num("Zoom", "x"))))
        if self.bad_password and op != "GetCapabilities":
            return self.fault("Sender not Authorized")
        if op == "GetSystemDateAndTime":
            return self.fault("Unknown fault occured")          # como a câmera da igreja
        if op == "GetCapabilities":
            return 200, (f'<tds:GetCapabilitiesResponse><tds:Capabilities><tt:Media><tt:XAddr>{url}/media</tt:XAddr>'
                         f'<tt:StreamingCapabilities/></tt:Media><tt:PTZ><tt:XAddr>{url}/ptz</tt:XAddr></tt:PTZ>'
                         f'</tds:Capabilities></tds:GetCapabilitiesResponse>')
        if op == "GetProfiles":
            return 200, (f'<trt:GetProfilesResponse>{_profile(0, 3840, 2160)}{_profile(1, 640, 480)}'
                         f'</trt:GetProfilesResponse>')
        if op == "GetStreamUri":
            return 200, ('<trt:GetStreamUriResponse><trt:MediaUri><tt:Uri>rtsp://127.0.0.1:1/live</tt:Uri>'
                         '<tt:InvalidAfterConnect>false</tt:InvalidAfterConnect>'
                         '<tt:InvalidAfterReboot>false</tt:InvalidAfterReboot><tt:Timeout>PT0S</tt:Timeout>'
                         '</trt:MediaUri></trt:GetStreamUriResponse>')
        if op == "ContinuousMove" and self.reject_timeout and "Timeout" in body:
            return self.fault("Invalid timeout")
        if op == "SetPreset":
            tok = re.search(r"<[\w-]+:PresetToken>([^<]+)", body)
            tok = tok.group(1) if tok else str(len(self.presets) + 1)
            self.presets[tok] = re.search(r"<[\w-]+:PresetName>([^<]+)", body).group(1)
            return 200, f'<tptz:SetPresetResponse><tptz:PresetToken>{tok}</tptz:PresetToken></tptz:SetPresetResponse>'
        if op == "GetPresets":
            return 200, ("<tptz:GetPresetsResponse>" + "".join(
                f'<tptz:Preset token="{k}"><tt:Name>{v}</tt:Name></tptz:Preset>' for k, v in self.presets.items())
                + "</tptz:GetPresetsResponse>")
        return 200, f"<tptz:{op}Response/>"

    def ops(self, name):
        return [e for e in self.log if e[1] == name]
