# ptz-tracker

Segue uma pessoa com câmera PTZ via **ONVIF**, com enquadramento e movimento ajustáveis (proximidade, suavidade, velocidade, tempo de reação...), imitando um operador de câmera. Aceita **H.265** (e H.264).

## Instalar

```bash
pip install -r requirements.txt
```

## Usar

```bash
python -m ptztrack --host 192.168.1.64 --port 2000 --user admin --password SENHA
# abra http://localhost:8080  (vídeo + sliders ao vivo; clique numa pessoa pra seguir só ela)
```

Dica: use `--list-profiles` para ver perfis e codecs. Para tracking, o substream (640–1280px) é mais leve que o principal.

```bash
python -m ptztrack --host 192.168.1.64 --password SENHA --list-profiles
python -m ptztrack --host 192.168.1.64 --password SENHA --profile 1 --device cuda:0
```

### H.265
- Padrão: OpenCV + FFmpeg embutido (as wheels oficiais do `opencv-python` decodificam HEVC).
- Streams pesados (4K/5MP): `--backend ffmpeg --hwaccel auto` (precisa do `ffmpeg` instalado; `cuda`, `vaapi`, `qsv`, `videotoolbox`...).
- Se a URL ONVIF não servir: `--rtsp rtsp://user:senha@ip:554/...`.

### Parâmetros (sliders na UI, ou flags `--smoothness 0.8` etc.)
| Parâmetro | Efeito |
|---|---|
| `closeness` | quão perto: altura da pessoa / altura do quadro (0.15 longe … 0.95 bem perto) |
| `smoothness` | 0 direto/nervoso … 1 cinematográfico (filtro + limite de aceleração) |
| `speed` / `zoom_speed` | velocidade máxima do pan/tilt e do zoom |
| `deadzone` | quanto a pessoa pode se mexer sem a câmera reagir |
| `reaction_ms`, `humanize` | atraso de reação e leve imperfeição humana |
| `lead_s` | antecipa pra onde a pessoa está indo |
| `frame_x`, `frame_y` | onde enquadrar a pessoa |

Se pan/tilt andarem ao contrário: `--invert-pan` / `--invert-tilt`.

### Sem câmera
`python -m ptztrack --sim` roda um mundo simulado (pessoa andando + PTZ virtual com latência) — bom pra sentir os parâmetros. `pytest` roda os testes do controlador.

## Segurança
Cada comando ONVIF leva timeout de 2 s e é renovado enquanto há movimento: se o programa travar, a câmera para sozinha. Ao sair, envia `Stop`.

## Estado
Controlador, simulador, UI e testes foram validados em simulação. A parte ONVIF/RTSP **não foi testada com câmera real** — o primeiro teste em hardware pode precisar de ajuste (porta, perfil, sinal de pan/tilt, câmeras que ignoram `Timeout`).
