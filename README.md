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

### Presets (botões na UI ou `--preset nome`)
| Preset | Comportamento |
|---|---|
| `cinema` | lento, macio, sem pressa — bom pra transmissão |
| `humano` | reação variável, micro-correções e ritmo de mão irregular (gera mais comandos) |
| `palestra` | quase parado; só mexe quando a pessoa realmente anda |
| `esporte` | reage rápido e prevê a trajetória com força |
| `preciso` | sem humanização, centraliza o mais exato possível |

Mexer em qualquer slider depois do preset vira "Personalizado".

### Saúde da PTZ
A UI mostra uma tabela (últimos 60 s) com verde/amarelo/vermelho e o que fazer:
comandos ONVIF/min, inversões de sentido, % do tempo em movimento, batidas no fim do curso,
erros ONVIF, fps de processamento e % do tempo com alvo. Os limites são heurísticos
(`ptztrack/health.py`) — ajuste se conhecer sua câmera.

### Parâmetros (sliders na UI, ou flags `--smoothness 0.8` etc.)
| Parâmetro | Efeito |
|---|---|
| `closeness` | quão perto: altura da pessoa / altura do quadro (0.15 longe … 0.95 bem perto) |
| `smoothness` | 0 direto/nervoso … 1 cinematográfico (filtro + limite de aceleração) |
| `speed` / `zoom_speed` | velocidade máxima do pan/tilt e do zoom |
| `deadzone` | quanto a pessoa pode se mexer sem a câmera reagir |
| `reaction_ms` | atraso médio de reação |
| `humanize` | varia o atraso a cada movimento (às vezes rápido, às vezes "distraído") e a demora pra perceber que a pessoa parou |
| `tremor` | micro-correções ocasionais e ritmo de mão irregular (aumenta comandos/min) |
| `lead_s` | antecipa pra onde a pessoa está indo |
| `predict_s` | se a pessoa sai do quadro correndo, continua na trajetória prevista por até X s |
| `head_focus`, `head_y` | ao aproximar, mira na cabeça em vez do peito |
| `frame_x`, `frame_y` | onde enquadrar a pessoa |

Se pan/tilt andarem ao contrário: `--invert-pan` / `--invert-tilt`.

### Sem câmera (simulador)
```bash
python -m ptztrack --sim                     # 2 bonecos (o vermelho é o alvo)
python -m ptztrack --sim --sim-people 3 --sim-speed 3
```
Mundo simulado com PTZ virtual (latência, limites) e pessoas que andam, param e se cruzam —
inclusive com o "rastreador" trocando IDs nos cruzamentos, como acontece de verdade.
Bom pra sentir os presets/sliders. `pytest` roda os testes.

### Como ele evita perder/trocar de pessoa
- **Rastreador BoT-SORT com compensação de movimento da câmera** e memória de ~3 s.
- **Assinatura da roupa** (cor do tronco): se o rastreador trocar os IDs num cruzamento,
  ele percebe e volta pra pessoa certa; ao reencontrar, só aceita alguém parecido.
- **Escolhido com clique = nunca troca sozinho.** No automático, só troca após ~6 s sem o alvo.
- **Zoom estável**: só aproxima com a pessoa centralizada, inteira e seguida há >1,5 s;
  corpo cortado embaixo não conta como "pessoa pequena"; afastar é sempre permitido.
- **Anti-caça**: se passou do ponto (latência), reduz o ganho daquele eixo sozinho e recupera devagar.
- **Urgência**: o atraso "humano" encurta quando a pessoa está saindo do quadro.

## Segurança
Cada comando ONVIF leva timeout de 2 s e é renovado enquanto há movimento: se o programa travar, a câmera para sozinha. Ao sair, envia `Stop`.

## Estado
Controlador, simulador, UI e testes foram validados em simulação. A parte ONVIF/RTSP **não foi testada com câmera real** — o primeiro teste em hardware pode precisar de ajuste (porta, perfil, sinal de pan/tilt, câmeras que ignoram `Timeout`).
