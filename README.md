# PTZ Tracker

A câmera PTZ segue o ministro sozinha, com movimento de operador humano. Painel dentro do OBS com imagem, botão **SEGUIR**, joystick, zoom e posições salvas.

![Painel](docs/painel.png)

## Instalar (Windows, uma vez)

1. Instale o [Python](https://www.python.org/downloads/) marcando **Add python.exe to PATH**.
2. Dê dois cliques em **INSTALAR.bat** e espere aparecer PRONTO. Com placa NVIDIA o download é grande.

## Colocar no OBS

1. **Ferramentas > Scripts > +** e escolha `obs/ptz_tracker.lua`. A partir daí o programa abre e fecha junto com o OBS.
2. **Docas > Docas de navegador personalizadas**: nome `PTZ`, endereço `http://localhost:8080`.
3. No painel, abra **Câmera**, clique em **Procurar câmeras na rede** (ou digite o IP), confira a porta (2000), usuário e senha, e **Conectar**.

Sem OBS: dois cliques em **INICIAR.bat** abrem o mesmo painel no navegador.

Opcional, no OBS:
- **Teclas de atalho** (Configurações > Teclas de atalho, procure "PTZ"): seguir/parar e posições 1 a 4.
- **Seguir só quando uma cena estiver no ar** (na janela de Scripts, clicando no script).

## Usar no culto

| Quero | Faça |
|---|---|
| Seguir o ministro | **SEGUIR**. Escolhe quem está maior e mais ao centro |
| Seguir outra pessoa | Clique nela na imagem |
| Assumir a câmera | Arraste o joystick. Ela fica no manual até você clicar em SEGUIR |
| Zoom na mão | Arraste a alavanca ao lado do joystick; soltou, para |
| Voltar a um lugar | **Posições salvas**: aponte, salve com um nome, depois é um clique |
| Mais perto / mais longe | Aberto, Corpo, Meio corpo, Peito |
| Movimento mais calmo | Suave |

No teclado, com o painel em foco: setas movem, `+` e `-` dão zoom.

Se a pessoa some, a câmera espera parada 5 s, abre o plano devagar e depois procura em volta. Só volta a seguir quem tiver roupa parecida com a dela.

**Pelo celular:** painel > Celular e programa > Permitir controle. Feche e abra o programa, e use o endereço mostrado. O endereço contém a chave de acesso: não divulgue.

## Primeiro uso com a câmera

Teste antes do culto, com alguém andando no altar:

1. Mexa no joystick por uns 10 segundos para os quatro lados. O programa mede o atraso e a força da câmera nesse momento.
2. Clique em **SEGUIR** e peça para a pessoa andar.
3. Abra **Situação da câmera**: tudo verde é bom sinal.

| Problema | Solução |
|---|---|
| Usuário ou senha recusados | Use o usuário ONVIF da câmera. O programa não insiste, para não bloquear o acesso |
| Lado trocado | Ele percebe e corrige; ou use os botões Inverter |
| Poucos quadros por segundo | Em Câmera, escolha o vídeo menor (640x480). Rode INSTALAR.bat de novo se tiver NVIDIA |
| Segue a pessoa errada | Clique na certa. Evite começar com várias pessoas juntas |
| Pessoas com roupa igual se cruzando | É o caso mais difícil; use Aberto nesses momentos |
| Erro | O registro fica em `%LOCALAPPDATA%\ptz-tracker\registro.log` |

A configuração, com a senha da câmera, fica em `%LOCALAPPDATA%\ptz-tracker\config.json`, sem criptografia.

## Treinar sem câmera

No painel, **Câmera > Testar sem câmera**. Ou com um culto gravado, em que a PTZ é simulada dentro do vídeo:

```
INICIAR.bat --video "C:\Videos\culto.mp4"
```

## Como funciona

- **Detecção**: YOLO pose encontra cabeça e tronco. Púlpito e braços abertos não alteram o zoom.
- **Movimento da câmera medido pelo fundo da imagem**: separa "ele andou" de "a câmera andou".
- **Câmera aprendida sozinha**: atraso, velocidade, velocidade mínima e sentido. O movimento já pedido que ainda não apareceu no vídeo é descontado, e por isso ela não passa do ponto.
- **Segurança**: sem vídeo, sem comando novo ou com o programa travado, a câmera para.

Opções de linha de comando: `python -m ptztrack --help`. Testes: `python -m pytest`.
H.264 e H.265 são aceitos.
