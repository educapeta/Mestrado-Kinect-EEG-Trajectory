# Aquisição raw 30 fps, IMUs nas duas portas e QC de calibração — 01/12/2026

**Agente:** Claude · **Branch:** `claude/aquisicao-raw-0112` (a partir de
`claude/correcoes-paradigma-0112` + merge de `claude/avaliacao-sessao-0112`)
**Objetivo:** deixar o `eeg_motor_paradigm.py` pronto para o piloto técnico de
02/12/2026 (equipe/orientadores; não é coleta de participante — ver CEP).
**Dados:** só testes técnicos sem participante (bancada, IMUs parados na mesa).

## 1. Resultado em uma linha

As 3 vistas gravam a ~30 fps dentro do paradigma (gravador em subprocesso), os
dois IMUs respondem e passaram no teste parado de 10 min, e há um QC de
calibração com mãos que reprova a sessão 151734 e aprova a geometria atual.

## 2. IMUs (goal 1)

| Teste | Direita (4210, MPU 0x68) | Esquerda (4211, MPU 0x69) |
|---|---|---|
| Boot após reset pela serial (COM4) | responde; bias (2,50; 3,53; −0,25) dps | responde; bias (1,14; 0,16; −0,68) dps |
| Bias residual pelo UDP (5 s) | ~0,00 dps nos 3 eixos | ~0,00 dps |
| **Teste parado 10 min** — taxa | 68,0 Hz, maior lacuna 0,62 s | 68,0 Hz, maior lacuna 0,62 s |
| yaw | **−0,09 °/min** | **+0,36 °/min** |
| roll / pitch | −0,00 / +0,01 °/min (DP 0,01/0,04°) | −0,00 / +0,00 °/min |
| acelerômetro | norma 0,9999 g | norma 1,0000 g |
| Veredito (critério ≤ 1 °/min) | **APROVADO** | **APROVADO** |

- Cabo SDA do IMU direito: o MPU 0x68 voltou a responder no barramento e não
  houve erro de I2C nem lacuna > 1 s em 10 min. Conserto **aparentemente OK**;
  vale repetir o teste com a luva vestida/em movimento.
- Os dois IMUs estão num **único ESP32** (`firmware/esp32_duas_imus`, IP
  192.168.137.228 no hotspot), não em dois. O lado vem do endereço I2C.
- O drift de 4,5 °/min da sessão 151734 não se repetiu: era do IMU com o cabo
  rompido/bias de boot.
- Arquivos: `outputs/imu/deriva_estatica_20261201/` (CSV 600 s + relatório).

**Achado novo (importante): o IMU perdia pacotes DENTRO do paradigma.** Na
primeira fumaça do paradigma (generator + Qt + tracking), o log nativo mostrou
45 Hz (direita) e 37 Hz (esquerda) contra 68 Hz fora dele, com fila de vários
segundos (relógio do PC andando 8,5% mais rápido que o do ESP32). Causa: a
thread de UDP esperava o GIL (intervalo padrão 5 ms) atrás do tracking/muxer/Qt.
Isso explica o pico de |acc| da palma +610/+719 ms atrasado na sessão 151734.
Correção: `sys.setswitchinterval(0.0005)` no início do paradigma + buffer UDP de
4 MB. Depois: **67,7 Hz nos dois lados, atraso p95 16–19 ms (máx. 75 ms)**.

### Mudanças de código (IMU)

- `--imu-portas` passa a **`4210,4211` por padrão** (`4210` = só a direita).
- `ImuReceiver.iniciar_log`: cada pacote vira uma linha
  `pc_monotonic_s,esp_timestamp_us,roll,pitch,yaw,ax,ay,az,gx,gy,gz` em
  `<csv>_imu_R.csv` / `<csv>_imu_L.csv` (taxa nativa; antes só a última
  amostra era amostrada no ritmo do tracking). `pc_monotonic_s` é o mesmo
  relógio do `monotonic_s` dos marcadores; o `esp_timestamp_us` permite tirar o
  jitter do Wi-Fi offline (envelope inferior de pc − esp).
- `ImuWatchdog`: lado > 1 s sem pacote → `[imu] ALARME` no console + marcador
  **897** (volta = **896**) no EEG/JSON; resumo em `<csv>_aquisicao.json`
  (taxa média, maior lacuna, lacunas > 1 s, quedas).
- A **origem não depende mais do IMU** (antes, IMU morto = origem não definida).

## 3. Vídeo raw (goals 2 e 3)

`core/aquisicao_raw.py`: para cada vista uma thread de **leitura** (ritmo nativo
da câmera, sem MediaPipe) e uma de **escrita** (mp4v), ligadas por fila de 3 s
(fila cheia descarta e conta). Webcams abertas com FPS antes do fourcc (fix de
60f7477), MJPG, exposição travada, espelho igual ao do tracking. Kinect RGB:
cópia de cada quadro novo do pykinect2. CSV de timestamps escrito durante a
gravação (flush 0,5 s), com as colunas do formato offline + `captura_idx`,
`descartados_fila`, `fonte_t`. `meta.json` com `pose_offline: true`.

| Teste | aux0 (SIGMA 1280×720) | aux1 (Trust 1280×720) | Kinect RGB 1920×1080 |
|---|---|---|---|
| Sozinho, 40 s | 29,88 fps, 0 desc. | 29,99 fps, 0 desc. | 28,58 fps* , 0 desc. |
| Dentro do paradigma, **mesmo processo** | 27–28,5 fps | **23,7–27 fps** | **13 fps** ✗ |
| Dentro do paradigma, **subprocesso** | 29,89 fps, 0 desc. | 29,99 fps, 0 desc. | 29,52 fps*, 0 desc. |
| Sozinho, **10 min** (aceite) | 29,88 fps, 0 desc. | 29,99 fps, 0 desc. | 29,93 fps, 0 desc. |

\* inclui ~1 s de aquecimento do Kinect.

Por isso o paradigma dispara o gravador como **subprocesso** (`ProcessoRaw`):
o Kinect v2 aceita vários processos ao mesmo tempo (medido: gravador a 29,8 fps
com outro processo rodando o tracking do Kinect + MediaPipe) e
`time.monotonic()` no Windows (QPC) é comum aos processos, então os timestamps
continuam no relógio dos marcadores. O filho termina com `stop` pelo stdin
(ESC/Ctrl+C/fim do paradigma) ou se o pai morrer (EOF).

Codec: mp4v (OpenH264 ausente). 720p ≈ 3 GB/h e 1080p ≈ 4 GB/h por vista nas
cenas de bancada (≈ 10–12 GB/h as 3 vistas). PSNR 35 dB num teste com textura;
não dá para subir a qualidade do mp4v pelo OpenCV (`VIDEOWRITER_PROP_QUALITY`
não é aceito). Se a detecção offline sofrer com borrão de movimento, a próxima
opção é ffmpeg/x264 por pipe.

### 3.1 Aceite de 10 min (3 vistas, F:)

`teste_aquisicao_raw.py --segundos 600` em `F:\mestradopy_videos\aceite_raw_10min_20261201`:

| Vista | Quadros | fps | Descartados | GB/h | Arquivo |
|---|---:|---:|---:|---:|---|
| aux00 1280×720 | 18.063 | 29,88 | 0 | 2,4 | abre |
| aux01 1280×720 | 17.999 | 29,99 | 0 | 1,1 | abre |
| kinect_rgb 1920×1080 | 17.961 | 29,93 | 0 | 4,5 | abre |

Sem alertas → **APROVADO** (critério ≥ 28 fps, 0 descartados). Cena de bancada quase parada: com movimento o GB/h sobe.

## 4. Híbrido mínimo e o set home (pergunta do usuário)

Com `--aquisicao-raw`, o tracking online fica só com o Kinect (MediaPipe no RGB
do Kinect + depth; fallback esqueleto do SDK), com teto de 15 Hz, para:
origem 500/501 (10 s, mão parada na mesa) e onset 795. Nenhum
MediaPipe/ATHENA nas auxiliares.

**O Kinect depth sozinho basta para o set home?** Para o que o set home faz
**online**, sim; como **verdade**, não, e não precisa:

- online a origem só serve de referência para `KT_*` relativo e para a UI; o
  onset usa **velocidade** (não depende do valor absoluto da origem);
- a mão parada na mesa é o melhor caso do depth (mão grande no quadro, sem
  movimento), mas o ponto da palma no depth tem viés de borda/"mixed pixel"
  de alguns mm a ~1–2 cm, e o esqueleto do SDK (fallback) erra mais;
- por isso a origem online agora usa a **mediana**, não depende do IMU e sai
  com QC no console e no JSON (`origem_qc`: amostras, fração válida, p95 da
  dispersão, fontes, veredito OK se ≥ 50% válido e p95 ≤ 10 mm);
- **fallback com vídeo (proposta):** a origem **definitiva** é recalculada
  offline das 3 vistas trianguladas na janela 500–501 (10 s × 30 fps × 3
  vistas). Isso não depende de nada online; se a origem online sair RUIM, a
  sessão segue e a correção é offline.

Não medi o ruído do depth com a mão parada hoje (não havia ninguém na bancada);
vale olhar o `origem_qc` no piloto.

## 5. QC de calibração com mãos (`tools/qc_calibracao_estereo.py`)

Lê uma pasta raw (meta + vídeos + timestamps), roda MediaPipe nas vistas,
pareia por `monotonic_s` (±20 ms), testa **todas as combinações de mãos** entre
as vistas (sem rótulo L/R), triangula por DLT e mede a reprojeção por par
(aux0+aux1, aux0+kinect, aux1+kinect) e nas 3 vistas, mais o tamanho da palma.
Critério: ≥ 80% dos quadros com reprojeção ≤ 4 px num par **e** palma 0-5
entre 7 e 11 cm (CV < 15%).

| Clipe | aux0+aux1 p50 / ≤4 px | aux0+kinect | aux1+kinect | 3 vistas | palma 0-5 | Veredito |
|---|---|---|---|---|---|---|
| Sessão 151734 (2.400 quadros, calib. 19/11) | 10,6 px / 1,6% | 8,8 px / 0,3% | 8,8 px / 2,0% | 40,1 px / 0% | 5,6 cm (CV 38%) | **REPROVADO** |
| Bancada agora, 40 s (calib. 19/11) | 1,37 px / 94% | 0,96 px / 96% | 1,63 px / 95% | 3,09 px / 87% | 8,0 cm (CV 6%) | **APROVADO** |

A ferramenta separa bem as duas situações. Curiosidade: a geometria **atual**
das câmeras volta a bater com a calibração de 19/11, ou seja, as câmeras
provavelmente estavam em outra posição durante a sessão 151734. Mesmo assim,
**recalibrar amanhã continua sendo o plano**, e o QC deve ser rodado depois.
Limite do clipe de hoje: mãos quase paradas (pessoa sentada), sem varrer o
workspace; no QC de amanhã, passear com as duas mãos por todo o alcance.

O `handmvnet_video_process.py --mode three` lê a pasta raw (pede
`--kinect-offset-s 0`, porque o Kinect começa depois das auxiliares e o
estimador sem eventos alinha pelos inícios), mas a vista do Kinect nele ainda
dá 8,7 px e poucas detecções: adaptar esse processador (Kinect como 3ª vista,
mão por geometria, origem offline) é o próximo passo do pipeline offline.

## 6. Comandos do piloto (02/12)

Abrir o PowerShell em `C:\mestradopy` e definir o PYTHONPATH (vale para todos):

```powershell
cd C:\mestradopy
$env:PYTHONPATH = "$PWD\src\mestradopy;$PWD\src\mestradopy\core;$PWD\src\mestradopy\tools;$PWD\src\mestradopy\eeg;$PWD\src\mestradopy\vision;$PWD\src\mestradopy\acquisition"
git checkout claude/aquisicao-raw-0112
```

1) Calibração estéreo (como de costume, `stereo_calibration.py` para aux0 e
aux1 com o Kinect). Depois **não mexer mais nas câmeras**.

2) Clipe de QC (60 s; passear com as duas mãos por todo o workspace, pegar
garrafa e bola):

```powershell
.\.venv\Scripts\python.exe src\mestradopy\tools\teste_aquisicao_raw.py --segundos 60 --nome qc_calib_20261202
```

3) QC da calibração (≈ 2–3 min; só seguir se APROVADO):

```powershell
.\.venv\Scripts\python.exe src\mestradopy\tools\qc_calibracao_estereo.py F:\mestradopy_videos\qc_calib_20261202
```

4) (Opcional, 2 min) IMUs parados na mesa — conferir que os dois lados chegam:

```powershell
.\.venv\Scripts\python.exe src\mestradopy\tools\deriva_estatica_imu.py --segundos 120 --portas 4210,4211 --csv outputs\imu\deriva_20261202.csv
```

5) Sessão (o ritual de calibração do IMU roda sozinho: luvas paradas e deitadas
quando ele pedir; esperar `[raw] PRONTO` e as linhas `[imu]` antes do ESPAÇO):

```powershell
.\.venv\Scripts\python.exe src\mestradopy\core\eeg_motor_paradigm.py --source gnautilus --sessao 1 --participante PILOTO01 --aux-cameras 0,1 --aquisicao-raw --pausa-bloco-sec 0
```

Com montagem parcial, acrescentar `--canais-ativos C3,Cz,C4`.

6) Depois: conferir `gravacoes\gravacao_MEMI_PILOTO01_s1_<data>_aquisicao.json`
(taxa dos IMUs ~68 Hz e 0 quedas; fps das vistas ~30) e o `meta.json` em
`F:\mestradopy_videos\<sessao>`.

## 7. Pendências

- Pipeline offline completo (spec C): Kinect RGB como 3ª vista no
  `handmvnet_video_process`, mão por geometria (punho 3D do Pose),
  reassignment/rejeição tipo ATHENA, origem recalculada da janela 500–501,
  logs por quadro (n_det por vista, reprojeção, vista usada).
- Teste de cobertura do workspace com grade de pontos/objetos (spec C.4).
- 4ª câmera: só depois de medir a cobertura com o Kinect RGB (não comprar
  antes).
- Firmware do ESP32 a 68 Hz/lado (limitado pela impressão na serial a 115200
  com `delay(5)`); dá para subir, mas exige regravar (OTA ou BOOT) — não mexi.
- `test_paradigm_aux_pair` e `test_imu_reset` falham **igual antes** destas
  mudanças (pré-existentes).
- Pasta `gravacoes/` na raiz continua acusada pelo `verificar_raiz.ps1`
  (decisão pendente da thread anterior).
