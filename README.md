# Mestradopy — EEG, visão, IMU e pose da mão

Pipeline de aquisição e análise do mestrado: EEG g.Nautilus, Kinect v2,
webcams auxiliares, IMU e modelos neurais. O alvo é decodificar a pose da mão
(posição, orientação e abertura) a partir da ME e, principalmente, da MI.

## Estado atual — 02/12/2026

O projeto mudou desde o README antigo. O que está vigente:

- **Protocolo:** `2.2-pose-4x4x4x2`.
  - trial de **14 s**: ME 4 s + pausa neutra 4 s + MI 4 s + pausa pós-MI 2 s;
  - **4 classes**: garrafa/bola × mão esquerda/direita (códigos 811–814);
  - **100 trials por sessão**, 4 blocos de 25;
  - **2 sessões por participante** (200 trials/participante);
  - pausa entre blocos **indefinida** até ESPAÇO.
- **Aquisição recomendada:** `eeg_motor_paradigm.py --aquisicao-raw`.
  - EEG e marcadores;
  - 3 vídeos crus a ~30 fps: aux0, aux1 e Kinect RGB;
  - IMU nas duas portas;
  - sem MediaPipe/ATHENA no loop online;
  - Kinect depth/esqueleto apenas para origem/onset (UI).
- **Processamento:** offline. A pose 3D, lateralidade e triangulação são
  reconstruídas depois (`handmvnet_video_process.py`, `pose_offline_3vistas.py`,
  ATHENA como referência/comparador).
- **Não existe, hoje, um overlay SAND online validado no protocolo novo.**
  `sand_traj_tempo_real.py` e `sand_traj_treino.py` são legado em evolução; não
  use resultados deles como evidência de ME/MI sem validação.

## Referências de arquitetura

- **E2T (Kwon 2026) — referência principal:** EEG → trajetória, com foco em
  velocidade e transferência ME→MI. É a principal comparação científica para
  H2 e para a métrica de trajetória.
- **SAND (Fu 2026) — inspiração incorporada:** reconstrução completa da
  trajetória (sequência de posições) e a ideia de **pose final**; não é a
  referência principal do método.
- O código `sand_traj_*` existente é **legado/protótipo**. Ainda não há
  SAND-Pose/E2T implementado e validado no protocolo novo.

O protocolo antigo de **12 s com vídeo de priming 0,5×** descrito no issue não
é o vigente. O priming em vídeo é legado (`--video-real`); a pausa atual é
neutra de 4 s. Se você está construindo em cima do README antigo, leia também
os runbooks e a documentação pública do projeto.

## Estrutura

```text
src/mestradopy/
  core/           aquisição, visão, IMU, calibração e modelos
  tools/          ferramentas executáveis (gravação, processamento, QC, treino)
  eeg/            FBCSP, EEGNet, EEGCCT, CIACNet e benchmarks
  vision/         processamento offline de vídeo/landmarks
  fusion/         fusão e sincronização
  acquisition/    protocolos

scripts/          entradas PowerShell/BAT
configs/          calibrações (stereo, Kinect, mão, braço, IMU)
data/
  raw/            datasets externos (BCIC-IV 2a/2b, WAY-EEG-GAL)
  gravacoes/      aquisições; cada sessão tem manifest.json
outputs/
  eeg/<experimento>/
  visao/<experimento>/
  imu/
  calibracao/
docs/
  validation/     relatórios e resultados
  guias/          runbooks e histórico
  literature/     literatura
assets/models/    modelos MediaPipe/Pose
external/         repositórios externos (ex.: ATHENA)
tests/            testes manuais e unitários
archive/          experimentos antigos
```

## Aquisição

```powershell
cd C:\mestradopy
$env:PYTHONPATH = "$PWD\src\mestradopy;$PWD\src\mestradopy\core;$PWD\src\mestradopy\tools;$PWD\src\mestradopy\eeg;$PWD\src\mestradopy\vision;$PWD\src\mestradopy\acquisition"

.\.venv\Scripts\python.exe src\mestradopy\core\eeg_motor_paradigm.py `
  --source gnautilus `
  --sessao 1 `
  --participante P01 `
  --aux-cameras 0,1 `
  --aquisicao-raw `
  --pausa-bloco-sec 0
```

Cada aquisição nova vai para:

```text
data\gravacoes\AAAAMMDD_HHMMSS_PARTICIPANTE_sN\
```

com `eeg.csv`, `eventos.json`, `movimento.csv`, corpo, IMUs e `manifest.json`.
Vídeos grandes ficam **somente** em:

```text
F:\mestradopy_videos\<mesma_sessao>\
```

Não duplicar vídeos no C:.

## Processamento offline

```powershell
.\.venv\Scripts\python.exe src\mestradopy\tools\handmvnet_video_process.py `
  --session "F:\mestradopy_videos\<sessao>" `
  --mode pair `
  --out "outputs\visao\<sessao>_processado"
```

Para o Kinect como terceira vista, use `--mode three` com
`kinect_rgb.mp4` e `timestamps_kinect_rgb.csv`.

A pose offline inclui triangulação, reprojeção, cobertura, origem recalculada e
QC. A calibração deve ser validada antes de qualquer conclusão de pose.

## Benchmark

Os experimentos de classificação/regressão são **offline**:

- BCIC IV-2b: FBCSP, EEGCCT, CIACNet;
- WAY-EEG-GAL: SAND, Ridge, EEGNet;
- validação por trial/série, sem misturar janelas do mesmo trial.

Resultados negativos fazem parte do registro e não devem ser “consertados”.

## Limitações atuais

1. A última sessão piloto apresentou taxa EEG efetiva de ~116 Hz, embora o
   metadado diga 500 Hz. Timestamps/taxa precisam ser corrigidos antes de nova
   análise espectral.
2. IMUs sem amostras na última sessão; flat cable SDA do IMU direito precisa ser
   reparado.
3. A calibração de câmeras foi refeita em 02/12, mas ainda precisa de QC com a
   mão real e commit das novas calibrações.
4. A pose offline cobre ~96% da ME com 3 vistas, mas identidade/lateralidade e
   suavização ainda estão em desenvolvimento.
5. Não há resultado de SAND online ME-vs-MI no protocolo novo.

## Regras

- Não deixar resultado de execução na raiz.
- Saídas em `outputs/<area>/<experimento>/`.
- Dados brutos/caches em `data/`; não versionar.
- Código novo em `src/mestradopy/` ou `scripts/`.
- Configuração em `configs/`; relatórios em `docs/validation/`.
- Antes de commitar:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\verificar_raiz.ps1
```

## Documentação

- `docs/guias/README_ORIGINAL.md` — README antigo, mantido para histórico.
