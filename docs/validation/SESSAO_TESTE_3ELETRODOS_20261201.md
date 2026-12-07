# Sessão teste de 01/12/2026 — 3 eletrodos, multicam e enquadramento

**Data:** 01/12/2026  
**Participante:** S01 (teste técnico; 3 eletrodos físicos)  
**Protocolo:** 2.2-pose-4x4x4x2, sessão 1  
**Sessão:** `gravacao_MEMI_S01_s1_20261201_151734`  
**Objetivo:** testar o pipeline completo e avaliar câmeras auxiliares, enquadramento,
obstrução por objetos e perda de landmarks.

> **Correção (01/12/2026, Claude):** a interpretação original deste relatório
> (enquadramento como causa principal) foi revista. A causa dominante da perda
> do par é a **calibração estéreo inválida** para a geometria do dia e a troca
> de identidade da mão pelo rótulo do MediaPipe. Ver
> `AVALIACAO_INDEPENDENTE_SESSAO_151734_20261201.md` e
> `AQUISICAO_RAW_20261201.md`. As tabelas medidas abaixo continuam valendo.

## Arquivos

| Item | Arquivo |
|---|---|
| EEG | `gravacoes/gravacao_MEMI_S01_s1_20261201_151734_20261201_151822_135.csv` |
| Movimento | `gravacoes/gravacao_MEMI_S01_s1_20261201_151734_movimento.csv` |
| Eventos | `gravacoes/gravacao_MEMI_S01_s1_20261201_151734_20261201_151822_135_eventos.json` |
| Vídeos | `gravacoes/gravacao_MEMI_S01_s1_20261201_151734_videos/` |
| Qualidade por trial | `outputs/visao/_sessao_151734_trials.csv` |
| Gráfico por trial | `outputs/visao/_sessao_151734_qualidade_trials.png` |
| Amostra de frames | `outputs/visao/_sessao_151734_frames_amostra.png` |
| Sequência trial 24/36 | `outputs/visao/_sessao_151734_trial24_sequencia.png`, `_trial36_sequencia.png` |

## Sessão

- 100 trials registrados; 4 blocos; 8 trials de prática; 1 cancelamento (796).
- Condições: garrafa/direita, garrafa/esquerda, bola/direita, bola/esquerda.
- As duas auxiliares abriram e gravaram: aux0 = `SIGMA-W780M` (1280×720),
  aux1 = `Trust USB Camera` (1280×720); Kinect RGB 1920×1080.
- Vídeos: 13.801 frames por vista, duração 2.215 s; as duas auxiliares ficaram
  em lockstep (13.801/13.801 pares).
- **FPS real ≈ 6,23 Hz** (dt mediano 156 ms; 4 buracos; maior buraco 516 ms).
  O `--video-fps 10` era apenas o FPS nominal do arquivo.
- Palmas de sincronização: 3 eventos 785; vídeo ficou a −31, −31 e +16 ms do
  marcador (dentro de ~1 frame). O IMU não apresentou pico no instante da palma:
  o máximo de |acc| escolhido ficou +610 a +719 ms depois do marcador, então
  **não use o IMU como sincronismo da palma neste formato** (investigar montagem/
  eixo/transiente depois).

## Tracking durante a ME

| Métrica | Valor |
|---|---:|
| Fonte `KT_src=1` (par aux0/aux1) | **45,4%** |
| Fonte `KT_src=2` (Kinect depth) | 27,6% |
| Fonte `KT_src=3` (esqueleto SDK) | ~27,0% |
| Sem medida (`KT_src=0`) | 0,0% |
| `PALM_valid` | **72,9%** |
| `ARM_valid` | 99,6% |
| `ARM_clamped` | ~29,9% dos frames (média por trial) |

Fora das janelas de ME, o `KT_src=3` sobe para ~66% na MI (mão parada; é
esperado o Kinect cair para esqueleto, não é o problema principal).

## Qualidade por trial

- Média do par aux0/aux1 na ME: **45,3%**.
- 20/100 trials com par ≥80%.
- 55/100 com par <50%.
- **31/100 com par <20%** — nesses, o `KT_src=3` fica em 92–97% e o
  `PALM_valid` cai para 2,5–7,6%.
- Piores blocos: bloco 4 (par médio 34,2%); melhor: bloco 3 (57,7%).

| Condição | Par % | Kinect depth % | Esqueleto % | PALM % |
|---|---:|---:|---:|---:|
| garrafa_direita | 38,1 | 15,9 | 46,0 | 54,0 |
| garrafa_esquerda | 56,7 | 30,7 | 12,6 | 87,4 |
| bola_direita | 45,2 | 33,0 | 21,8 | 78,2 |
| bola_esquerda | 41,4 | 30,5 | 28,1 | 71,8 |

## Enquadramento e obstrução

A inspeção dos frames mostra:

- As duas câmeras veem o participante, a mesa e os dois objetos; não há corte
  grosseiro do corpo.
- Porém o **workspace útil fica muito baixo/no bordo** da aux1. No trial 24
  (`bola_esquerda`, par 2,5%), a mão com a bola chega ao **bordo inferior** da
  aux1 e a aux0 está muito lateral; no trial 36 (par 100%), a mesma tarefa tem
  a mão mais centralizada.
- Em `garrafa_direita`, a garrafa fica entre a câmera e a mão em vários frames,
  o que ajuda a explicar a pior condição (par 38%, esqueleto 46%).
- Os trials ruins não são só “objeto na frente”: a mão também sai da zona
  central/entra no bordo inferior, e o MediaPipe perde o landmark. O CSV não
  guarda contagem de detecções do ATHENA nem erro de reprojeção por frame, então
  a separação exata entre oclusão pelo objeto e enquadramento precisa de nova
  coleta com as câmeras ajustadas.

## Interpretação (corrigida em 01/12/2026)

A leitura original ("problema de cobertura/enquadramento, não de calibração")
**não se sustenta**. A avaliação independente
(`AVALIACAO_INDEPENDENTE_SESSAO_151734_20261201.md`) mostrou:

- MediaPipe offline nos 13.801 quadros: a mão do cue aparece nas **duas**
  auxiliares em ~75% da ME, contra 44% de par online; mão a <10% da borda em
  <1% dos quadros; trials ruins e bons têm visibilidade parecida (70% x 74%).
  Os prints dos trials 24/36 não explicam a perda.
- **Calibração estéreo inválida** para a geometria do dia: reprojeção mediana
  do par de 23,7 px (gate 20 px; em 30/11 a mesma calibração dava ~2 px) e
  palma triangulada com 3,6 cm de punho→indicador (real ~9 cm). O QC novo
  (`tools/qc_calibracao_estereo.py`, primeiros 2.400 quadros) confirma:
  par aux0+aux1 com mediana 10,6 px e só 1,6% dos quadros ≤ 4 px → REPROVADO.
- O rótulo L/R do MediaPipe bate com o cue em só ~58–60%: a identidade da mão
  precisa vir da geometria (punho 3D/Pose), não do rótulo.
- 6,2 Hz: laço serial de captura + processamento, não "3 vídeos ao mesmo tempo".
- IMU: o esquerdo nunca foi lido (comando sem `--imu-portas 4210,4211`) e o
  direito parou aos 478 s (cabo SDA rompido): 0/100 trials com IMU.

**Status da sessão:** vale como **teste técnico** de EEG, marcadores e 3 vídeos
sincronizados. **Não** vale como ground truth de pose nem como dado de IMU.
`KT_*`/`PALM_*` desta sessão não devem ser usados como verdade de pose.

## Recomendações (revistas)

1. **Recalibrar** (obrigatório) e validar com `tools/qc_calibracao_estereo.py`
   antes de adquirir (reprojeção mediana ≤ 4 px em ≥ 80% dos quadros; palma
   plausível).
2. Aquisição **raw** (`--aquisicao-raw`): 3 vistas a ~30 fps em processo
   próprio, pose 3D offline; RGB do Kinect como 3ª vista na triangulação.
3. Mão identificada pela geometria (punho 3D), não pelo rótulo do MediaPipe.
4. Reposicionar câmeras sozinho não resolve oclusão; redundância (3ª/4ª vista)
   sim. 4ª câmera alta/frontal só depois de medir a cobertura com o Kinect RGB.
5. IMUs nas duas portas (padrão novo), com vigia e log na taxa nativa.
6. Sincronismo pelo marcador 785 + vídeo; IMU só depois do teste estático.