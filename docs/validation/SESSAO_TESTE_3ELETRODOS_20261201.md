# Sessão teste de 01/12/2026 — 3 eletrodos, multicam e enquadramento

**Data:** 01/12/2026  
**Participante:** S01 (teste técnico; 3 eletrodos físicos)  
**Protocolo:** 2.2-pose-4x4x4x2, sessão 1  
**Sessão:** `gravacao_MEMI_S01_s1_20261201_151734`  
**Objetivo:** testar o pipeline completo e avaliar câmeras auxiliares, enquadramento,
obstrução por objetos e perda de landmarks.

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

## Interpretação

O sistema funciona quando a mão está bem enquadrada: há trials com par 100% e
`PALM_valid` 100%. O problema é de **cobertura/enquadramento e oclusão**, não de
calibração básica: as duas auxiliares gravaram sincronizadas e o par foi
calculado em 100% dos frames quando as detecções existiam.

O fallback para esqueleto do Kinect não deve ser tratado como ground truth de
pose da mão. Ele mantém a posição aproximada, mas perde rotação/abertura e
aumenta o `ARM_clamped`; para treino de pose, trials com par baixo devem ser
excluídos ou receber peso/flag de qualidade.

## Recomendações para a próxima aquisição

1. **Reposicionar as auxiliares**: subir para ~30–45° acima da mesa, afastar o
   suficiente para a mão + objeto ficarem a ≥10–15% das bordas durante todo o
   alcance; garantir que garrafa/bola não fiquem entre a câmera e a mão.
2. Testar os extremos A/B do workspace no preview antes de gravar; a aux1 atual
   corta a bola no bordo inferior.
3. **Recalibrar o stereo** e `camera_alignment` depois de mover; repetir o
   protocolo de 0,5 m e o preflight.
4. Adicionar ao log da próxima sessão: contagem de detecções por auxiliar,
   rejeições do gate ATHENA e erro de reprojeção por frame. Hoje só temos
   `KT_src`/`PALM_valid`, que mostram a perda, mas não a causa.
5. Para o ground truth final, avaliar captura dedicada a 30 fps; os 6,2 Hz
   atuais são suficientes para inspeção, mas ruins para movimento rápido.
6. Sincronismo: usar o marcador 785 + frames do vídeo; o IMU precisa de
   investigação separada antes de ser usado como referência de palma.
7. Só considerar trials com par alto para treinar pose; registrar a flag de
   qualidade junto com o trial.
