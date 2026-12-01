# Avaliação independente da sessão teste de 01/12/2026 (3 eletrodos, multicâmera, IMUs)

**Data:** 01/12/2026 · **Agente:** Claude · **Sessão:** `gravacao_MEMI_S01_s1_20261201_151734`
**Escopo:** revisar, com análise própria dos arquivos gravados, as conclusões de
`SESSAO_TESTE_3ELETRODOS_20261201.md` (DSH) sobre taxa do ground truth, cobertura
do par aux0/aux1, posicionamento das câmeras, calibração estéreo e IMUs.
Nada do paradigma foi alterado. Scripts: `scripts/analise_sessao_0112/`.
Saídas (não versionadas): `outputs/visao/avaliacao_151734_claude/`.

## Resumo

1. **Os 6,2 Hz não vêm das câmeras nem principalmente da gravação dos 3 vídeos.**
   Tudo (3 vídeos, KT, esqueleto do Kinect e até o IMU) é amostrado dentro de um
   único laço serial de tracking que roda a 6,2 Hz. A gravação dos vídeos custa
   ~19 ms dos ~156 ms por volta; tirá-la levaria a ~7–8 Hz, não a 30 Hz.
2. **A perda do par aux0/aux1 não é de enquadramento.** Offline, a mão do cue
   aparece nas duas auxiliares em ~75% dos quadros da ME, quase nunca perto da
   borda (<1%), e isso é igual nos trials “ruins” (par online <20%) e nos “bons”.
   A causa dominante é **a calibração estéreo salva (19/11) não bater com a
   geometria das câmeras de hoje**, somada à troca de identidade da mão.
3. **A calibração estéreo está inválida para esta sessão.** Erro de reprojeção
   do par na melhor combinação de mãos: mediana 23,7 px (gate do paradigma =
   20 px; em 30/11 era ~2 px). A palma triangulada sai deformada (punho→MCP do
   indicador 3,6 cm; real ~9–10 cm). O `KT_src=1` desta sessão não deve ser
   usado como verdade métrica.
4. **IMUs: não há dado de IMU em nenhum dos 100 trials.** O IMU esquerdo nunca
   foi lido (o comando não tinha `--imu-portas 4210,4211`; o padrão é só 4210).
   O direito parou de chegar aos 478 s, 9 s depois da calibração de origem,
   bem quando os trials começaram. Enquanto funcionou, o yaw derivou
   **4,5°/min** com a mão parada (excessivo); roll/pitch estáveis (DP 0,2°).
5. **Validade:** a sessão vale como **teste técnico** (EEG + marcadores + vídeo
   bruto sincronizados, protocolo completo). **Não vale como ground truth de
   pose** nem como dado de IMU. Os vídeos brutos podem ser reaproveitados se a
   geometria do dia puder ser recuperada (ver “Recuperação”).

## 1. Taxa do ground truth

| Medida | Valor |
|---|---:|
| Vídeo (3 vistas, mesmo instante) | 6,23 Hz; dt p5/p50/p95/máx = 110/156/203/516 ms |
| CSV de movimento | 30,0 Hz de linhas, mas **80% repetidas**; KT muda a 6,1 Hz |
| CSV de corpo (Kinect) | 30,0 Hz de linhas; punho muda a 6,1 Hz |
| IMU direito no CSV | muda a 5,9 Hz (o receptor recebe ~55–62 Hz) |
| Taxa por fase | ME 6,4 · MI 7,1 · baseline 5,8 Hz (pouco depende da fase) |

O `TrackingThread._loop_kinect` faz, em série e em thread Python: lê o Kinect,
lê aux0 e aux1, roda MediaPipe Hands em cada auxiliar e no RGB do Kinect, Pose
(gate ATHENA) a cada 3 quadros, grava os 3 vídeos, calcula profundidade/IK,
desenha o overlay e só então publica KT, esqueleto e IMU. O escritor do CSV a
30 Hz só repete o último valor.

Benchmark das etapas pesadas com quadros reais, neste PC, sem concorrência
(`benchmark_loop.py`):

| Etapa | ms (mediana) |
|---|---:|
| MediaPipe Hands 720p (×2 auxiliares) | 18,1 cada |
| MediaPipe Hands Kinect (ROI 900×600) | 18,1 |
| Pose lite 720p (2 vistas a cada 3 quadros) | 12,2 (≈8,1 por volta) |
| Gravação mp4v 1080p + 2×720p | 9,7 + 2×4,8 = 19,3 |
| **Soma das etapas medidas** | **83 ms (12 Hz)**; sem gravar vídeo 64 ms (15,6 Hz) |

O resto (~70 ms) é SDK do Kinect, mapeamento cor↔profundidade, desenho e
disputa de GIL com a interface Qt, o EEG e os receptores. A fumaça das 14:57
(só Kinect, sem auxiliares) rodou a 15 Hz. Conclusão: **o gargalo é a
arquitetura (aquisição acoplada ao processamento), não o número de vídeos.**

**Como chegar à taxa-alvo (≥30 Hz no ground truth):**

- Separar **captura** de **processamento**: um processo por câmera gravando a
  30 fps nativos (MJPEG da própria webcam sem decodificar/recodificar, ex.
  ffmpeg dshow `-c copy`), com timestamp de captura por quadro.
- Esqueleto do Kinect e IMUs gravados em **threads/processos próprios** na taxa
  nativa (30 Hz e ~60 Hz, com o `timestamp_us` do ESP32).
- Pose 3D (par/3 vistas, HandMVNet) calculada **offline** a 30 Hz sobre os
  vídeos brutos. O tracking online fica só para o que precisa ser online
  (onset, overlay), podendo continuar a ~6–10 Hz.
- Conferir barramento: Kinect v2 precisa de controlador USB 3 dedicado; as
  webcams em outro controlador.

## 2. Cobertura e perdas por câmera

Detecção offline com MediaPipe Hands (mesmo limiar 0,5) nos 13.801 quadros de
cada auxiliar (`detecta_maos_videos.py`, `cobertura_mao_cue.py`). Como o rótulo
L/R do MediaPipe nas auxiliares é instável, a mão do cue foi identificada por
movimento (a mão parada forma um aglomerado fixo).

| Média por trial (ME) | aux0 | aux1 |
|---|---:|---:|
| ≥1 mão detectada | 99% | 99% |
| as 2 mãos detectadas | 84% | 80% |
| mão do cue visível | 89% | 82% |
| mão do cue a <10% da borda | 0,8% | 0,1% |
| rótulo L/R do MediaPipe coerente com o cue | 60% | 57% |

- Mão do cue visível **nas duas** auxiliares: **74,9%** dos quadros da ME, contra
  **43,8%** de par online.
- Trials com par online <20% (n = 31) vs. ≥80%: visível nas duas 70% vs. 74%;
  perto da borda 2,7% vs. 0%. **Visibilidade e enquadramento quase não mudam
  entre trials bons e ruins** (correlação com o par online ≈ 0,1).
- A variável que mais acompanha o par online é a coerência do rótulo L/R
  (r = 0,36 e 0,46); o rótulo fica invertido o trial inteiro em ~28/100 trials
  por câmera, e o paradigma emitiu o marcador 797 (detector viu o lado oposto)
  em 65 de 108 trials.
- Oclusão real existe, mas é minoria: a mão do cue some de uma das vistas em
  11–18% dos quadros (ex.: garrafa à frente da mão direita na aux0).
- O trial 36 “bom” e o 24 “ruim” do relatório do DSH: na minha contagem (só
  trials não-prática) os dois têm a mão visível nas duas vistas em 75–88% dos
  quadros e longe da borda. A diferença de par entre trials é, na maior parte,
  aleatória em torno do gate de 20 px (ver §4), não de posição no quadro.

## 3. Reposicionar a 30–45° ou adicionar câmeras?

- Pela calibração salva (que não confere com hoje, então é só indicativo), as
  auxiliares já ficavam a 32° (aux0) e 40° (aux1) acima do plano da mesa, com
  68° entre as linhas de visada. Subir para 30–45° sozinho **não resolve** o que
  os dados mostram: a perda não é de borda.
- O que resolve oclusão é **redundância de vistas**. Com perda de ~15% por
  câmera, 2 vistas dão ~75% de quadros com par; com 3 vistas e exigência de 2,
  ~94%; com 4, ~99% (supondo perdas independentes).
- **O RGB do Kinect já é uma terceira vista calibrada** (o código tem
  `triangulate_three_views`). Usá-lo na triangulação offline é o ganho mais
  barato. Uma 4ª câmera alta e frontal (≈45–60° de elevação, olhando a mesa de
  cima) cobre a mão quando ela entra atrás da garrafa ou da bola.
- Arranjo sugerido: Kinect frontal; aux0 e aux1 à frente-esquerda e
  à frente-direita (~45° de azimute, 35–45° de elevação), cada uma do **lado
  oposto** ao objeto que ocluiria a mão daquele lado; 4ª câmera opcional acima.
  Nenhuma câmera atrás de um objeto em relação à mão que o pega.
- Mais importante que a posição: **calibrar as auxiliares entre si** (tabuleiro
  visto pelas duas ao mesmo tempo) e não só cada uma contra o Kinect, e
  **identificar a mão pela geometria** (lado 3D do corpo/punho do Pose) em vez
  do rótulo L/R do MediaPipe.

## 4. Calibração estéreo

Arquivos usados na sessão: `stereo_calibration.npz` (aux0, SIGMA) e
`stereo_calibration_aux1.npz` (aux1, Trust), ambos de **19/11/2026**.

| Indicador (arquivo) | aux0 | aux1 |
|---|---:|---:|
| RMS estéreo | 1,70 px | 1,31 px |
| RMS por pose (mediana / máx) | 3,4 / 8,5 px | 2,5 / 5,7 px |
| Distorção k1, k2, k3 | −0,38, 0,18, −0,07 | 0,19, **−1,25**, **1,47** |

Já no arquivo há sinais de calibração fraca: poses com 6–8 px e coeficientes
de distorção da aux1 instáveis (k2/k3 grandes e de sinais opostos = pouca
cobertura do tabuleiro nas bordas). O par aux0↔aux1 é obtido compondo as duas
calibrações com o Kinect, o que soma os erros.

**Medido na própria sessão** (`par_offline_todas_combinacoes.py`): triangulando
todas as combinações de mãos detectadas em cada quadro, com o mesmo cálculo do
paradigma:

| Indicador | Valor |
|---|---:|
| Reprojeção do par, melhor combinação (ME), p25/p50/p75 | 8,2 / **23,7** / 63,7 px |
| Quadros da ME com alguma mão ≤20 px (teto do par online) | 45% |
| Quadros ≤5 px | 9% |
| Mão direita: par offline / online | 47% / 47% |
| Mão esquerda: par offline / online | **3% / 40%** |
| Palma triangulada (ossos 0–5 / 0–17 / 5–17) | 3,6 / 7,0 / 4,9 cm (real ~9–10 / ~8 / ~7–8) |

Testei as quatro convenções de espelhamento: a dos vídeos como gravados é a
melhor, então não é erro de convenção. Em 30/11 a mesma calibração dava
reprojeção mediana de 2,0/1,7 px. Interpretação: **a geometria das câmeras
mudou depois da calibração** (ou a calibração não generaliza para o volume
da mão). O par online ficou em ~45% porque os erros ficam em torno do gate de
20 px: o que passa ou não passa é praticamente sorte, daí a variação grande
de trial a trial. Na mão esquerda o par online (40%) é maior do que o offline
consistente (3%), o que indica que parte do `KT_src=1` dos trials de mão
esquerda pode ser outra mão ou um ponto mal triangulado.

**Recalibrar é obrigatório**, e com critério de aceite medido em mãos:
reprojeção do par ≤3–4 px em >80% dos quadros e palma com dimensões plausíveis.
Os scripts deste relatório servem como QC pós-sessão.

## 5. IMUs (direita e esquerda)

| Item | Resultado |
|---|---|
| IMU esquerdo (porta 4211) | **nunca lido**: `IMU_L_*` = NaN em 100% da sessão. O comando não passou `--imu-portas 4210,4211` e o padrão do paradigma é `4210`. O `meta.imu_calibracao` só mediu a 4210. |
| IMU direito (porta 4210) | válido de 14 s a **478 s**, depois só 5 s (748–753 s). Parou 9 s após o fim da calibração de origem (469 s). **0 de 100 trials** com IMU. |
| Taxa no CSV | ~6 Hz (amostrado no laço de tracking); o sinal nativo não é gravado. |
| Deriva de yaw (olhos fechados, mão parada) | **+4,5°/min** (roll/pitch DP 0,2°). O bias medido no início previa 1–2°/min. Nos primeiros 7 min o yaw subiu de 0° para 36°. |
| Flag `IMU_L_valid` | vale 1 em 19% das linhas sem nenhum dado esquerdo: inconsistência de log. |

Não dá para avaliar compatibilidade direita×esquerda nem deriva relativa ao
vídeo nesta sessão: não há sobreposição de IMU com trials. O resultado do DSH
de “palma no IMU +610/+719 ms” também não é conclusivo, porque só havia o IMU
direito e amostrado a ~6 Hz.

Causa provável da queda do direito: o ESP32 ou o Wi-Fi (o mesmo ESP32 envia as
duas portas). Não há log do receptor para confirmar.

## Validade da aquisição

| Componente | Usável? |
|---|---|
| EEG + marcadores (protocolo, 100 trials, blocos, palmas) | Sim, como teste técnico (3 eletrodos) |
| Vídeos brutos das 3 vistas, sincronizados entre si | Sim, mas a 6,2 Hz |
| Par aux0/aux1 online (`KT_*`, `PALM_*`) como verdade de pose | **Não** (calibração inválida) |
| Kinect depth/esqueleto como verdade de pose da mão | Não (só posição grosseira) |
| IMUs | **Não** (esquerdo ausente; direito sem trials) |

**Recuperação possível:** reestimar a geometria do dia por autocalibração a
partir dos próprios vídeos (mãos/corpo nas 3 vistas + escala pelo tabuleiro ou
pelo Kinect). Tentei uma reestimativa simples por matriz essencial com as
palmas e ela foi degenerada (pontos quase coplanares); seria preciso bundle
adjustment com mais pontos (corpo inteiro e mesa). É trabalho de alguns dias e
só vale se a sessão tiver valor além do teste técnico. Recomendação: tratar a
sessão como teste e refazer.

## O que muda antes da próxima sessão

1. Comando com `--imu-portas 4210,4211` e checagem ao vivo dos dois lados;
   alarme quando um lado ficar >1 s sem pacote.
2. Recalibrar aux0, aux1 (e o par entre elas) **depois** de fixar as câmeras;
   não mexer depois da calibração; QC de reprojeção em mãos no preflight.
3. Usar o RGB do Kinect como 3ª vista na triangulação; considerar a 4ª câmera.
4. Separar captura (30 fps, um processo por câmera, IMU e esqueleto nativos) do
   processamento; pose 3D final offline.
5. Logar por quadro: detecções por câmera, rejeições do ATHENA, erro de
   reprojeção do par e qual vista/mão entrou.
6. Identificar a mão pela geometria (lado no 3D / punho do Pose), não pelo
   rótulo do MediaPipe.

## Reprodução

```powershell
.\.venv\Scripts\python.exe scripts\analise_sessao_0112\detecta_maos_videos.py --videos gravacoes\gravacao_MEMI_S01_s1_20261201_151734_videos --view aux0 --out outputs\visao\avaliacao_151734_claude
.\.venv\Scripts\python.exe scripts\analise_sessao_0112\detecta_maos_videos.py --videos gravacoes\gravacao_MEMI_S01_s1_20261201_151734_videos --view aux1 --out outputs\visao\avaliacao_151734_claude
.\.venv\Scripts\python.exe scripts\analise_sessao_0112\analisa_sessao.py
.\.venv\Scripts\python.exe scripts\analise_sessao_0112\cobertura_mao_cue.py
.\.venv\Scripts\python.exe scripts\analise_sessao_0112\par_offline_todas_combinacoes.py
.\.venv\Scripts\python.exe scripts\analise_sessao_0112\benchmark_loop.py
```

Observação: em `analisa_sessao.py`, a parte que projeta o esqueleto do Kinect
nas auxiliares não é confiável (o esqueleto está em *camera space* do SDK, não no
referencial óptico do RGB usado na calibração); as conclusões acima usam
apenas as partes de taxa, IMU e geometria desse script, e os outros scripts
para cobertura e calibração.

## Adendo (01/12, após retorno do usuário)

- **Calibração usada:** o SHA1 gravado no `meta` da sessão confere com os
  arquivos de 19/11 em `configs/calibracao/` (`stereo_calibration.npz`
  `46d624eb…`). Procurei calibrações estéreo mais recentes em
  `C:\mestradopy` (inclusive histórico do git), `C:\Users\Usuario` e `D:` (qualquer
  `.npz` com rotação/translação depois de 19/11): **não há**. As câmeras foram
  mexidas depois de 30/11, então a sessão rodou com calibração desatualizada.
  Para refazer o par offline com outra calibração:
  `par_offline_todas_combinacoes.py --cal-dir <pasta> --sufixo _novo`.
- **IMU direito:** o usuário encontrou o flat cable rompido no SDA. A deriva de
  +4,5°/min foi medida nesse sensor e pode estar inflada pela falha; repetir o
  teste estático de 10 min nos dois IMUs depois do reparo.
- **Reset de yaw híbrido (proposta):** sem magnetômetro o yaw sempre deriva; a
  correção tem de vir de uma referência externa. (a) Online, barato: re-zerar o
  yaw em cada repouso/home do trial (mão apoiada na mesa na mesma pose; ZUPT +
  “pose conhecida”), o que limita o erro a ~0,3–1° por trial de 14 s.
  (b) Offline: estimar o bias de yaw por trial com a orientação da palma vinda
  das câmeras (triangulação multivista a 30 fps) e corrigir o IMU com filtro
  complementar/Kalman; o IMU preenche as oclusões, as câmeras anulam a deriva.
  Para isso o IMU precisa ser gravado na taxa nativa com o `timestamp_us` do
  ESP32.
