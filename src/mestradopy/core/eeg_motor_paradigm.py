"""Paradigma EEG Execucao + Imaginacao Motora (ME/MI) - g.Nautilus + ground truth.

Programa 1 (gravacao offline). Um UNICO processo integra:

  1. Pipeline g.Pype: GNautilus 32 canais @ 500 Hz (ou Generator sintetico)
     -> Bandpass 1-30 Hz -> Notch 50/60 Hz -> RecordingMuxer -> CSV.
  2. Paradigma Qt (thread principal), protocolo 2.2-pose (4x4x4x2):
     [PREPARACAO ~10 min: EEG, calibracao do Kinect e teste de sinal; ESPACO
      inicia] -> [INSTRUCAO: slides + demo dos simbolos + --trials-teste
      trials de PRATICA (padrao 8; 789 + pratica=1; --sem-instrucoes pula)] ->
      [BASELINE 4 min: TELA DE INSTRUCAO (ESPAÇO inicia) + 2 min olhos
      ABERTOS, 2 min olhos FECHADOS (ordem de 01/12/2026; repouso ativo so'
      com --repouso-ativo > 0); BIP no INICIO e no FIM de cada etapa] ->
      3 palmas de sincronizacao -> calibracao de origem (10 s) -> contagem ->
      [4 BLOCOS de 25 trials; pausa entre eles + ESPACO + contagem 5-4-3-2-1]
      -> encerramento. Cancelar um trial (C) tambem passa pela contagem.
     SESSAO: 100 trials = 25 por classe x 4 classes. Cada participante faz
     2 sessoes (`--sessao {1,2}`) = 200 trials/participante; a sessao vai no
     JSON de metadados e no nome dos arquivos (gravacao_MEMI_<P>_s<N>_...).
     Cada trial tem 14 s:
       ME 4 s (cue no onset: garrafa a DIREITA ou bola a ESQUERDA da mesa +
         simbolo da MAO esquerda/direita; o participante EXECUTA
         alcance/preensao/hold)
         [BIPE AGUDO (880 Hz, o mesmo do onset da MI) no INICIO da ME --
          02/12/2026; --sem-bipe-inicio-me]
         [BIPE GRAVE (660 Hz) no FIM do hold da ME -- 01/12/2026]
       PAUSA 4 s (solta o objeto e descansa a mao; tela neutra)
       MI 4 s (BIPE sonoro no onset + tela neutra "AGORA IMAGINE";
         --mi-desenho pulsa o texto e --mi-auto-onset inicia o timer no onset
         do movimento -- ambos opt-in)
         [BIPE GRAVE (660 Hz) no FIM da MI -- 01/12/2026; --sem-bipe-fim]
       PAUSA 2 s (relaxa antes do proximo trial)
     Condicoes: 2 objetos x 2 maos = 4 (811 garrafa+direita, 812
     garrafa+esquerda, 813 bola+direita, 814 bola+esquerda). `caneta` saiu
     das condicoes ativas (815/816 continuam reservados como legado).
  3. Thread de tracking: reutiliza KinectHandTracker/CameraAlignment de
     kinect_imu_groundtruth (triangulacao stereo MediaPipe->3D + cadeia de
     fallback) e o ImuReceiver de imu.py (ESP32, UDP 4210),
     publicando no estado thread-safe, a cada frame: a posicao 3D da mao
     (landmark 9 = centro da palma, metros no frame do Kinect), roll/pitch/yaw
     do ESP32, a geometria do BRACO (ombro/cotovelo/punho + angulos, com
     cinematica inversa de elos rigidos), a ORIENTACAO DA PALMA e,
     opcionalmente (--video-real), o CLIPE do movimento em camera lenta.
     No protocolo 2.2-pose a pausa pos-ME e' uma PAUSA NEUTRA de 4 s
     (794), sem video real da mao; a animacao esquematica fica opcional
     (`--animacao-me`).

O CSV final tem: Time, EEG_Ch01..ChNN, KT_x_m, KT_y_m, KT_z_m,
IMU_L_* (11 colunas) + IMU_R_* (11 colunas) + IMU_hand, KTT_valid,
ARM_* (18 colunas), PALM_* (11 colunas), Marker.

OBS: EEG_ChNN sai em MICROVOLTS (uV). O no CountsToMicrovolts converte os
counts do ADC de 24 bits com a sensibilidade do aparelho (LSB =
sensibilidade/2**24 nV) e com a calibracao Factor/Offset de get_scaling();
use --sem-escala-uv se quiser os counts crus de volta.

KT_*  = mao 3D (landmark 9, m, frame Kinect; RELATIVO a origem),
IMU_* = DOIS MPU6050, um em cada mao (ver docs/IMU_DUPLO_ESP32_DESENHO.md):
        IMU_L_* = esquerda e IMU_R_* = direita, cada bloco com
        rpy (angulos do ESP32, RELATIVO a origem apos a calibracao) +
        acc_*_g (aceleracao BRUTA em g, o que o filtro de Kalman consome) +
        pos_*_m (posicao FUSIONADA acelerometro+cameras, m, relativa a origem) +
        valid + ZERO_lock_L/R (=1 quando a zeragem daquele lado esta ativa:
        camera valida + mao parada, bias corrigido e posicao/velocidade
        ancoradas na camera). Cada sensor tem o SEU bias e a SUA zeragem.
        IMU_hand = qual mao o trial estava executando (1 direita, 2 esquerda,
        0 desconhecido), a mesma convencao de KT_hand/ARM_side. Com UM so' IMU
        (sessao antiga ou bancada), o bloco preenchido e' o do lado ativo -- ou
        o lado declarado em `--imu-lado` quando a mao e' desconhecida -- e o
        outro lado sai NaN com valid=0,
KTT_valid = 1 se a medida 3D e do frame atual (0 = fallback/sem medida),
ARM_* = ombro/cotovelo/punho do esqueleto do SDK, corrigidos pela cinematica
        inversa de elos rigidos (ombro->cotovelo e cotovelo->punho constantes,
        calibrados na origem e guardados em arm_model.json), com angulo do
        cotovelo, elevacao/azimute do braco, elos efetivos e diagnostico da IK
        (ARM_ik: 0 = esqueleto cru sem modelo, 1 = IK com dobramento medido,
        2 = IK com dobramento de referencia, 3 = IK sem referencia;
        ARM_clamped: 1 = punho medido fora do alcance dos elos),
PALM_* = orientacao da palma pelo Kinect (normal do plano + direcao dos dedos,
        vetores unitarios, e angulos elev/azim/pitch/yaw). E independente do
        IMU: serve de referencia absoluta para a orientacao da mao (o IMU_*
        continua sendo a orientacao medida pelo ESP32 preso a mao).

Codigos de marcador (convensao BCI Competition IV 2a estendida):

  32766 = inicio da sessao           768 = inicio do trial (repouso/home)
  32765 = fim da sessao              769 = cue MAO ESQUERDA
  276   = baseline olhos abertos     770 = cue MAO DIREITA
  277   = baseline olhos fechados    811..814 = condicoes (objeto x mao):
  784   = baseline repouso ativo        811 garrafa+direita, 812 garrafa+esq,
  500/501 = inicio/fim da origem         813 bola+direita, 814 bola+esquerda
  778/779 = inicio/fim da ME             815/816 = LEGADO (caneta; nao sorteados)
  780/781 = inicio/fim da MI             782/783 = inicio/fim da PAUSA POS-MI
  790/791 = inicio/fim do bloco      792/793 = inicio/fim da PAUSA ENTRE
                                     BLOCOS (contagem + espera do ESPACO)
  794   = inicio da PAUSA pos-ME (4 s; nome legado: video em 0,5x)
  796 = TRIAL CANCELADO pelo experimentador
  789 = trial de PRATICA (instrucoes; TODOS os eventos da pratica levam pratica=1 no JSON)

Os codigos de mao (769/770), ME (778) e condicao (811-814) sao emitidos com
offsets de 50/100 ms no inicio do cue para nao colidirem na coluna Marker
(que guarda um codigo por amostra). Per-trial metadata (objeto, mao, bloco)
fica no JSON de eventos.

CONTROLE DA SESSAO (o que fazer quando algo da errado no meio do trial)
  ESPACO      encerra a espera/pausa atual (segue para a proxima etapa).
              Na PAUSA ENTRE BLOCOS sao DOIS ESPACOS: o 1o encurta a contagem
              (ou ja' esta' na tela "PRESSIONE ESPACO PARA CONTINUAR" quando o
              timer zera) e o 2o INICIA o proximo bloco -- o timer zerado NAO
              inicia o bloco sozinho;
  C           CANCELA o trial atual (marca 796 no CSV) e vai para o proximo;
  ESC         ABORTA a sessao: fecha CSV/JSON, imprime o resumo e sai;
  Ctrl+C      idem ESC (a saida e' garantida por os._exit, com tempo limite em
              cada parada -- nao trava mais, mesmo com a thread do Kinect presa).
  ESPACO/ESC/C valem GLOBALMENTE (o Windows inteiro; ver hotkeys.py): funcionam
  mesmo com a janela do Kinect/OpenCV na frente e com o foco, que era exatamente
  onde antes elas "morriam" e o trial nao andava. Com `--sem-hotkeys` elas
  voltam a valer so' na janela do Qt. Quando a sessao NAO esta em tela cheia
  aparece tambem o PAINEL DO EXPERIMENTADOR: janela pequena, SEMPRE NO TOPO, com
  os 3 botoes (pular / cancelar trial / abortar). A janela de video do Kinect
  virou OPCIONAL (`--sem-janela-tracking`) e nao fica mais "sempre na frente".

Uso tipico (g.Nautilus real, sempre com o .venv do projeto e no terminal do
VS Code - o g.Pype exige IDE suportada):
    .venv\\Scripts\\python.exe eeg_motor_paradigm.py --source gnautilus --sessao 1
    .venv\\Scripts\\python.exe eeg_motor_paradigm.py --impedancia  (checar antes)

Teste rapido sem hardware (1 bloco, 2 trials; a sessao vai no nome/JSON):
    python eeg_motor_paradigm.py --source generator --sessao 2 --blocos 1 \\
        --trials-por-bloco 2 --sem-preparacao --sem-instrucoes --sem-kinect \\
        --sem-janela-tracking --sem-painel-impedancia --sem-questionario
    python eeg_motor_paradigm.py --source generator --sem-kinect
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import queue
import random
import shutil
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import gpype as gp
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QImage, QKeySequence,
                           QPainter, QPainterPath, QPen, QPixmap, QPolygonF,
                           QShortcut)
from PySide6.QtWidgets import (QApplication, QLabel, QMainWindow, QPushButton,
                               QVBoxLayout, QWidget)
from gpype.backend.core.io_node import IONode

from gpype.common.constants import Constants
from imu import ImuBank, ImuReceiver, ImuWatchdog, parse_portas_imu
from body_joints_recorder import BodyJointsRecorder

# Ritual de CALIBRACAO DOS IMUs no inicio de cada sessao (item 101): aviso por
# participante + reset do ESP32 pela serial (luvas paradas) + conferencia do
# bias parado pelo UDP. O bias do giroscopio e' calibrado NO BOOT: medido em
# 21/10/2026 que boot com a luva em movimento deu -12,5 dps = 434 graus/min de
# deriva de yaw; reiniciando parado caiu para -0,20 graus/min.
import imu_reset

import hotkeys
# Taxa efetiva de EEG (02/12/2026): alarme + sidecar de tempo real.
import eeg_rate_monitor as taxa_eeg

try:
    import winsound

    def _beep(freq=880, ms=250):
        winsound.Beep(int(freq), int(ms))
except ImportError:  # fora do Windows
    def _beep(freq=880, ms=250):
        print(f"[beep] {freq} Hz por {ms} ms")


def _beep_async(freq=880, ms=250):
    """Beep numa thread propria -- `winsound.Beep` e' SINCRONO e bloquearia
    a thread do Qt exatamente no onset da MI (tela e marcadores
    atrasariam o ms do beep)."""
    threading.Thread(target=_beep, args=(int(freq), int(ms)),
                     daemon=True).start()

PORT_IN = gp.Constants.Defaults.PORT_IN
PORT_OUT = gp.Constants.Defaults.PORT_OUT

# =============================================================================
# Protocolo (constantes do experimento)
# =============================================================================
FS = 500.0                 # taxa de amostragem do g.Nautilus (Hz)
CHANNEL_COUNT = 32         # canais de EEG
FRAME_SIZE = 1             # amostras por frame (1 = marcador exato)
HOLD_SEC = 0.5             # duracao do codigo na coluna Marker (s)
# Taxa de amostragem do CSV de movimento (arquivo separado). O EEG fica em
# 500 Hz e as cameras entregam ~30 Hz: repetir as colunas de movimento em cada
# amostra de EEG era o maior consumidor de disco do projeto sem ganho de
# informacao (a banda do movimento e' ~15 Hz, logo 30 Hz basta).
MOTION_HZ = 30.0
# False = movimento em arquivo proprio (padrao, recomendado). True = movimento
# embutido no CSV do EEG (formato antigo, 74 colunas).
MOTION_IN_EEG_CSV = False
#: Versao do protocolo/arquivo. Gravada no JSON da sessao: se o protocolo
#: mudar, as sessoes antigas continuam identificaveis.
PROTOCOL_VERSION = "2.2-pose-4x4x4x2"
TRIALS_PER_CLASS = 25      # trials por classe EM CADA SESSAO
SESSIONS = 2               # sessoes por participante (`--sessao {1,2}`)

# --- Protocolo 2.2-pose (aquisicao de 27/11/2026) --------------------------
# Cada trial tem 14 s:
#   [ME 4 s: cue no onset, execucao de alcance/preensao/hold]
#   [PAUSA 4 s: solta o objeto e descansa a mao]
#   [MI 4 s: imagina o mesmo movimento; BIPE no onset]
#   [PAUSA 2 s: repouso antes do proximo trial]
# Sessao = 4 blocos x 25 trials = 100 trials (25 por classe x 4 classes).
HOME_SEC = 0.0
CUE_ME_SEC = 4.0
ANIM_SEC = 4.0              # pausa pos-ME (nao e' animacao no novo protocolo)
PAUSE_VIDEO_SEC = ANIM_SEC  # nome legado (`--video-sec`): pausa pos-ME
MI_SEC = 4.0
POST_MI_PAUSE_SEC = 2.0
TRIAL_SEC = (HOME_SEC + CUE_ME_SEC + ANIM_SEC + MI_SEC
             + POST_MI_PAUSE_SEC)                                   # 14 s
ANIM_FPS = 30.0                   # repintura da animacao esquematica

BLOCKS = 4                        # blocos por sessao
TRIALS_PER_BLOCK = 25             # trials por bloco (100 trials/sessao)
BLOCK_PAUSE_SEC = 0.0             # 0 = pausa INDETERMINADA: ESPACO inicia o bloco
BLOCK_PAUSE_MIN_SEC = 180.0       # limite inferior documentado quando >0 (3 min)
BLOCK_PAUSE_MAX_SEC = 300.0       # limite superior documentado quando >0 (5 min)
#: Pausa entre blocos (relato de 21/10/2026): a contagem e' so' o tempo de
#: DESCANSO do participante. Ao zerar -- ou quando o ESPACO a encurta -- a tela
#: PARA em "PRESSIONE ESPACO PARA CONTINUAR" e o proximo bloco so' comeca com um
#: ESPACO NOVO do experimentador (antes o bloco comecava sozinho no fim do
#: timer, sem ninguem confirmar).
PAUSE_CONFIRM_TEXT = "PRESSIONE ESPACO PARA CONTINUAR"
#: Dica da contagem em andamento (deixa claro que o ESPACO ainda nao inicia).
PAUSE_SKIP_HINT = "(ESPACO encurta a contagem)"
#: Tempo minimo na tela de confirmacao antes de aceitar o ESPACO. Um toque
#: FISICO chega ao controlador DUAS vezes (atalho do Qt + vigia global de
#: `hotkeys.py`); sem esta folga o MESMO ESPACO que encerra a contagem
#: confirmaria o inicio do bloco (auto-continue de volta pela porta dos fundos).
PAUSE_CONFIRM_DWELL_SEC = 0.4
BASELINE_EYES_OPEN_SEC = 120.0    # baseline: 2 min olhos abertos
BASELINE_EYES_CLOSED_SEC = 120.0  # baseline: 2 min olhos fechados
BASELINE_REST_SEC = 0.0           # baseline: repouso ativo DESLIGADO (01/12/2026;
                                  # --repouso-ativo 60 religa). As pausas de 4 s e
                                  # 2 s de cada trial ja' dao a referencia de repouso.

SLOWMO_SPEED = 0.5                # camera lenta (LEGADO: so' com --video-real)
SLOWMO_CAPTURE_FPS = 30.0         # taxa de captura dos quadros do video
SLOWMO_BUFFER_SEC = 4.0           # buffer circular de quadros (s) - PRECISA
                                  # cobrir: (ate' o fim da ME) + SLOWMO_SPAN_SEC
                                  # quando o clipe e' ancorado no ONSET. Com o
                                  # onset ~0,3-1,5 s apos a cue e a pausa
                                  # comecando a 8 s, [onset, onset+1 s] cabe em
                                  # [pedido-4 s, pedido]. RAM: 4 s x 30 fps x
                                  # 640x360x3 B ~ 83 MB.
SLOWMO_SPAN_SEC = 1.0             # trecho do movimento mostrado (s reais)
SLOWMO_END_LAG_SEC = 1.0          # ignora o fim da ME (mao ja parada)
#: Trajetoria do punho desenhada sobre o clipe: o historico recebe a posicao de
#: QUALQUER fonte (depth do Kinect, esqueleto do SDK, triangulacao) e de
#: QUALQUER lado; quando a fonte alterna ou a mao troca, o caminho salta dezenas
#: de cm entre dois quadros e a polilinha vira um zigue-zague. NAO desenhar a
#: reta entre esses pontos: quebrar o caminho em TRECHOS.
#: Motivo (trial real de 21/10/2026): 47 saltos >10 cm na sessao (27 >25 cm);
#: na ME2 o KT_src alternou 2<->3 (depth <-> esqueleto) com saltos de 74-90 cm
#: e o video de priming mostrou a trajetoria "contorcida" (queixa do usuario).
TRAJ_MAX_PASSO_M = 0.15           # salto fisico maximo entre quadros (~30 Hz)
TRAJ_MAX_GAP_S = 0.5              # gap de tempo que quebra o trecho (mao perdida)
#: Deteccao do INICIO DO MOVIMENTO (onset) pela velocidade do punho 3D.
#: Motivo cientifico: o planejamento motor comeca 500-1000 ms ANTES do
#: movimento visivel (potencial de prontidao) e, ~500-350 ms antes, o cortex
#: pre-motor / area motora suplementar organizam a sequencia do movimento.
#: Por isso a janela de interesse do EEG deve comecar ~0,5 s ANTES do onset
#: detectado, e nao num instante fixo pos-cue:
#:     python sand_traj_treino.py --data ... --event-code 795 \
#:            --window-start-sec -0.5 --window-sec 2.0
MOVE_ONSET_SPEED_MPS = 0.030      # portao GROSSO de velocidade do punho (m/s)
MOVE_ONSET_CONSEC = 3             # amostras acima do limiar (~100 ms a 30 fps)
#: DESLOCAMENTO minimo DENTRO de `MOVE_ONSET_WINDOW_SEC` para aceitar o onset.
#: 3,5 cm em 0,45 s (~8 cm/s de velocidade media) e' movimento REAL: o alcance
#: do protocolo anda 15-25 cm. O criterio anterior (5 mm desde a cue, medido
#: amostra a amostra) estava no chao de ruido do punho 3D e disparava com a MAO
#: PARADA: medido na sessao de 21/10/2026 (mao apoiada, 30 Hz) o punho "anda"
#: 0,8 cm (p50) / 1,7 cm (p90) / 3,2 cm (max) em 0,3 s, e o criterio antigo
#: disparava 11 vezes em 6,2 s de mao parada. Efeito pratico: o clipe do priming
#: comecava 0,2-0,8 s ANTES do movimento (a mao ainda estava parada no video).
MOVE_ONSET_MIN_TRAVEL_M = 0.035   # 3,5 cm DENTRO da janela abaixo
MOVE_ONSET_WINDOW_SEC = 0.45      # janela do deslocamento (s)
MOVE_ONSET_SMOOTH = 3             # mediana movel (amostras) contra jitter
#: Landmark do MediaPipe Hands usado como posicao da mao (9 = centro da palma,
#: conforme a metodologia de aquisicao; 0 = pulso).
HAND_TRACK_LANDMARK = 9
#: Objetos ATIVOS do protocolo 2.0-pose (2 objetos x 2 maos = 4 classes).
#: `caneta` saiu do sorteio (815/816 ficam reservados como legado).
OBJECTS = ("garrafa", "bola")
#: Posicao FISICA dos objetos na mesa (nao muda com a mao que executa).
OBJECT_SIDE = {"garrafa": "direita", "bola": "esquerda"}
HANDS = ("esquerda", "direita")
#: As 4 classes na MESMA ordem dos codigos de condicao 811-814 (direita
#: antes de esquerda): garrafa+direita, garrafa+esquerda, bola+direita,
#: bola+esquerda.
CONDITIONS = tuple((obj, mao) for obj in OBJECTS
                   for mao in ("direita", "esquerda"))
TRIALS_PER_SESSION = TRIALS_PER_CLASS * len(CONDITIONS)      # 100
TRIALS_PER_PARTICIPANT = TRIALS_PER_SESSION * SESSIONS       # 200

REST_EYES_OPEN = BASELINE_EYES_OPEN_SEC
REST_EYES_CLOSED = BASELINE_EYES_CLOSED_SEC
COUNTDOWN = 5              # contagem regressiva antes do primeiro trial (s)
ORIGIN_CAL_SEC = 10.0      # duracao da calibracao de origem (s)
BEEP_LEAD_SEC = 0.0        # beep antes da cue (protocolo final: sem beep)
#: MI (19/10/2026): em vez do cue permanecer na tela (olhar para o estimulo
#: distrai a imaginacao), o ONSET da MI vem de um BIPE e a tela mostra
#: MI_TEXTO (neutra -- olhar para DENTRO).
MI_BEEP_FREQ = 880
MI_BEEP_MS = 250
#: Baseline (pedido do experimentador no trial real de 21/10/2026):
#:  - uma tela de INSTRUCAO antes de comecar (ordem: olhos FECHADOS e depois
#:    ABERTOS), com ESPACO para iniciar;
#:  - um BIP no INICIO e outro no FIM de CADA etapa do baseline.
#:    inicio = tom agudo (880 Hz), fim = tom mais grave (660 Hz) para o
#:    participante distinguir sem olhar a tela.
BASELINE_BEEP_INICIO_HZ = 880
BASELINE_BEEP_FIM_HZ = 660
BASELINE_BEEP_MS = 200
BASELINE_GAP_SEC = 0.6          # pausa entre o BIP de fim e o inicio da proxima
#: Bipe de FIM de fase (pedido do usuario em 01/12/2026): toca no fim do hold
#: da ME e no fim da imaginacao da MI. Tom mais grave que o de inicio (880 Hz),
#: o mesmo do fim de etapa do baseline. `--sem-bipe-fim` desliga.
FIM_FASE_BEEP_HZ = 660
FIM_FASE_BEEP_MS = 200
#: Contagem 5-4-3-2-1 antes de RETOMAR os trials (pedido de 01/12/2026):
#: depois do ESPACO que encerra a pausa entre blocos e depois de cancelar um
#: trial (C). Da' tempo ao participante de voltar a postura neutra.
RETOMADA_CONTAGEM_SEC = 5
#: Rotulos 10-20 da touca de 32 canais do g.Nautilus (ordem dos canais do
#: aparelho; C3 = Ch15, Cz = Ch16, C4 = Ch17). CONFERIR com a montagem
#: configurada no g.Nautilus/g.Recorder; `--rotulos-canais` sobrescreve.
#: Mapa CONFIRMADO da touca em 02/12/2026 (ditado + video + padrao g.tec 32;
#: docs/literature/MONTAGEM_32_ELETRODOS.md). A lista antiga nao tinha T8 e
#: terminava em O1/O2: do Ch18 em diante os nomes estavam deslocados. C4 =
#: Ch16 e Cz = Ch17 (conferido na touca pelo usuario, ao contrario do padrao
#: g.tec). Se os eletrodos
#: forem realocados, passe a montagem nova em --rotulos-canais.
NAUTILUS32_LABELS = (
    "FP1", "FP2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1",
    "FC2", "FC6", "T7", "C3", "C4", "Cz", "T8", "CP5", "CP1", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8", "PO7", "PO3", "PO4", "PO8", "Oz")
#: Leitura da impedancia na preparacao: o g.Nautilus devolve -10 (nao
#: medido) nas primeiras leituras; le em loop ate' chegar valor valido.
IMPEDANCE_READ_SEC = 6.0
#: Fase de sincronizacao EEG<->video: 3 palmas guiadas por BIPE. Cada BIPE
#: emite um marcador 785 no EEG; a palma correspondente aparece no Kinect e
#: nas auxiliares. Serve para medir o offset real entre os arquivos.
SYNC_PALMA_COUNT = 3
#: 02/12/2026 (piloto): 2 s entre palmas e nenhum aviso -> as 2 primeiras se
#: perderam ("foi muito rapido, nao deu pra entender"). Agora: tela de
#: instrucao com ESPACO do experimentador, depois CADA palma tem contagem
#: visivel 3-2-1 e o BIPE cai no "0" (o participante antecipa o instante).
SYNC_PALMA_DELAY_SEC = 3.0          # contagem visivel antes de CADA palma
SYNC_PALMA_INTERVAL_SEC = 1.0       # tela "PALMA!" depois do bipe
SYNC_PALMA_INSTRUCAO = (
    "SINCRONIZAÇÃO: 3 PALMAS\n\n"
    "Abra os olhos e deixe as mãos à frente do corpo,\n"
    "visíveis para as câmeras.\n\n"
    "Vai aparecer uma contagem 3 - 2 - 1.\n"
    "No BIPE, bata UMA palma forte.\n\n"
    "(experimentador: ESPAÇO começa)")
BASELINE_INSTRUCAO = (
    "A SEGUIR: CALIBRAÇÃO DE OLHOS ABERTOS E DEPOIS FECHADOS.\n\n"
    "Quando clicar ESPAÇO vamos começar.\n\n"
    "O BIP indicará o INÍCIO e o FINAL de cada etapa: 2 min de olhos "
    "ABERTOS (olhando o ponto) e depois 2 min de olhos FECHADOS.\n\n"
    "ESPAÇO para começar")
MI_TEXTO = "AGORA IMAGINE"
ITI_MIN_SEC = 0.0          # sem ITI: o repouso do proximo trial e' a pausa
ITI_MAX_SEC = 0.0
#: Vigia do link EEG (#15): sem amostras novas por este tempo = link perdido.
LINK_TIMEOUT_SEC = 1.5
#: Painel de impedancias da preparacao (#23/#24): limite de contato bom (kOhm)
#: e intervalo entre medicoes (s).
IMPEDANCE_LIMIT_KOHM = 50.0
IMPEDANCE_PERIOD_S = 1.5

#: Codigos de marcador (coluna Marker do CSV).
CODE_SESSION = 32766
CODE_SESSION_END = 32765
CODE_EYES_OPEN = 276
CODE_EYES_CLOSED = 277
CODE_BASELINE_REST = 784
#: BIPE de sincronizacao (palma): o marcador e' emitido no mesmo instante do
#: bipe. O EEG, o IMU (accel/gyro) e o video da palma usam esse instante como
#: referencia para medir o offset entre os arquivos.
CODE_SYNC_CLAP = 785
CODE_TRIAL = 768
CODE_ORIGIN_START = 500
CODE_ORIGIN_END = 501
CODE_ME_START = 778
CODE_ME_END = 779
CODE_MI_START = 780
CODE_MI_END = 781
#: Inicio/fim da pausa de 2 s depois da MI (protocolo 2.2-pose).
CODE_POS_MI_PAUSE_START = 782
CODE_POS_MI_PAUSE_END = 783
CODE_BLOCK_START = 790
CODE_BLOCK_END = 791
CODE_PAUSE_START = 792
CODE_PAUSE_END = 793
#: Inicio da ANIMACAO ESQUEMATICA da trajetoria (4 s) que substitui o video
#: real no protocolo 2.0-pose. Mantem o codigo 794 do protocolo anterior para
#: que as analises que recortam [794, 780) continuem funcionando.
CODE_ANIM_START = 794
#: Inicio da ANIMACAO DA MI baseada na trajetoria REAL da ME (8 s).
#: Novo codigo para distinguir da animacao pos-ME (794) e permitir analises
#: especificas da imaginacao com trajetoria real.
CODE_MI_ANIM_START = 798
#: Fim da ANIMACAO DA MI baseada na trajetoria REAL da ME.
CODE_MI_ANIM_END = 799
#: Nome legado do MESMO codigo (video em camera lenta, --video-real).
CODE_SLOWMO_START = CODE_ANIM_START
#: INICIO DO MOVIMENTO (onset) detectado pelo Kinect durante a ME. Usado para
#: ancorar a janela de EEG 0,5 s ANTES do movimento (planejamento motor) e o
#: clipe do priming no inicio real do movimento.
CODE_MOVE_ONSET = 795
#: Trial DESCARTADO pelo experimentador (tecla C ou botao "Cancelar trial"):
#: o trial em andamento e' abandonado e o sorteio segue do proximo. Fica no CSV
#: para a analise poder excluir a trial em vez de descobrir-la pelo buraco no
#: tempo. NAO e' falha do participante: e' decisao do experimentador (tosse,
#: eletrodo, movimento errado, etc.).
CODE_TRIAL_CANCEL = 796
#: Trial de PRATICA (instrucoes, antes da sessao real): nao conta no balanco.
#: Todos os eventos de uma pratica tambem levam `pratica=1` no JSON.
CODE_TRIAL_PRACTICE = 789
#: O detector de maos (MediaPipe) viu o lado OPOSTO ao cue durante a trial. A
#: mao publicada CONTINUA sendo a do cue (nunca troca no meio), mas o lado
#: gravado em KT_hand/IMU_hand/ARM_side veio do CUE e nao do rotulo: este
#: marcador e' o unico rastro de que a medida daquele trecho pode ser da outra
#: mao (bug relatado em 21/10/2026 -- "o Kinect trocou a mao no meio do video").
#: Emitido UMA vez por trial, no primeiro quadro discordante; o JSON de eventos
#: leva `lado_cue`, `lado_detector` e `quadros` (quantos quadros discordaram).
CODE_HAND_SIDE_FLAG = 797
#: Vigia do link (#15): queda/retorno da entrega de amostras do amplificador.
CODE_LINK_LOST = 899
CODE_LINK_OK = 898
#: Taxa efetiva de EEG (02/12/2026): so' nas TRANSICOES de estado. 895 = taxa
#: abaixo do nominal (campo `estado` do JSON: AVISO < 95%, ALERTA < 90%);
#: 894 = voltou ao normal. O trecho entre os dois teve PERDA de amostras.
CODE_RATE_LOW = 895
CODE_RATE_OK = 894
#: Pausa do EXPERIMENTADOR no meio da sessao (P / Num0, 02/12/2026): a trial
#: interrompida leva 796 (motivo=pausa) e e' REPETIDA depois da pausa.
CODE_EXP_PAUSE_START = 786
CODE_EXP_PAUSE_END = 787
#: Vigia dos IMUs (01/12/2026): um lado ficou > 1 s sem pacote / voltou.
CODE_IMU_LOST = 897
CODE_IMU_OK = 896
#: Codigo da MAO (compativel com o dataset anterior: 769 esq / 770 dir)
CODE_HAND = {"esquerda": 769, "direita": 770}
#: Codigo da CONDICAO (objeto x mao), emitido ~100 ms depois do codigo da mao
#: para nao colidir na coluna Marker (um codigo por amostra).
#: Protocolo 2.0-pose: 4 classes (2 objetos x 2 maos), codigos 811-814.
CODE_CONDITION = {
    ("garrafa", "direita"): 811,
    ("garrafa", "esquerda"): 812,
    ("bola", "direita"): 813,
    ("bola", "esquerda"): 814,
}
#: Mapeamento LEGADO de `caneta` (nao entra no sorteio nem em OBJECTS). Fica
#: registrado para ler sessoes antigas e para nao reutilizar 815/816.
CODE_CONDITION_LEGACY = {
    ("caneta", "direita"): 815,
    ("caneta", "esquerda"): 816,
}
CODE_NAMES = {
    CODE_SESSION: "inicio da sessao",
    CODE_SESSION_END: "fim da sessao",
    CODE_EYES_OPEN: "baseline olhos abertos",
    CODE_EYES_CLOSED: "baseline olhos fechados",
    CODE_LINK_LOST: "LINK EEG PERDIDO (sem amostras novas)",
    CODE_LINK_OK: "link EEG recuperado",
    CODE_RATE_LOW: "TAXA EEG BAIXA (estado no JSON)",
    CODE_RATE_OK: "taxa EEG voltou ao normal",
    CODE_EXP_PAUSE_START: "pausa do experimentador (inicio)",
    CODE_EXP_PAUSE_END: "pausa do experimentador (fim)",
    CODE_IMU_LOST: "IMU sem pacote > 1 s (lado no JSON)",
    CODE_IMU_OK: "IMU voltou a mandar pacotes",
    CODE_MOVE_ONSET: "INICIO DO MOVIMENTO (onset detectado pelo Kinect)",
    CODE_TRIAL_CANCEL: "TRIAL CANCELADO pelo experimentador (descartado)",
    CODE_TRIAL_PRACTICE: "trial de PRATICA (instrucoes; nao conta na sessao)",
    CODE_HAND_SIDE_FLAG: "mao ativa do CUE mantida (detector viu o lado oposto)",
    CODE_BASELINE_REST: "baseline repouso ativo",
    CODE_SYNC_CLAP: "bipe de sincronizacao (palma; EEG+video+IMU)",
    CODE_TRIAL: "inicio do trial (repouso/home)",
    CODE_ORIGIN_START: "inicio calibracao de origem",
    CODE_ORIGIN_END: "fim calibracao de origem",
    CODE_ME_START: "inicio fase ME (execucao, 4 s)",
    CODE_ME_END: "fim ME (inicio da pausa pos-ME)",
    CODE_MI_START: "inicio fase MI (imaginacao, 4 s)",
    CODE_MI_END: "fim MI (inicio da pausa pos-MI)",
    CODE_POS_MI_PAUSE_START: "inicio pausa pos-MI (2 s)",
    CODE_POS_MI_PAUSE_END: "fim pausa pos-MI",
    CODE_BLOCK_START: "inicio do bloco",
    CODE_BLOCK_END: "fim do bloco",
    CODE_PAUSE_START: "inicio pausa entre blocos",
    CODE_PAUSE_END: "fim pausa entre blocos",
    CODE_ANIM_START: "inicio da pausa pos-ME (4 s; 794 legado de animacao/video)",
    CODE_MI_ANIM_START: "inicio animacao MI com trajetoria real da ME (8 s)",
    CODE_MI_ANIM_END: "fim animacao MI com trajetoria real da ME",
    769: "cue mao esquerda",
    770: "cue mao direita",
    811: "condicao garrafa + mao direita",
    812: "condicao garrafa + mao esquerda",
    813: "condicao bola + mao direita",
    814: "condicao bola + mao esquerda",
    815: "LEGADO condicao caneta + mao direita (nao sorteada)",
    816: "LEGADO condicao caneta + mao esquerda (nao sorteada)",
}

# Estados de fase compartilhados com a thread de tracking.
PHASE_IDLE = ""
PHASE_ORIGIN = "origem"
PHASE_HOME = "home"
PHASE_ME = "ME"
PHASE_ANIM = "animacao"     # animacao esquematica (protocolo 2.0-pose)
PHASE_VIDEO = "video"       # LEGADO: video real em camera lenta (--video-real)
PHASE_MI = "MI"

CUE_LABELS = {
    "esquerda": "Mao ESQUERDA",
    "direita": "Mao DIREITA",
    "circulo": "AMBAS as maos",
    "nada": "",
}


def planejamento_protocolo():
    """Resumo numerico do protocolo 2.0-pose (autoteste e metadados)."""
    return {
        "protocolo_versao": PROTOCOL_VERSION,
        "classes": len(CONDITIONS),
        "objetos": list(OBJECTS),
        "maos": list(HANDS),
        "trials_por_classe_por_sessao": TRIALS_PER_CLASS,
        "trials_por_sessao": TRIALS_PER_SESSION,
        "sessoes_por_participante": SESSIONS,
        "trials_por_participante": TRIALS_PER_PARTICIPANT,
        "blocos_por_sessao": BLOCKS,
        "trials_por_bloco": TRIALS_PER_BLOCK,
        "trial_sec": TRIAL_SEC,
        "home_sec": HOME_SEC,
        "me_sec": CUE_ME_SEC,
        "pausa_me_sec": ANIM_SEC,
        "mi_sec": MI_SEC,
        "pausa_pos_mi_sec": POST_MI_PAUSE_SEC,
        "pausa_bloco_sec": BLOCK_PAUSE_SEC,
    }


def validar_planejamento():
    """Confere as somas do protocolo; devolve o resumo ou levanta ValueError.

    Autoteste: 25 trials/classe x 4 classes = 100/sessao; 4 blocos x 25 = 100;
    2 sessoes x 100 = 200/participante; trial de 14 s (4 ME + 4 pausa +
    4 MI + 2 pausa).
    """
    plano = planejamento_protocolo()
    if plano["trials_por_classe_por_sessao"] * plano["classes"] \
            != plano["trials_por_sessao"]:
        raise ValueError(f"trials por sessao inconsistente: {plano}")
    if plano["blocos_por_sessao"] * plano["trials_por_bloco"] \
            != plano["trials_por_sessao"]:
        raise ValueError(f"blocos x trials/bloco inconsistente: {plano}")
    if plano["trials_por_sessao"] * plano["sessoes_por_participante"] \
            != plano["trials_por_participante"]:
        raise ValueError(f"total por participante inconsistente: {plano}")
    total = (plano["home_sec"] + plano["me_sec"] + plano["pausa_me_sec"]
             + plano["mi_sec"] + plano["pausa_pos_mi_sec"])
    if abs(total - plano["trial_sec"]) > 1e-9:
        raise ValueError(f"duracao do trial inconsistente: {plano}")
    return plano

# ---------------------------------------------------------------------------
# Colunas de movimento anexadas ao CSV (ordem = ordem no CSV).
# Ordem: KT (3) + bloco do IMU de cada lado (11 + 11) + IMU_hand (1) +
# KTT_valid (1) + ARM_* (18) + PALM_* (11) + KT_hand/KT_src/KT_onset (3).
# ---------------------------------------------------------------------------
KT_COLUMNS = ["KT_x_m", "KT_y_m", "KT_z_m"]
def _imu_block(sufixo):
    """Colunas do bloco de UM lado (11), na ordem em que a linha e' montada.

    orientacao (rpy, graus, relativa a origem) -> aceleracao BRUTA (g) ->
    posicao fusionada (m, relativa a origem) -> validade -> zeragem.

    A aceleracao bruta passou a ser gravada porque e' ela que o filtro de Kalman
    do tempo real consome (m/s^2 apos rodar para o referencial da origem); sem
    ela nao daria para validar/reprocessar o filtro offline no dado real.
    """
    return [
        f"IMU_{sufixo}_roll_deg", f"IMU_{sufixo}_pitch_deg",
        f"IMU_{sufixo}_yaw_deg",
        f"IMU_{sufixo}_acc_x_g", f"IMU_{sufixo}_acc_y_g", f"IMU_{sufixo}_acc_z_g",
        f"IMU_{sufixo}_pos_x_m", f"IMU_{sufixo}_pos_y_m", f"IMU_{sufixo}_pos_z_m",
        f"IMU_{sufixo}_valid", f"ZERO_lock_{sufixo}",
    ]


#: DOIS IMUs (um por mao; ver docs/IMU_DUPLO_ESP32_DESENHO.md): um bloco por lado
#: ("L" = esquerda, "R" = direita) e `IMU_hand` dizendo QUAL lado o trial estava
#: executando (mesma convencao de ARM_side/KT_hand: 1 direita, 2 esquerda, 0
#: desconhecido). Cada sensor tem o seu bias e a sua zeragem, e o lado que nao
#: executa serve de referencia de repouso (taxa de falso movimento).
#: A posicao fusionada e' relativa a origem (como KT_*); a aceleracao e' a
#: BRUTA do MPU6050, em g.
IMU_COLUMNS = _imu_block("L") + _imu_block("R") + ["IMU_hand"]
# Braco com cinematica inversa de elos rigidos (ArmLinkModel em
# kinect_imu_groundtruth): juntas em metros RELATIVAS a origem + angulos
# articulares + comprimentos de elo efetivos + diagnostico da IK.
ARM_COLUMNS = [
    "ARM_shoulder_x_m", "ARM_shoulder_y_m", "ARM_shoulder_z_m",
    "ARM_elbow_x_m", "ARM_elbow_y_m", "ARM_elbow_z_m",
    "ARM_wrist_x_m", "ARM_wrist_y_m", "ARM_wrist_z_m",
    "ARM_elbow_angle_deg",     # interno no cotovelo: 180 = esticado
    "ARM_shoulder_elev_deg",   # elevacao do braco (ombro->cotovelo)
    "ARM_shoulder_azim_deg",   # azimute do braco no plano horizontal
    "ARM_upper_len_m",         # elo efetivo ombro->cotovelo
    "ARM_fore_len_m",          # elo efetivo cotovelo->punho
    "ARM_valid",               # 1 = geometria do braco do frame atual
    "ARM_ik",                  # 0 cru | 1 dobramento medido | 2 bend_ref | 3 sem ref
    "ARM_clamped",             # 1 = punho medido fora do alcance dos elos
    "ARM_side",                # 0 desconhecido | 1 direita | 2 esquerda
]
# Orientacao da palma medida pelo Kinect (independente do IMU): normal do
# plano da palma e direcao dos dedos (vetores unitarios em camera space).
PALM_COLUMNS = [
    "PALM_nx", "PALM_ny", "PALM_nz",        # normal (sinal para a camera)
    "PALM_dirx", "PALM_diry", "PALM_dirz",  # direcao dos dedos
    "PALM_elev_deg",   # +90 = palma virada para cima, -90 = para baixo
    "PALM_azim_deg",   # +90 = normal virada para a direita
    "PALM_pitch_deg",  # +90 = dedos apontando para cima
    "PALM_yaw_deg",    # +90 = dedos para a direita, 0 = dedos para frente
    "PALM_valid",
]
MOTION_COLUMNS = (KT_COLUMNS + IMU_COLUMNS + ["KTT_valid"]
                  + ARM_COLUMNS + PALM_COLUMNS
                  + ["KT_hand", "KT_src", "KT_onset"])
N_MOTION_COLS = len(MOTION_COLUMNS)
#: Codigo numerico da FONTE da posicao 3D (coluna KT_src), para a analise
#: saber se cada amostra veio de MEDIDA real (triangulacao/depth do Kinect ou
#: esqueleto do SDK) ou de ESTIMATIVA (modelo/ultima valida/nominal).
#: 0 = sem medida.
KT_SRC_CODE = {
    "triangulado": 1, "kinect": 2, "esqueletosdk": 3, "modelo3d": 4,
    "amostrada": 5, "ultima": 6, "nominal": 7, "imu": 8, "imuonly": 8,
}


def kt_src_code(source):
    """Traduz a string de origem ('triangulado_laptop', ...) para o codigo."""
    chave = str(source or "").split("_")[0].strip().lower().rstrip("!")
    return int(KT_SRC_CODE.get(chave, 0))

# Lado do braco a publicar, a partir do cue da trial. Sem lado definido
# (circulo = ambas as maos, repouso, calibracao) o lado e escolhido pela mao
# que estiver se movendo mais rapido (ver TrackingThread._fastest_side).
ARM_CUE_SIDE = {"esquerda": "left", "direita": "right"}
ARM_SIDE_CODE = {"left": 2, "right": 1}

# Tempo maximo para a webcam auxiliar abrir. cv2.VideoCapture pode bloquear
# dezenas de segundos com o barramento USB saturado (o Kinect v2 ocupa muita
# banda); sem este limite a thread de tracking inteira ficaria parada antes do
# loop, ou seja: sem KT_*, sem ARM_* e sem publicar o ESP32 no CSV, em
# silencio. Passado o tempo, a sessao segue SEM a segunda vista (stereo off).
AUX_OPEN_TIMEOUT_SEC = 20.0
# Distancia (m) acima da qual o punho medido (triangulado/MediaPipe) e
# considerado de OUTRA mao / medida ruim e o pulso do esqueleto prevalece.
# Protege a IK de receber um alvo impossivel quando a deteccao troca de mao.
ARM_WRIST_TRUST_M = 0.55
# Velocidade (m/s) minima para considerar um lado "em movimento" na escolha
# automatica da mao ativa quando a trial nao define lado (cue circulo/nada).
ARM_ACTIVE_SPEED_MPS = 0.05
#: Raio (px do RGB do Kinect) em que uma deteccao e' considerada a MESMA mao do
#: quadro anterior. 25 cm a ~1,3 m de distancia ~ 200 px: MAIOR que o tremor do
#: punho entre dois quadros (~10 px) e MENOR que a separacao tipica entre as duas
#: maos no quadro (~40-60 cm ~ 320-480 px). E' o que impede a troca de mao NO
#: MEIO da trial quando o rotulo do MediaPipe oscila entre quadros.
ANCORA_MAO_RAIO_PX = 200.0
#: Gate ATHENA no tracking ao vivo: rejeita uma deteccao auxiliar cujo punho
#: esteja a mais de N px dos punhos do Pose. Conservador para nao derrubar
#: a mao real; se filtrar tudo, o chamador mantem a deteccao original.
ATHENA_GATE_PX = 80.0
#: Tempo maximo (s) SEM deteccao para a ancora ainda valer. Passado isso a
#: proxima deteccao e' outra cena: a selecao volta a ser pelo rotulo do cue.
ANCORA_MAO_TIMEOUT_S = 1.0
#: Erro MEDIANO de reprojecao (px do Kinect) acima do qual a triangulacao
#: Kinect+webcam e' DESCARTADA. Dois casos legitimos sobem o erro: webcam
#: dessincronizada (~10-30 px no movimento rapido) e mao ERRADA casada entre as
#: duas cameras (os raios nao se cruzam: centenas de px). 40 px separa os dois
#: -- e, ao descartar, a medida cai no depth do Kinect (MESMO quadro) em vez de
#: publicar um 3D errado como se fosse medido.
TRI_MAX_ERRO_PX = 40.0
#: Erro maximo (px) para aceitar o par aux0<->aux1 como fonte PRIMARIA.
#: O par e' preferido quando as duas webcams veem a mao: na validacao de
#: deslocamento de 0,5 m ele teve trajetoria/rigidez melhores que o depth do
#: Kinect (CV robusto 2,2% vs 12,1%). Se o erro passar disso, cai para a
#: triangulacao Kinect+auxiliar e depois para depth/esqueleto.
TRI_PAIR_MAX_ERRO_PX = 20.0


def lado_publicado(lado_cue, lado_detector):
    """Lado da mao ATIVA a publicar (KT_hand/IMU_hand/ARM_side) + flag de aviso.

    REGRA DA TRIAL (bug de 21/10/2026): quem manda e' o CUE. O rotulo do
    detector e' uma classificacao de APARENCIA do quadro -- com as duas maos
    visiveis ele oscila (palma para baixo, oclusao, maos que se cruzam) e, como
    a escolha era refeita a cada quadro, o ponto rastreado passava para a OUTRA
    mao no meio da ME/video. O lado publicado passa a ser SEMPRE o do cue; o
    detector so' decide quando a trial NAO define lado (repouso, origem,
    calibracao -- `cue` vazio).

    Devolve (lado, flag): `lado` e' "left"/"right"/"" e `flag` = 1 quando o
    detector viu o lado oposto ao do cue (a amostra continua sendo publicada do
    lado do cue; a flag serve para a analise descartar/flagrar a trial).

        >>> lado_publicado("left", "right")
        ('left', 1)
        >>> lado_publicado("left", "left")
        ('left', 0)
        >>> lado_publicado("", "right")
        ('right', 0)
    """
    cue = lado_cue if lado_cue in ("left", "right") else ""
    detector = lado_detector if lado_detector in ("left", "right") else ""
    if cue:
        return cue, int(bool(detector) and detector != cue)
    return detector, 0
#: Periodo (ms) do tick que consome os HOTKEYS GLOBAIS (hotkeys.py) na thread do
#: Qt e atualiza o painel do experimentador. 50 ms = resposta instantanea para
#: quem aperta a tecla, e garante que haja bytecode Python rodando na thread
#: principal com frequencia suficiente para o Ctrl+C ser percebido.
HOTKEY_POLL_MS = 50
HOTKEY_REPEAT_GUARD_SEC = 0.30   # Qt + hotkey global podem disparar a MESMA tecla
#: Tempo MAXIMO (s) que o teardown de emergencia (ESC/Ctrl+C/botao ABORTAR)
#: espera as paradas "graciosas" (pipeline, gravador, IMU). Passado o limite, o
#: processo sai de qualquer forma: era exatamente isso que faltava quando o
#: Kinect/OpenCV deixava a thread presa e o programa nao morria.
ABORT_TEARDOWN_SEC = 5.0

# =============================================================================
# Estado compartilhado (thread de tracking <-> muxer/controlador Qt)
# =============================================================================
def _nan3():
    """Vetor 3D "sem medida" (NaN), usado nos campos do SharedState."""
    return np.full(3, np.nan)


class SharedState:
    """Estado thread-safe entre a thread de tracking e o resto do programa."""

    def __init__(self):
        self.lock = threading.Lock()
        self.phase = PHASE_IDLE          # PHASE_* : o overlay segue a fase
        self.cue = ""                    # tipo de cue atual (texto no overlay)
        self.message = ""                # mensagem livre no overlay
        # --- diagnostico de aquisicao ao vivo (#15 e #23/#24) ---
        self.link_ok = 1                 # 0 = sem amostras de EEG ha > 1.5 s
        self.link_text = ""              # motivo/idade da ultima perda
        self.rate_state = taxa_eeg.OK    # taxa efetiva: OK / AVISO / ALERTA
        self.rate_text = ""
        self.impedance_values = None     # ultima medida (kOhm por canal)
        self.impedance_text = ""         # tabela formatada (kOhm) p/ a tela
        self.motion = {                  # ultima medida publicada
            "x": np.nan, "y": np.nan, "z": np.nan,
            "roll": np.nan, "pitch": np.nan, "yaw": np.nan,
            "valid": 0, "src": "",
            "hand": 0, "src_code": 0, "onset": 0,
            "esp_ts_us": np.nan, "pc_time": np.nan,
            # --- fusao IMU + cameras (zeragem) ---
            "imu_pos": _nan3(), "imu_vel": np.nan, "zero_lock": 0,
            # --- braco (cinematica inversa de elos rigidos) ---
            "arm_shoulder": _nan3(), "arm_elbow": _nan3(), "arm_wrist": _nan3(),
            "arm_elbow_angle": np.nan, "arm_shoulder_elev": np.nan,
            "arm_shoulder_azim": np.nan,
            "arm_upper_len": np.nan, "arm_fore_len": np.nan,
            "arm_valid": 0, "arm_ik": 0, "arm_clamped": 0, "arm_side": 0,
            # --- orientacao da palma (Kinect) ---
            "palm_normal": _nan3(), "palm_dir": _nan3(),
            "palm_elev": np.nan, "palm_azim": np.nan,
            "palm_pitch": np.nan, "palm_yaw": np.nan, "palm_valid": 0,
        }
        # --- MI animation: trajectory from ME (t, pos) captured during ME ---
        self.mi_traj = None              # list of (t, np.array([x,y,z])) or None
        self.origin_xyz = None           # (x, y, z) absoluto da origem (m)
        self.origin_rpy = None           # (roll, pitch, yaw) da origem (deg)
        self.origin_ready = False
        self.origin_collect_until = None # monotonic ate quando coletar
        self._origin_samples = []
        # Elos do braco: coletados junto com a origem (mesmo periodo de 10 s).
        self.measure_arm = False
        self.arm_model_done = False
        self.arm_cue_side = ""           # lado do cue corrente ("left"/"right")
        # IK do braco: a thread de tracking informa se esta ligada e se ja
        # existe modelo de elos calibrado (arm_model.json).
        self.arm_ik_enabled = True
        self.arm_model_ready = False
        # Detalhes do modelo de elos publicado no JSON de eventos (L1/L2/lado).
        self.arm_model_info = {}
        # Video do movimento em camera lenta (priming visual da pausa):
        # o controlador PEDE o clipe ao fim da ME e o tracking publica os
        # quadros (ja duplicados para 0,5x) para a janela de estimulos tocar.
        self.video_frames = []
        self.video_ready = False
        self._video_pos = 0
        #: Duracao REAL (s) do trecho de movimento coberto por `video_frames`.
        #: O playback em 0,5x usa-a (ver _video_tick): sem ela o clipe seria
        #: tocado a 30 fps fixos e acabaria antes da pausa (tela congelada).
        self.video_dur = 0.0
        self.slowmo_request = None       # monotonic do pedido pendente
        self.quit_requested = False      # tecla 'q' no overlay
        # --- MI auto-iniciada pelo MOVIMENTO (--mi-auto-onset; #55) ---
        #: True = na fase MI o onset do movimento armena o timer da MI.
        self.mi_auto_onset = False
        #: Marca (com lock) de que um onset foi visto DURANTE a MI.
        self._mi_onset_pending = False

    # --------------------------------------------------------------- video
    def request_slowmo(self, destino=None):
        """Pede ao tracking o clipe do movimento executado (ao fim da ME).

        `destino` e' o caminho do arquivo onde o clipe sera' salvo (#7); None
        apenas toca o clipe na tela, sem gravar em disco.
        """
        with self.lock:
            self.video_frames = []
            self.video_ready = False
            self._video_pos = 0
            self.video_dur = 0.0
            self.slowmo_request = (time.monotonic(), destino)

    def take_slowmo_request(self):
        """Consome o pedido pendente: (monotonic, destino) ou None."""
        with self.lock:
            pedido = self.slowmo_request
            self.slowmo_request = None
            return pedido

    def publish_video(self, frames, duracao_real=None):
        """Publica o clipe pronto.

        `duracao_real` (s) e' o tempo de movimento coberto pelos quadros (o
        intervalo entre o 1o e o ultimo do buffer): e' ela que define a
        camera lenta de 0,5x no playback (ver _video_tick). None = desconhecida.
        """
        with self.lock:
            self.video_frames = list(frames)
            self.video_dur = float(duracao_real or 0.0)
            self.video_ready = True
            self._video_pos = 0

    def video_snapshot(self):
        """Copia dos quadros do clipe + duracao real, SEM consumir o clipe.

        O playback e' cronometrado pelo relogio (indice por tempo), entao nao
        pode consumir quadro-a-quadro: com buffer lento o clipe acabava em
        0,2-0,4 s e a janela congelava no ultimo quadro.
        """
        with self.lock:
            return list(self.video_frames), self.video_dur

    def take_video_frame(self):
        """Proximo quadro do clipe, ou None se acabou/ainda nao esta pronto."""
        with self.lock:
            if self._video_pos >= len(self.video_frames):
                return None
            frame = self.video_frames[self._video_pos]
            self._video_pos += 1
            return frame

    def clear_video(self):
        with self.lock:
            self.video_frames = []
            self.video_ready = False
            self._video_pos = 0
            self.video_dur = 0.0

    @property
    def needs_arm_calibration(self):
        """True quando a proxima calibracao de origem deve medir os elos."""
        with self.lock:
            return bool(self.arm_ik_enabled and not self.arm_model_ready)

    def set_phase(self, phase, cue=None, message=""):
        """Atualiza fase/cue. `cue=None` mantem o cue atual: a MI acontece
        logo apos a ME, com o simbolo ainda na tela, entao o lado escolhido para
        a publicacao do braco (arm_cue_side) deve persistir na MI."""
        with self.lock:
            self.phase = phase
            if cue is not None:
                self.cue = cue
                # `cue` e' a condicao COMPLETA ("bola_esquerda"): o lado da
                # mao e' o SUFIXO. Antes fazia ARM_CUE_SIDE.get(cue) direto,
                # que SEMPRE ficava vazio -> want_side nunca era aplicado e o
                # MediaPipe escolhia a mao "mais confiante" (via de regra a
                # direita): trials da esquerda gravavam a mao ERRADA, sem
                # trajetoria (bug da esquerda, 14/10/2026).
                self.arm_cue_side = ARM_CUE_SIDE.get(
                    str(cue).rsplit("_", 1)[-1], "")
            self.message = message

    def start_origin_collection(self, seconds, measure_arm=False):
        """Inicia a coleta da origem. `measure_arm` tambem calibra os elos do
        braco (a mao fica parada na mesa: e o momento ideal para a mediana)."""
        with self.lock:
            self.origin_ready = False
            self._origin_samples = []
            self._origin_fontes = {}
            self._origin_frames = 0
            self.origin_qc = None
            self.arm_model_done = False
            self.origin_collect_until = time.monotonic() + seconds
        self.measure_arm = bool(measure_arm)

    def finish_origin_collection(self, timeout=2.0):
        """Espera a thread de tracking resumir a origem coletada."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if self.origin_ready:
                    return True
            time.sleep(0.05)
        return False

    def publish_motion(self, **kwargs):
        with self.lock:
            self.motion.update(kwargs)

    def snapshot(self):
        with self.lock:
            return dict(self.motion), self.phase, self.cue, self.message

    def set_link_status(self, ok, text=""):
        """Publica o estado do link de EEG (usado pelo LinkWatchdog)."""
        with self.lock:
            self.link_ok = int(bool(ok))
            self.link_text = text

    def set_rate_status(self, estado, text=""):
        """Publica o estado da taxa efetiva de EEG (LinkWatchdog)."""
        with self.lock:
            self.rate_state = estado
            self.rate_text = text

    def alarme_aquisicao(self):
        """(nivel, texto) do alarme de EEG a mostrar, ou None."""
        with self.lock:
            if not self.link_ok:
                return (taxa_eeg.ALERTA, "LINK EEG PERDIDO")
            if self.rate_state != taxa_eeg.OK:
                return (self.rate_state, self.rate_text)
            return None

    def set_impedance(self, values, text=""):
        """Publica a ultima medida de impedancia (kOhm por canal)."""
        with self.lock:
            self.impedance_values = (None if values is None
                                     else [float(v) for v in values])
            self.impedance_text = text

    def set_mi_auto(self, ativo):
        """Liga/desliga a deteccao de onset DURANTE a MI (--mi-auto-onset)."""
        with self.lock:
            self.mi_auto_onset = bool(ativo)

    def mark_mi_onset(self):
        """A thread de tracking registra que o movimento comecou na MI."""
        with self.lock:
            self._mi_onset_pending = True

    def take_mi_onset(self):
        """Consome a marca de onset da MI (True uma unica vez)."""
        with self.lock:
            visto = self._mi_onset_pending
            self._mi_onset_pending = False
            return visto

    def impedance_snapshot(self):
        with self.lock:
            return self.impedance_values, self.impedance_text

    def origin_snapshot(self):
        with self.lock:
            return self.origin_xyz, self.origin_rpy

    def set_mi_traj(self, traj):
        """Publish the ME trajectory for MI animation (list of (t, pos) or None)."""
        with self.lock:
            self.mi_traj = traj

    def get_mi_traj(self):
        """Get the ME trajectory for MI animation."""
        with self.lock:
            return self.mi_traj

    def request_quit(self):
        with self.lock:
            self.quit_requested = True

    @property
    def quit_flag(self):
        with self.lock:
            return self.quit_requested


def _mediana_movel(pos, janela=3):
    """Mediana movel (sem dependencia alem do numpy) de uma matriz (n, 3)."""
    n = len(pos)
    if janela <= 1 or n < 3:
        return pos
    suave = np.empty_like(pos)
    suave[0] = np.median(pos[:2], axis=0)
    for i in range(1, n - 1):
        suave[i] = np.median(pos[i - 1:i + 2], axis=0)
    suave[-1] = np.median(pos[n - 2:], axis=0)
    return suave


def movimento_onset(pontos, speed_mps=MOVE_ONSET_SPEED_MPS,
                    consec=MOVE_ONSET_CONSEC,
                    min_travel_m=MOVE_ONSET_MIN_TRAVEL_M,
                    window_sec=MOVE_ONSET_WINDOW_SEC,
                    smooth=MOVE_ONSET_SMOOTH):
    """Inicio do movimento a partir da trajetoria 3D do punho [(t, pos), ...].

    Motivo cientifico (protocolo): o planejamento motor comeca 500-1000 ms ANTES
    do movimento visivel (potencial de prontidao) e ~500-350 ms antes o cortex
    pre-motor / area motora suplementar organizam a sequencia do movimento. Por
    isso a janela de EEG de interesse deve comecar ~0,5 s ANTES do onset
    detectado -- e nao num instante fixo pos-cue (que depende de quanto o
    participante demora para reagir).

    Criterio (o MESMO em tempo real e no fechamento do clipe):
      1. mediana movel de `smooth` amostras -- o punho medido salta 1-10 cm
         entre quadros (troca de fonte: triangulado -> depth -> esqueleto), e um
         salto isolado nao pode virar onset;
      2. o punho tem que ter andado `min_travel_m` DENTRO de `window_sec`
         (deslocamento entre a amostra atual e a de ~`window_sec` atras). Exigir
         o deslocamento NUMA JANELA e' o que separa movimento de DERIVA: com a
         mao parada o punho medido anda ~1 cm em 0,45 s (ruido), enquanto um
         alcance anda 15-25 cm em ~1 s;
      3. e `consec` amostras consecutivas acima de `speed_mps` (portao grosso);
      4. o onset devolvido e' RETROATIVO: a primeira amostra, dentro da janela,
         que ja' tinha saido 25% de `min_travel_m` da posicao do inicio dela.
         Assim o clipe (e o marcador) comecam no MOVIMENTO, e nao no instante em
         que ele foi confirmado (que e' ~0,15-0,25 s depois).

    Devolve (onset_time, indice_da_confirmacao, deslocamento_confirmado) ou
    (None, None, maior_deslocamento_visto_na_janela). Funcao PURA (nao le
    relogio): da' para testar e para reancorar o clipe DEPOIS da ME, com a
    trajetoria inteira (ver `TrackingThread._clip_window`).
    """
    n = len(pontos)
    if n < max(int(consec) + 1, int(smooth)):
        return None, None, 0.0
    t = np.array([p[0] for p in pontos], dtype=float)
    pos = np.array([p[1] for p in pontos], dtype=float)
    pos = _mediana_movel(pos, int(smooth))
    janela = max(float(window_sec), 1e-3)
    volta = float(min_travel_m) * 0.25
    j = 0
    corrida = 0
    maior = 0.0
    for i in range(1, n):
        while j < i and t[i] - t[j] > janela:
            j += 1
        desloc = float(np.linalg.norm(pos[i] - pos[j]))
        maior = max(maior, desloc)
        dt = t[i] - t[i - 1]
        velocidade = (float(np.linalg.norm(pos[i] - pos[i - 1])) / dt
                      if dt > 1e-6 else 0.0)
        corrida = corrida + 1 if velocidade >= float(speed_mps) else 0
        if corrida >= int(consec) and desloc >= float(min_travel_m):
            k = j
            while k < i and float(np.linalg.norm(pos[k] - pos[j])) < volta:
                k += 1
            return float(t[k]), int(i), desloc
    return None, None, float(maior)


class MovementOnsetDetector:
    """Detecta o INICIO DO MOVIMENTO (onset) pela trajetoria do punho 3D.

    Motivo cientifico (protocolo): o planejamento motor comeca 500-1000 ms ANTES
    do movimento visivel (potencial de prontidao) e ~500-350 ms antes o cortex
    pre-motor / area motora suplementar organizam a sequencia do movimento. Por
    isso a janela de EEG de interesse deve comecar ~0,5 s ANTES do onset
    detectado -- e nao num instante fixo pos-cue (que depende de quanto o
    participante demora para reagir).

    Como funciona:
      - so' vale na fase ME (o chamador zera a deteccao nas fases HOME/origem);
      - guarda a trajetoria da trial (`self.track`: [(t, pos), ...]) porque ela
        e' reutilizada DEPOIS da ME para ancorar o clipe do priming com a serie
        inteira (ver `TrackingThread._clip_window`);
      - a cada amostra aplica `movimento_onset` (criterio unico); dispara na
        primeira em que o punho ANDOU o minimo dentro da janela;
      - ao disparar guarda o instante RETROATIVO do inicio do movimento
        (`onset_time`), o numero de amostras desde o inicio da ME
        (`onset_index`) e nunca dispara de novo na mesma trial.
    """

    def __init__(self, speed_mps=MOVE_ONSET_SPEED_MPS,
                 consec=MOVE_ONSET_CONSEC,
                 min_travel_m=MOVE_ONSET_MIN_TRAVEL_M,
                 window_sec=MOVE_ONSET_WINDOW_SEC,
                 smooth=MOVE_ONSET_SMOOTH):
        self._speed = float(speed_mps)
        self._consec = int(consec)
        self._min_travel = float(min_travel_m)
        self._window = float(window_sec)
        self._smooth = int(smooth)
        self.reset()

    def reset(self):
        """Reinicia para uma nova trial (chamar nas fases HOME/origem)."""
        self.armed = False          # ja' viu a fase ME?
        self.detected = False
        self.onset_time = None      # time.monotonic() do INICIO do movimento
        self.onset_index = 0        # amostras desde o inicio da ME
        self.samples = 0
        #: Trajetoria (t, posicao) da ME. Na fase VIDEO o TrackingThread copia
        #: esta lista antes do reset (ver `_me_track`).
        self.track = []

    def update(self, time_s, position, phase_me):
        """Recebe (t, posicao 3D ou None, esta' na fase ME?).

        Devolve True EXATAMENTE na amostra em que o onset e' detectado.
        """
        if not phase_me:
            return False
        if not self.armed:
            self.armed = True
            self.track = []
            self.samples = 0
        self.samples += 1
        if position is None or time_s is None:
            return False
        position = np.asarray(position, np.float64).reshape(3)
        if not np.isfinite(position).all():
            return False
        # A trajetoria e' guardada na ME INTEIRA, inclusive DEPOIS do disparo:
        # o clipe do priming e' ancorado nela quando a ME termina (ver
        # `_clip_window`), com a serie completa -- e nao no pedaco que existia
        # no instante do disparo.
        self.track.append((float(time_s), position))
        if self.detected:
            return False
        onset, _indice, _desloc = movimento_onset(
            self.track, speed_mps=self._speed, consec=self._consec,
            min_travel_m=self._min_travel, window_sec=self._window,
            smooth=self._smooth)
        if onset is None:
            return False
        self.detected = True
        self.onset_time = float(onset)
        self.onset_index = self.samples
        return True


def separa_trajetoria(pontos, max_passo_m=TRAJ_MAX_PASSO_M,
                      max_gap_s=TRAJ_MAX_GAP_S):
    """Separa a trajetoria do punho em TRECHOS fisicamente plausiveis.

    `pontos` = [(t_monotonic, (x, y, z)), ...] em ordem cronologica (o buffer
    `TrackingThread._traj_history`). Um trecho termina quando:

      - o passo entre dois pontos passa de `max_passo_m` -- e' o que acontece
        quando a FONTE do KT_* troca (depth do Kinect <-> esqueleto do SDK <->
        triangulacao) ou quando o lado rastreado troca: o salto chega a dezenas
        de cm entre dois quadros seguidos;
      - o intervalo entre dois quadros passa de `max_gap_s` (mao perdida).

    Devolve uma lista de trechos (cada um com >= 2 pontos). O clipe de priming
    desenha UM `polylines` por trecho: o zigue-zague do historico bruto nao
    aparece na tela.

    Motivo (trial real de 21/10/2026): o historico misturava as medidas de
    qualquer fonte/lado; na ME2 o `KT_src` alternou 2<->3 (depth <-> esqueleto)
    com saltos de 74-90 cm e a trajetoria desenhada no video de priming virou um
    zigue-zague (47 saltos >10 cm na sessao, 27 >25 cm). O certo e' QUEBRAR o
    caminho na descontinuidade, nao inventar uma reta entre dois pontos de
    fontes diferentes.
    """
    trechos = []
    atual = []
    anterior_t = None
    anterior_pos = None
    for item in pontos:
        try:
            quando, posicao = item
            t = float(quando)
            pos = np.asarray(posicao, np.float64).reshape(3)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(t) and np.isfinite(pos).all()):
            continue
        if anterior_pos is not None:
            passo = float(np.linalg.norm(pos - anterior_pos))
            if passo > max_passo_m or (t - anterior_t) > max_gap_s:
                if len(atual) >= 2:
                    trechos.append(atual)
                atual = []
        atual.append((t, pos))
        anterior_t, anterior_pos = t, pos
    if len(atual) >= 2:
        trechos.append(atual)
    return trechos


class VideoRecorder:
    """Grava Kinect RGB + aux0/aux1 em MP4, com timestamps por frame.

    O objetivo e' ter os frames brutos para reprocessar o groundtruth depois
    (multicam/ATHENA/HandMvNet), sem rodar o processamento pesado durante a
    aquisicao. Falhas de codec/disco desativam a gravacao e NAO derrubam o
    tracking. A gravacao e' opcional (`--gravar-videos`).
    """

    def __init__(self, directory: str | Path, fps: float = 10.0,
                 max_free_gb: float = 2.0):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, float(fps))
        self.max_free_gb = float(max_free_gb)
        self.writers: dict[str, object] = {}
        self.paths: dict[str, Path] = {}
        self.frames: dict[str, int] = {}
        self.stamps: dict[str, list[float]] = {}
        self.wall_stamps: dict[str, list[float]] = {}
        self.sizes: dict[str, tuple[int, int]] = {}
        self.enabled = True
        self.erro = ""

    def _livre_gb(self) -> float:
        try:
            return shutil.disk_usage(self.dir).free / 1024**3
        except OSError:
            return 0.0

    def _abre(self, view: str, frame) -> bool:
        import cv2
        if not self.enabled:
            return False
        if self._livre_gb() < self.max_free_gb:
            self.desativa(f"disco livre < {self.max_free_gb:g} GB")
            return False
        altura, largura = frame.shape[:2]
        candidatos = [
            ("mp4", "mp4v", self.dir / f"{view}.mp4"),
            ("avi", "MJPG", self.dir / f"{view}.avi"),
        ]
        for _ext, codec, caminho in candidatos:
            try:
                writer = cv2.VideoWriter(
                    str(caminho), cv2.VideoWriter_fourcc(*codec),
                    self.fps, (int(largura), int(altura)))
                if writer.isOpened():
                    self.writers[view] = writer
                    self.paths[view] = caminho
                    self.frames[view] = 0
                    self.stamps[view] = []
                    self.wall_stamps[view] = []
                    self.sizes[view] = (int(largura), int(altura))
                    print(f"[video] gravando {view}: {caminho} "
                          f"{largura}x{altura} @ {self.fps:g} fps "
                          f"({codec})", flush=True)
                    return True
                writer.release()
            except Exception:
                continue
        self.desativa(f"nao consegui abrir writer para {view}")
        return False

    def escreve(self, view: str, frame, timestamp: float) -> None:
        if not self.enabled or frame is None:
            return
        import cv2
        try:
            arr = np.asarray(frame)
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if view not in self.writers:
                if not self._abre(view, arr):
                    return
            writer = self.writers[view]
            if (int(arr.shape[1]), int(arr.shape[0])) != self.sizes[view]:
                return
            writer.write(np.ascontiguousarray(arr))
            self.frames[view] += 1
            self.stamps[view].append(float(timestamp))
            self.wall_stamps[view].append(float(time.time()))
        except Exception as exc:              # noqa: BLE001
            self.desativa(f"erro ao gravar {view}: {type(exc).__name__}: {exc}")

    def desativa(self, motivo: str) -> None:
        if self.enabled:
            self.enabled = False
            self.erro = str(motivo)
            print(f"[video] AVISO: gravacao desativada ({motivo})", flush=True)

    def close(self) -> None:
        for writer in self.writers.values():
            try:
                writer.release()
            except Exception:
                pass
        self.writers = {}
        if not self.stamps:
            return
        meta = {
            "schema_version": 1,
            "session_name": self.dir.name,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "fps": self.fps,
            "views": {},
            "cameras": [],
            # Os frames auxiliares ja sao gravados TRANSFORMADOS/ESPELHADOS
            # como no tracking. O campo `mirror=True` e' a convencao do
            # `handmvnet_video_process` para dizer que NAO precisa espelhar
            # de novo (ele usa `not mirror` quando o modo e' auto).
            "aux_mirrored": True,
            "mirror": True,
            "nota": ("videos brutos do eeg_motor_paradigm; frames auxiliares "
                     "ja transformados/espelhados como no tracking. "
                     "Processar com handmvnet_video_process --mode pair ou "
                     "three, usando as calibracoes do projeto"),
        }
        aux_indices = []
        for view, stamps in self.stamps.items():
            caminho = self.paths.get(view)
            csv_path = self.dir / f"timestamps_{view}.csv"
            try:
                walls = self.wall_stamps.get(view) or stamps
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["frame", "wall_s", "wall_iso",
                                "monotonic_s", "perf_s", "pos_msec",
                                "brightness", "flash", "manual_sync"])
                    for i, t in enumerate(stamps):
                        wall = float(walls[i]) if i < len(walls) else 0.0
                        # monotonic/perf repetidos de proposito: o leitor do
                        # processador offline exige as colunas.
                        w.writerow([i, f"{wall:.6f}", "", f"{t:.6f}",
                                    f"{t:.6f}", "0.000", "", 0, 0])
                entrada = {
                    "file": caminho.name if caminho else None,
                    "timestamps": csv_path.name,
                    "frames": len(stamps),
                    "fps_nominal": self.fps,
                    "size": list(self.sizes.get(view, (0, 0))),
                }
                meta["views"][view] = entrada
                if view.startswith("aux"):
                    try:
                        idx = int(view[3:])
                    except ValueError:
                        idx = None
                    if idx is not None:
                        aux_indices.append(idx)
                        meta["cameras"].append({
                            "index": idx,
                            "name": view,
                            "video": entrada["file"],
                            "timestamps": entrada["timestamps"],
                            "fps": self.fps,
                            "resolution": entrada["size"],
                        })
            except Exception as exc:          # noqa: BLE001
                print(f"[video] AVISO: timestamps {view}: {exc}", flush=True)
        if aux_indices:
            meta["aux_indices"] = sorted(aux_indices)
        if "kinect_rgb" in self.paths:
            meta["kinect"] = {
                "video": self.paths["kinect_rgb"].name,
                "timestamps": "timestamps_kinect_rgb.csv",
                "size": list(self.sizes.get("kinect_rgb", (0, 0))),
            }
        try:
            (self.dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception as exc:              # noqa: BLE001
            print(f"[video] AVISO: meta.json: {exc}", flush=True)
        print(f"[video] encerrado: {self.dir} | "
              f"{ {k: v for k, v in self.frames.items()} }", flush=True)


#: QC da origem online (hibrido minimo, 01/12/2026). A origem online so' serve
#: de referencia de UI/onset; a definitiva e' recalculada offline do video.
ORIGEM_MIN_FRACAO_VALIDA = 0.5
ORIGEM_MAX_P95_MM = 10.0


def _qc_origem(amostras, fontes, quadros):
    """Resumo da coleta da origem: fracao valida, dispersao e fontes.

    mostras = array (n, 6) [x, y, z, roll, pitch, yaw]; ontes = contagem
    por fonte de KT (kinect_depth, esqueletoSDK, triangulado...); quadros =
    quadros do laco durante a janela. Veredito OK quando >= 50% dos quadros
    tiveram mao 3D e o p95 da distancia a mediana <= 10 mm.
    """
    arr = np.asarray(amostras, dtype=float)
    xyz = arr[:, :3]
    mediana = np.median(xyz, axis=0)
    dist = np.linalg.norm(xyz - mediana, axis=1)
    p95 = float(np.percentile(dist, 95)) * 1000.0 if len(dist) else float("nan")
    fracao = float(len(arr)) / float(max(int(quadros), len(arr), 1))
    imu_ok = bool(np.isfinite(arr[:, 3:]).any()) if arr.shape[1] > 3 else False
    ok = fracao >= ORIGEM_MIN_FRACAO_VALIDA and p95 <= ORIGEM_MAX_P95_MM
    return {"amostras": int(len(arr)), "quadros": int(quadros),
            "fracao_valida": round(fracao, 3), "p95_mm": round(p95, 2),
            "std_mm": [round(float(v) * 1000.0, 2) for v in xyz.std(axis=0)],
            "fontes": dict(fontes or {}), "imu_presente": imu_ok,
            "veredito": "OK" if ok else "RUIM",
            "nota": ("origem ONLINE (hibrido do Kinect): referencia de UI; "
                     "a definitiva sai do video offline (janela 500-501)")}


class TrackingThread(threading.Thread):
    """Rodape de kinect_imu_groundtruth rodando em thread propria.

    A cada frame publica no SharedState: posicao 3D do punho (m, frame
    Kinect; no 0 da triangulacao stereo, com cadeia de fallback: triangulado
    -> depth da palma -> esqueleto do SDK -> NaN) e a ultima orientacao do
    ESP32 (UDP 4210). Durante MI/origem desenha o overlay calibrado (vermelho)
    na janela de tracking; nas demais fases mostra a janela escurecida com o
    rotulo da fase (a participante olha apenas a tela de cue).
    """

    WINDOW_NAME = "Tracking (overlay Kinect) - MI"

    def __init__(self, state, imu, with_kinect=True, use_ik=True,
                 aux_indices=(0, 1), use_zeroing=True, marker_queue=None,
                 use_onset=True, show_window=True, use_athena=True,
                 video_dir=None, video_fps=10.0, raw=None, tracking_hz=0.0):
        super().__init__(daemon=True)
        #: Aquisicao RAW (01/12/2026): recebe o runtime do Kinect para gravar o
        #: RGB a 30 fps em thread propria; o laco abaixo vira so' o hibrido
        #: minimo (origem/onset) com teto de 	racking_hz.
        self.raw = raw
        self.tracking_hz = float(tracking_hz or 0.0)
        self.state = state
        self.imu = imu
        self.marker_queue = marker_queue    # p/ publicar o marcador 795 (onset)
        self.with_kinect = with_kinect
        self.use_ik = use_ik
        self.aux_indices = tuple(int(index) for index in aux_indices)
        self.use_zeroing = bool(use_zeroing)
        self.use_athena = bool(use_athena)
        self.video_dir = (None if video_dir is None else Path(video_dir))
        self.video_fps = float(video_fps)
        self.video = None
        self.pose_detectors = {}
        self._pose_cache = {}
        self._pose_every = 3
        self._pose_frame = 0
        self._athena_rejected = 0
        self._athena_logged = False
        #: Mostrar a janela do video do Kinect (HighGUI/Win32). False = o
        #: processamento continua igual (publica KT_*/ARM_*/PALM_*, grava o
        #: clipe do priming) mas NENHUMA janela do OpenCV e' criada. Motivo
        #: medido em 25/09/2026: essa janela e' nativa do Win32, rouba o foco do
        #: Qt e as teclas do paradigma (ESPACO/ESC) param de chegar -- com ela
        #: desligada o experimentador controla tudo pelo painel/hotkeys.
        self.show_window = bool(show_window)
        #: Deteccao do INICIO DO MOVIMENTO (ancora da janela e do priming).
        self.onset_detector = MovementOnsetDetector() if use_onset else None
        self.onset_time = None              # monotonic do onset da trial atual
        self._onset_flag_frames = 0
        #: Trajetoria (t, posicao) da ULTIMA ME: copia de `onset_detector.track`
        #: feita quando a fase vira VIDEO. O clipe do priming e' ancorado nela
        #: (serie inteira, ver `_clip_window`), e nao no instante em que o
        #: detector disparou em tempo real.
        self._me_track = []
        self.running = True
        self.mode = "kinect" if with_kinect else "imu_only"
        self.tracker = None
        self.alignment = None
        self.auxiliary = None               # primeira camera (compatibilidade)
        self.auxiliaries = {}               # indice -> (capture, resolucao)
        self.arm_model = None
        self.fusion = None                  # gt.PositionFusion (zeragem)
        self._arm_prev = {}      # posicao/tempo do punho por lado (velocidade)
        self._triangulated = None
        self._pair_logged = False
        self.cv2 = None
        self.gt = None
        # Hook opcional: callable(display, state) chamado a cada frame antes do
        # imshow. Usado pelo Programa 2 (sand_traj_tempo_real.py) para desenhar
        # a trajetoria prevista pelo SAND sem alterar o programa de gravacao.
        self.extra_draw = None
        # Video do movimento (priming da pausa): buffer circular dos ultimos
        # quadros do RGB do Kinect (bem reduzidos) + historico da trajetoria
        # 3D do punho para desenhar o caminho sobre o video.
        self._frame_buffer = deque(maxlen=int(
            SLOWMO_CAPTURE_FPS * SLOWMO_BUFFER_SEC))
        self._traj_history = deque(maxlen=900)
        self._clip_size = (640, 360)
        # Estatisticas dos clipes de priming gravados em disco (#7).
        self._clips_saved = 0
        self._clips_bytes = 0
        # --- LADO DA MAO ATIVA: latch do CUE + ancora de identidade ----------
        #: Lado da trial corrente, TRAVADO quando o cue aparece (nunca muda no
        #: meio da trial): e' a unica fonte de KT_hand/IMU_hand/ARM_side.
        self._lado_trial = ""
        #: Palma (px do RGB) do ultimo quadro com a mao ativa: e' a identidade
        #: FISICA da mao, independente do rotulo (que oscila).
        self._ancora_px = None
        self._ancora_ts = 0.0
        #: Quadros da trial em que o detector viu o lado OPOSTO ao cue.
        self._discord_frames = 0
        self._discord_flag_emitida = False

    @property
    def clips_saved(self):
        """Quantos clipes de priming foram gravados (#7)."""
        return self._clips_saved

    @property
    def clips_bytes(self):
        """Tamanho total (bytes) dos clipes de priming gravados (#7)."""
        return self._clips_bytes

    # ------------------------------------------------ lado da mao ATIVA (cue)
    def _lado_da_trial(self, lado_cue):
        """TRAVA o lado da mao ativa no lado do CUE (bug de 21/10/2026).

        Chamado a cada quadro com `state.arm_cue_side`, o lado do cue corrente
        (o SharedState o mantem durante ME -> video -> MI). A troca de lado so'
        acontece AQUI, quando o cue muda -- ou seja, no comeco de outra trial:
        dentro de uma trial, nada (nem o rotulo do detector) muda o lado. Ao
        trocar, a ancora da mao e os contadores sao zerados, porque a identidade
        fisica de uma mao nova nao tem relacao com a da trial anterior.

        Devolve o lado travado ("left"/"right") ou "" quando a trial nao define
        lado (home/repouso/origem/calibracao).
        """
        if lado_cue in ("left", "right"):
            if lado_cue != self._lado_trial:
                self._lado_trial = lado_cue
                self._ancora_px = None
                self._ancora_ts = 0.0
                self._discord_frames = 0
                self._discord_flag_emitida = False
            return self._lado_trial
        self._lado_trial = ""
        self._ancora_px = None
        self._ancora_ts = 0.0
        self._discord_frames = 0
        self._discord_flag_emitida = False
        return ""

    def _ancora_valida(self):
        """Ancora (px) que ainda vale como identidade da mao, ou None."""
        if self._ancora_px is None:
            return None
        if time.monotonic() - self._ancora_ts > ANCORA_MAO_TIMEOUT_S:
            return None
        return self._ancora_px

    def _mao_ativa(self, landmarks, lado_cue):
        """Atualiza a ancora/contadores e devolve o lado a PUBLICAR.

        `landmarks` e' a mao escolhida pelo detector no quadro (None se
        nenhuma); a ancora passa a ser a palma (no' 9) desse quadro. O lado
        publicado vem de `lado_publicado` (o CUE manda) e a discordancia com o
        rotulo do detector conta para o marcador 797.
        """
        agora = time.monotonic()
        if not lado_cue:
            self._ancora_px = None
            self._ancora_ts = 0.0
            self._discord_frames = 0
            self._discord_flag_emitida = False
            return ""
        if landmarks is not None and self.tracker is not None:
            try:
                palma = landmarks[9]
                px = (float(palma.x) * float(self.tracker.color_width),
                      float(palma.y) * float(self.tracker.color_height))
            except (AttributeError, IndexError, TypeError, ValueError):
                px = None
            if px is not None:
                self._ancora_px = px
                self._ancora_ts = agora
        lado_detector = (self.tracker.last_hand_side
                         if self.tracker is not None else "")
        lado, flag = lado_publicado(lado_cue, lado_detector)
        if flag:
            self._discord_frames += 1
            if not self._discord_flag_emitida:
                self._discord_flag_emitida = True
                self._emit_hand_side_flag(lado, lado_detector)
                print(f"[tracking] ATENCAO: o detector viu a mao "
                      f"'{lado_detector}' mas a trial e' '{lado}' -- mantendo "
                      f"o lado do CUE (marcador {CODE_HAND_SIDE_FLAG} no CSV)",
                      flush=True)
        return lado

    def _emit_hand_side_flag(self, lado_cue, lado_detector):
        """Publica o marcador 797 (detector viu o lado oposto ao do cue)."""
        if self.marker_queue is None:
            return
        try:
            self.marker_queue.put({
                "code": CODE_HAND_SIDE_FLAG,
                "nome": CODE_NAMES.get(CODE_HAND_SIDE_FLAG, "mao ativa do cue"),
                "hora": time.strftime("%H:%M:%S"),
                "monotonic_s": round(time.monotonic(), 6),
                "origem": "tracking",
                "lado_cue": lado_cue,
                "lado_detector": lado_detector,
                "quadros": self._discord_frames,
            })
        except Exception as exc:            # fila cheia/indisponivel: nao trava
            print(f"[tracking] falha ao publicar o marcador "
                  f"{CODE_HAND_SIDE_FLAG}: {exc}", flush=True)

    # ------------------------------------------------------------------ setup
    def _setup_tracking(self):
        import cv2
        self.cv2 = cv2
        import kinect_imu_groundtruth as gt
        self.gt = gt
        # NOTA (01/12/2026): o Kinect e' aberto DEPOIS das auxiliares. Abrir o
        # Kinect primeiro saturava o USB/DirectShow e as duas webcams
        # estouravam o timeout de 8 s na fumaca reduzida; a ordem inversa
        # deixou as auxiliares abrirem em ~2 s.
        # CONFERENCIA DE 5 SEGUNDOS (obrigatoria na bancada): o rotulo do
        # MediaPipe depende de o RGB chegar espelhado ou nao, e um erro aqui
        # inverte a mao de TODAS as trials -- sem nenhum rastro nos dados (o
        # KT_hand sai coerente com o rotulo). O aviso fica no console na
        # abertura, antes da primeira trial.
        print(f"[tracking] lateralidade: MEDIAPIPE_KINECT_HANDEDNESS_FLIP="
              f"{gt.MEDIAPIPE_KINECT_HANDEDNESS_FLIP} -> assumindo o RGB do "
              "Kinect SEM espelho. CONFERENCIA: levante a mao ESQUERDA; o "
              "esqueleto VERDE tem de aparecer na mao que esta' a' DIREITA do "
              "video. Se aparecer na mao da ESQUERDA, o rotulo esta' invertido "
              "(MEDIAPIPE_KINECT_HANDEDNESS_FLIP deve ser False).", flush=True)
        self.alignment = gt.CameraAlignment(self.aux_indices)
        if self.use_ik:
            self.arm_model = gt.ArmLinkModel()
            if self.arm_model.ready:
                print(f"[braco] modelo carregado de {self.arm_model.path.name}: "
                      f"L1={self.arm_model.l1:.3f} m, L2={self.arm_model.l2:.3f} m "
                      f"(lado {self.arm_model.side or '-'}) -> IK ativa",
                      flush=True)
            else:
                print("[braco] sem modelo de elos: a calibracao de origem "
                      "medira ombro/cotovelo/punho e criara arm_model.json",
                      flush=True)
        else:
            print("[braco] IK desativada (--sem-ik): ARM_* vem do esqueleto cru",
                  flush=True)
        self.state.arm_ik_enabled = bool(self.use_ik)
        self.state.arm_model_ready = bool(
            self.arm_model is not None and self.arm_model.ready)
        self.state.arm_model_info = self._arm_model_info()
        if self.use_zeroing:
            self.fusion = gt.PositionFusion()
            print("[zeragem] fusao IMU+cameras ativa (bias + ancora espacial)",
                  flush=True)
        requested_default = self.alignment.calibrated_auxiliary_size or (1280, 720)
        # Abre as webcams configuradas (--aux-cameras; padrao = todas menos a do
        # laptop, resolvidas por NOME) com timeout por camera. Cada indice usa a
        # propria calibracao (stereo/landmarks) e a propria resolucao de
        # calibracao quando existir.
        for index in self.aux_indices:
            model = self.alignment.aux_models.get(int(index)) or {}
            requested = model.get("auxiliary_size") or requested_default
            capture, obtained = self._open_auxiliary(cv2, int(index),
                                                     requested)
            self.auxiliaries[int(index)] = capture
            if capture is None:
                continue
            # Nome REAL do Windows (nao o apelido estatico): se a camera aberta
            # for a do laptop, o aviso abaixo diz isso em vez de anunciar "usb".
            name = gt.nome_auxiliar(int(index))
            stereo = ("aceita" if self.alignment.aux_usable(int(index))
                      else "ausente")
            print(f"[tracking] camera {name} (indice {index}): {obtained} "
                  f"| stereo: {stereo}", flush=True)
            aviso = gt.aviso_camera_do_laptop(int(index))
            if aviso:
                print(f"[tracking] {aviso}", flush=True)
        self.auxiliary = self.auxiliaries.get(int(self.aux_indices[0])) \
            if self.aux_indices else None
        if not self.auxiliaries:
            print("[tracking] nenhuma webcam auxiliar: rodando com o Kinect "
                  "apenas (triangulacao stereo desligada, KT_* vem do "
                  "depth/esqueleto)", flush=True)
        self.tracker = gt.KinectHandTracker(aux_indices=self.aux_indices)
        if self.raw is not None:
            try:
                self.raw.anexar_kinect(self.tracker.kinect,
                                       self.tracker.color_width,
                                       self.tracker.color_height)
            except Exception as exc:            # noqa: BLE001
                print(f"[raw] AVISO: RGB do Kinect NAO sera gravado: "
                      f"{type(exc).__name__}: {exc}", flush=True)
        if self.video_dir is not None:
            try:
                self.video = VideoRecorder(self.video_dir, fps=self.video_fps)
                print(f"[video] gravacao ligada em {self.video_dir} "
                      f"({self.video_fps:g} fps)", flush=True)
            except Exception as exc:            # noqa: BLE001
                print(f"[video] AVISO: gravacao desativada: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                self.video = None
        if self.use_athena and self.auxiliaries:
            try:
                from vision.lateralidade_pose import PoseLandmarkerWrapper
                modelo_pose = gt.ensure_pose_model()
                for index in self.aux_indices:
                    if self.auxiliaries.get(int(index)) is None:
                        continue
                    self.pose_detectors[int(index)] = PoseLandmarkerWrapper(
                        model_path=modelo_pose, num_poses=1,
                        gpu=False, verbose=False)
                if self.pose_detectors:
                    print("[athena] gate de lateralidade ativo no tracking "
                          f"({len(self.pose_detectors)} camera(s); "
                          f"gate {ATHENA_GATE_PX:g} px)", flush=True)
            except Exception as exc:            # noqa: BLE001
                print(f"[athena] desativado no tracking: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                self.pose_detectors = {}
        if self.show_window:
            cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WINDOW_NAME, 960, 540)
            # A janela do OpenCV e' NATIVA do Win32: por padrao ela se coloca a
            # frente da tela do participante e ROUBA O FOCO (foi assim que o
            # ESPACO/ESC "morreram" na bancada de 25/09/2026). Aqui ela e'
            # explicitamente NAO-TOPMOST e posicionada num canto; o
            # experimentador pode minimiza-la e usar o painel/hotkeys.
            try:
                cv2.setWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_TOPMOST, 0)
            except Exception:                  # backend sem a propriedade
                pass
            try:
                cv2.moveWindow(self.WINDOW_NAME, 20, 20)
            except Exception:
                pass
        else:
            print("[tracking] janela de video do Kinect DESLIGADA "
                  "(--sem-janela-tracking): medicao e gravacao seguem "
                  "normais, sem janela do OpenCV", flush=True)

    @staticmethod
    def _open_auxiliary(cv2, index, size,
                        timeout=AUX_OPEN_TIMEOUT_SEC):
        """Abre a webcam auxiliar em thread propria, com timeout.

        Devolve (capture_ou_None, (largura, altura) obtidas). Se o timeout
        estourar, o worker continua rodando em daemon e a captura e liberada
        assim que ele terminar (sem vazar o dispositivo).
        """
        result = {"abandon": False}

        def worker():
            try:
                capture = None
                obtained = None
                # MJPEG PRIMEIRO (medido em 10/10: 720p bruto/YUY2 = 8-10 fps;
                # MJPEG = 30 fps na MESMA resolucao -- o gargalo de movimento),
                # validando o fourcc REAL da stream (a ORDEM dos set's decide:
                # W/H antes do fourcc; inverso volta pra YUY2) e com FALLBACK
                # para o modo padrao. Import LAZY de proposito (este modulo
                # carrega cv2 adiado).
                for mjpeg in (True, False):
                    captura = cv2.VideoCapture(index)
                    if not captura.isOpened():
                        captura.release()
                        break
                    try:
                        from camera_uvc import define_modo
                        define_modo(captura, size[0], size[1], mjpeg=mjpeg)
                    except Exception:
                        captura.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                        captura.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
                    for _ in range(3):
                        captura.read()
                    ok, quadro = captura.read()
                    if ok and quadro is not None:
                        if mjpeg:
                            try:
                                from camera_uvc import le_fourcc
                                if le_fourcc(captura) not in ("?", "MJPG"):
                                    captura.release()
                                    continue   # stream nao ficou MJPG
                            except Exception:
                                pass          # sem o modulo: aceita como antes
                        capture = captura
                        obtained = (int(quadro.shape[1]),
                                    int(quadro.shape[0]))
                        break
                    captura.release()
                if capture is None:
                    raise RuntimeError(
                        "a camera abriu mas nao entregou frame "
                        "(MJPEG e modo padrao)")
                try:
                    # Trava de exposicao/foco + fps REAL: o relatorio imprime o
                    # que a camera obedeu/ignorou e o que REALMENTE entrega.
                    from camera_uvc import trava_exposicao
                    trava_exposicao(capture, rotulo=f"aux {index}")
                except Exception as exc:      # trava nunca derruba a abertura
                    result["trava_exposicao"] = str(exc)
                result["capture"] = capture
                result["obtained"] = obtained
                if result.get("abandon"):
                    # O main thread desistiu enquanto abríamos: libera aqui
                    # (release() em captura já liberada é no-op, então o
                    # release compensatório do main thread é inofensivo).
                    capture.release()
                    result.pop("capture", None)
            except Exception as exc:          # backend ausente/ocupado
                result["error"] = exc

        thread = threading.Thread(target=worker, daemon=True,
                                  name="aux-camera-open")
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            # Marca para o worker liberar a captura quando (e se) abrir, e
            # reaproveita qualquer captura que tenha chegado na janela de
            # corrida entre o join e a marcacao.
            result["abandon"] = True
            leftover = result.pop("capture", None)
            if leftover is not None:
                leftover.release()
            print(f"[tracking] AVISO: camera auxiliar {index} nao abriu em "
                  f"{timeout:g} s (USB saturado?); seguindo SEM a segunda "
                  "vista", flush=True)
            return None, (0, 0)
        capture = result.get("capture")
        if capture is None:
            print(f"[tracking] AVISO: falha ao abrir a camera auxiliar "
                  f"{index} ({result.get('error', 'sem detalhe')})", flush=True)
            return None, (0, 0)
        if not capture.isOpened():
            capture.release()
            print(f"[tracking] AVISO: camera auxiliar {index} nao respondeu "
                  "(isOpened=False)", flush=True)
            return None, (0, 0)
        if result.get("abandon"):
            capture.release()                 # corrida: libera e segue sem ela
            return None, (0, 0)
        return capture, result.get("obtained", (0, 0))

    # -------------------------------------------------------------- main loop
    def run(self):
        if self.with_kinect:
            try:
                self._setup_tracking()
            except Exception as exc:  # Kinect ausente / SDK ausente
                print(f"[tracking] Kinect indisponivel ({exc}); "
                      "modo IMU-only (KT_* ficara NaN, valid=0)", flush=True)
                self.mode = "imu_only"
        try:
            if self.mode == "kinect":
                self._loop_kinect()
            else:
                self._loop_imu_only()
        finally:
            self._shutdown()

    def _loop_kinect(self):
        cv2 = self.cv2
        periodo = (1.0 / self.tracking_hz) if self.tracking_hz > 0 else 0.0
        proximo = time.monotonic()
        while self.running and not self.state.quit_flag:
            if periodo:
                # Teto do hibrido online (modo raw): o RGB a 30 fps e' gravado
                # por outra thread; aqui so' origem/onset, ~15 Hz bastam.
                espera = proximo - time.monotonic()
                if espera > 0:
                    time.sleep(espera)
                proximo = max(proximo + periodo, time.monotonic())
            color, depth = self.tracker.frames()
            # Fase/cue do instante atual (antes das deteccoes): `arm_cue_side`
            # diz QUAL mao a trial pede. Com as duas maos visiveis, rastrear a
            # mao errada contaminaria o alvo do SAND em silencio.
            _motion, phase, _cue, message = self.state.snapshot()
            side_hint = self.state.arm_cue_side
            # LATCH do lado da mao ativa (bug de 21/10/2026): o lado do CUE
            # vale para a trial INTEIRA e nunca e' reavaliado no meio dela.
            lado_trial = self._lado_da_trial(side_hint)
            want_side = lado_trial or None
            ancora_px = self._ancora_valida() if want_side else None
            # ---- le TODAS as webcams configuradas ----
            aux_frames, aux_hands_all = {}, {}
            for index, capture in self.auxiliaries.items():
                if capture is None:
                    aux_hands_all[index] = []
                    continue
                ok, aux_frame = capture.read()
                if ok and aux_frame is not None:
                    aux_frame = self.gt.transform_auxiliary_frame(aux_frame)
                    self.alignment.set_active_aux(index)
                    self.alignment.set_auxiliary_size(aux_frame)
                    aux_frames[index] = aux_frame
                    aux_hands_all[index] = self.tracker.detect_auxiliary_hands(
                        aux_frame, aux_index=index, want_side=want_side)
                else:
                    aux_hands_all[index] = []
            if self.video is not None:
                agora_video = time.monotonic()
                if color is not None:
                    self.video.escreve("kinect_rgb", color, agora_video)
                for index_video, frame_video in aux_frames.items():
                    self.video.escreve(f"aux{index_video}", frame_video,
                                       agora_video)
            display, palm_position, landmarks = self.tracker.detect_hand(
                color, depth, want_side=want_side, ancora_px=ancora_px,
                raio_px=ANCORA_MAO_RAIO_PX)
            # Lado PUBLICADO (KT_hand/IMU_hand/ARM_side): o do CUE. Se o detector
            # viu o lado oposto ele nao troca a mao (a ancora do quadro anterior
            # a mantem) e a trial ganha o marcador 797.
            lado_ativo_nome = self._mao_ativa(landmarks, lado_trial)
            if not any(aux_hands_all.values()) \
                    and self.alignment._hand_depth_ema_initialized:
                self.alignment.reset_hand_depth_ema()

            self._athena_gate_aux(aux_frames, aux_hands_all)
            wrist3d, source, aux_used, aux_hands = self._resolve_wrist3d(
                palm_position, landmarks, aux_hands_all, lado_trial)
            joints_all = self.tracker.arm_joints_all()
            arm, arm_side = self._resolve_arm(wrist3d, lado_trial, joints_all)
            palm = self._resolve_palm(landmarks)
            depths_for_projection = self._projection_depths(palm_position,
                                                            wrist3d)
            if display is not None and any(aux_hands_all.values()):
                # TRES esqueletos na janela do Kinect: o VERDE do Kinect (ja'
                # desenhado por detect_hand) + UM POR WEBCAM AUXILIAR, cada um na
                # sua cor e com rotulo (a primeira fica vermelha, como antes).
                # A profundidade e o 3D triangulado estao no referencial do
                # KINECT, entao servem para TODAS as auxiliares ao mesmo tempo.
                maos_para_desenhar = {i: maos
                                      for i, maos in aux_hands_all.items() if maos}
                self.tracker.draw_auxiliary_cameras_on_color(
                    display, maos_para_desenhar, self.alignment,
                    depths={i: depths_for_projection
                            for i in maos_para_desenhar},
                    triangulados={i: self._triangulated
                                  for i in maos_para_desenhar},
                )
                self._draw_badge(display, phase, message)
            if display is not None:
                self._draw_arm(display, arm, arm_side)
                # Link caido (#15) ou taxa baixa: FORA do ramo das auxiliares
                # (no modo --aquisicao-raw nao ha' auxiliar no tracking e o
                # aviso nunca aparecia).
                alarme = self.state.alarme_aquisicao()
                if alarme is not None:
                    cor = ((0, 0, 255) if alarme[0] == taxa_eeg.ALERTA
                           else (0, 165, 255))
                    cv2.putText(display, alarme[1], (20, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, cor, 2)
                if self.extra_draw is not None:
                    try:
                        self.extra_draw(display, self.state)
                    except Exception as exc:
                        print(f"[tracking] erro no overlay extra: {exc}",
                              flush=True)

            self._collect_origin(wrist3d, joints_all, source=source)

            # ---- video do movimento (priming da pausa em 0,5x) ----
            self._buffer_frame(color)
            # ---- INICIO DO MOVIMENTO (onset): marca nos dados + ancora o clipe
            if phase in (PHASE_HOME, PHASE_ORIGIN) and self.onset_detector:
                self.onset_detector.reset()     # nova trial: zera a deteccao
                self.onset_time = None
            if phase in (PHASE_VIDEO, PHASE_ANIM) and self.onset_detector:
                # Fim da ME: guarda a trajetoria da ME (o clipe do priming vai
                # ser ancorado NELA, com a serie inteira -- ver `_clip_window`)
                # e REARMA o detector para a MI (--mi-auto-onset), sem mexer no
                # onset_time (ele continua valendo como fallback). Vale tambem
                # na animacao esquematica (sem clipe, mas com o rearme da MI).
                self._me_track = list(self.onset_detector.track)
                # Publish trajectory for MI animation (real trajectory from ME)
                self.state.set_mi_traj(self._me_track)
                self.onset_detector.reset()
            onset_ativo = phase == PHASE_ME or (
                phase == PHASE_MI and self.state.mi_auto_onset)
            if self.onset_detector is not None and self.onset_detector.update(
                    time.monotonic(), wrist3d, onset_ativo):
                self.onset_time = self.onset_detector.onset_time
                self._onset_flag_frames = 2
                self._emit_onset_marker()
                print(f"[onset] INICIO DO MOVIMENTO detectado "
                      f"({self.onset_detector.onset_index} amostras apos a cue, "
                      f"limiar {MOVE_ONSET_SPEED_MPS:g} m/s + "
                      f"{MOVE_ONSET_MIN_TRAVEL_M * 100:g} cm em "
                      f"{MOVE_ONSET_WINDOW_SEC:g} s)", flush=True)
                if phase == PHASE_MI:
                    self.state.mark_mi_onset()
            if (phase == PHASE_ME and want_side and wrist3d is None
                    and time.monotonic()
                    - getattr(self, "_aviso_mao_ts", 0.0) > 2.0):
                # Diagnostico da trajetoria faltante (14/10/2026): sem
                # posicao 3D da mao PEDIDA nao ha KT_* no CSV nem linha de
                # trajetoria no clipe -- o participante ve "sem trajetoria"
                # e o registro sai NaN. Sem este aviso o problema ficava
                # invisivel no console.
                self._aviso_mao_ts = time.monotonic()
                print(f"[tracking] MAO {want_side} SEM posicao 3D na ME: "
                      "KT_* e trajetoria nao serao gravados nesta trial "
                      "(deteccao falhou)", flush=True)
            onset_flag = 0
            if self._onset_flag_frames > 0:
                onset_flag = 1
                self._onset_flag_frames -= 1
            if wrist3d is not None:
                self._traj_history.append(
                    (time.monotonic(), np.asarray(wrist3d, np.float64)))
            pedido = self.state.take_slowmo_request()
            if pedido is not None:
                self._publish_slowmo(pedido)

            # Lado ATIVO para o IMU: o MESMO lado publicado (o do cue). Antes
            # vinha do rotulo do detector, entao uma oscilacao de rotulo
            # ancorava a camera no IMU da OUTRA mao.
            lado_ativo = ARM_SIDE_CODE.get(lado_ativo_nome, 0)
            imu_fused, zero_lock, blocos_imu = None, 0, None
            if hasattr(self.imu, "blocos_motion"):
                # DOIS IMUs (um por mao): cada lado tem receptor e fusao proprios
                # -- nunca misturamos os relogios dos dois ESP32 no mesmo filtro.
                # A ancora de camera vai so' para o lado ATIVO (a mao rastreada).
                blocos_imu = self.imu.blocos_motion(
                    lado_ativo=lado_ativo,
                    posicao_camera=wrist3d if wrist3d is not None else None)
                lado_legado = lado_ativo if lado_ativo else self.imu.lados[0]
                imu = self.imu.amostra(lado_legado)
                bloco_ativo = blocos_imu.get(int(lado_legado), {})
                imu_fused = bloco_ativo.get("pos_m")
                zero_lock = int(bloco_ativo.get("zero_lock", 0) or 0)
            else:
                imu = self.imu.get_latest()
                if self.fusion is not None:
                    # zeragem: camera valida (medida 3D) entra na fusao
                    self.fusion.update(imu, wrist3d if wrist3d is not None
                                       else None)
                    imu_fused = self.fusion.absolute_position
                    zero_lock = int(self.fusion.zero_lock)
            self.state.publish_motion(**self._motion_payload(
                wrist3d, source, imu, arm=arm, arm_side=arm_side, palm=palm,
                imu_fused=imu_fused, zero_lock=zero_lock, fusion=self.fusion,
                aux_used=aux_used,
                # KT_hand: lado do CUE durante a trial (a mao ATIVA publicada),
                # nao o rotulo do quadro -- era isso que escondia a troca de mao
                # (com o lado do rotulo, KT_hand dava o cue por construcao).
                hand_side=lado_ativo_nome,
                onset_flag=onset_flag, imu_blocos=blocos_imu))

            if display is not None:
                if self.show_window:
                    cv2.imshow(self.WINDOW_NAME, display)
                    # 'q' NA JANELA DO OPENCV so' chega quando ela tem foco; o
                    # caminho confiavel de cancelar e' o hotkey global (ESC) ou
                    # o painel do experimentador (ver hotkeys.py).
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self.state.request_quit()

    def _loop_imu_only(self):
        """Sem Kinect: publica apenas o ESP32 (KT_*/ARM_*/PALM_* = NaN)."""
        while self.running and not self.state.quit_flag:
            blocos = None
            if hasattr(self.imu, "blocos_motion"):
                blocos = self.imu.blocos_motion()
                imu = self.imu.amostra_ativa()
            else:
                imu = self.imu.get_latest()
            payload = self._motion_payload(None, "imu_only", imu,
                                           imu_blocos=blocos)
            payload["valid"] = 0
            self.state.publish_motion(**payload)
            time.sleep(0.005)

    # ------------------------------------------------------------- resolva 3D
    def _athena_gate_aux(self, aux_frames, aux_hands_all):
        """Filtra deteccoes auxiliares com os punhos do Pose (gate ATHENA).

        Roda o Pose a cada 3 frames (custo controlado). Se o gate rejeitar
        TODAS as deteccoes de uma vista, mantem a deteccao original para nao
        perder a mão por falso negativo. Nunca levanta excecao no loop.
        """
        if not self.pose_detectors or not aux_frames:
            return
        self._pose_frame += 1
        if self._pose_frame % max(1, int(self._pose_every)) == 0:
            agora_ms = int(time.monotonic() * 1000)
            for idx, detector in self.pose_detectors.items():
                frame = aux_frames.get(int(idx))
                if frame is None:
                    continue
                try:
                    pose = detector.detect(frame, agora_ms)
                    if pose is not None:
                        self._pose_cache[int(idx)] = pose
                except Exception:              # noqa: BLE001 - tracking nunca para
                    continue
        if not self._pose_cache:
            return
        rejeitadas = 0
        for idx, hands in list(aux_hands_all.items()):
            if not hands:
                continue
            pose = self._pose_cache.get(int(idx))
            frame = aux_frames.get(int(idx))
            if pose is None or frame is None:
                continue
            try:
                h, w = frame.shape[:2]
                pts = np.asarray(pose.landmarks_px, np.float64)
                vis = (np.asarray(pose.visibility)
                       if pose.visibility is not None else np.ones(len(pts)))
                punhos = []
                for lm_idx in (15, 16):
                    if lm_idx < len(pts) and vis[lm_idx] > 0.5:
                        punhos.append((float(pts[lm_idx][0]),
                                       float(pts[lm_idx][1])))
                if not punhos:
                    continue
                filtradas = []
                for hand in hands:
                    try:
                        raiz = hand[0]
                        rx, ry = float(raiz.x) * w, float(raiz.y) * h
                    except Exception:
                        filtradas.append(hand)
                        continue
                    dist = min(float(np.hypot(rx - px, ry - py))
                               for px, py in punhos)
                    if dist <= ATHENA_GATE_PX:
                        filtradas.append(hand)
                    else:
                        rejeitadas += 1
                if filtradas:
                    aux_hands_all[int(idx)] = filtradas
            except Exception:                  # noqa: BLE001
                continue
        self._athena_rejected += rejeitadas
        if rejeitadas and not self._athena_logged:
            self._athena_logged = True
            print(f"[athena] gate rejeitou {rejeitadas} deteccao(oes) "
                  "auxiliar(es) fora dos punhos do Pose", flush=True)

    def _resolve_wrist3d(self, palm_position, landmarks, aux_hands_all,
                         prefer_side=None):
        """Cadeia de fallback com varias webcams: escolhe a melhor para stereo.

        Para cada webcam com deteccao e calibracao stereo, faz a triangulacao
        Kinect+webcam e guarda a de MENOR erro mediano de reprojecao; o
        alinhamento fica na camera escolhida (aux_used). Se NENHUMA triangulacao
        com o Kinect sair (Kinect sem a mao -- o caso da bancada), o PAR DE
        AUXILIARES assume a medida 3D sozinho. Sem nada disso: depth do Kinect ->
        esqueleto SDK.
        """
        self._triangulated = None
        best = None
        best_err = float("inf")
        best_aux = None
        best_hands = []

        # 1) FONTE PRIMARIA: par das duas auxiliares (sem depender do RGB/depth
        # do Kinect). So' entra quando as duas veem a mao e a reprojecao fica
        # abaixo do gate; caso contrario o caminho antigo Kinect+auxiliar
        # continua valendo.
        pares_aux = {int(i): maos[0]
                     for i, maos in (aux_hands_all or {}).items() if maos}
        if len(pares_aux) >= 2:
            pontos_par, info_par = self.gt.triangulate_aux_pairs(
                self.alignment, pares_aux)
            if (pontos_par is not None and info_par
                    and float(info_par.get("erro_mediano_px", float("inf")))
                    <= TRI_PAIR_MAX_ERRO_PX):
                self._triangulated = pontos_par
                self.alignment.last_triangulated_3d = pontos_par
                self.alignment.last_triangulated_3d_time = time.monotonic()
                index_a, index_b = info_par["indices"]
                ponto = pontos_par[HAND_TRACK_LANDMARK]
                if not np.isfinite(ponto).all():
                    ponto = pontos_par[0]
                if np.isfinite(ponto).all():
                    nomes = f"{int(index_a)}+{int(index_b)}"
                    if not getattr(self, "_pair_logged", False):
                        print(f"[groundtruth] par aux {nomes} "
                              f"(reproj {info_par['erro_mediano_px']:.1f} px)",
                              flush=True)
                        self._pair_logged = True
                    return (ponto.astype(float), f"triangulado_aux_pair_{nomes}",
                            int(index_a),
                            [pares_aux[int(index_a)], pares_aux[int(index_b)]])

        if landmarks is not None and len(landmarks) == 21:
            kin_px = [(lm.x * self.tracker.color_width,
                       lm.y * self.tracker.color_height) for lm in landmarks]
            for index, hands in (aux_hands_all or {}).items():
                if not hands or not self.alignment.aux_usable(int(index)):
                    continue
                self.alignment.set_active_aux(int(index))
                aux_px = [(lm.x * self.alignment.auxiliary_width,
                           lm.y * self.alignment.auxiliary_height)
                          for lm in hands[0]]
                tri3d, reproj = self.alignment.triangulate_hand_points(
                    aux_px, kin_px)
                if tri3d is None:
                    continue
                error = (float(np.nanmedian(reproj))
                         if reproj is not None and np.isfinite(reproj).any()
                         else float("inf"))
                # GATE: triangulacao com erro ABSOLUTO grosseiro e' descartada.
                # Se a webcam casou a mao ERRADA (rotulo invertido) ou o quadro
                # esta' dessincronizado, os raios nao fecham e o erro explode --
                # sem o gate o "menor erro entre as cameras" ainda era aceito e
                # um 3D da mao errada entrava como medida VALIDA (KT_src=1).
                if error > TRI_MAX_ERRO_PX:
                    continue
                if error < best_err:
                    best, best_err = tri3d, error
                    best_aux, best_hands = int(index), hands
        if best is not None:
            self._triangulated = best
            self.alignment.last_triangulated_3d = best
            self.alignment.last_triangulated_3d_time = time.monotonic()
            name = self.gt.AUX_CAMERA_NAMES.get(best_aux, f"aux{best_aux}")
            # Ponto rastreado = landmark 9 (centro da palma), conforme a
            # metodologia; se estiver invalido cai para o pulso (landmark 0).
            ponto = best[HAND_TRACK_LANDMARK]
            if not np.isfinite(ponto).all():
                ponto = best[0]
            if np.isfinite(ponto).all():
                return ponto.astype(float), f"triangulado_{name}", \
                    best_aux, best_hands
        else:
            self.alignment.last_triangulated_3d = None
            self.alignment.last_triangulated_3d_time = None
            # --- O PAR DE AUXILIARES ASSUME (Kinect sem a mao / sem 3D com ele) --
            # Este e' o objetivo do projeto: quando o Kinect perde o video e a
            # projecao do esqueleto, as DUAS webcams (uma de cada lado, ~45
            # graus), sozinhas, dizem onde a mao esta nos 3 eixos -- via a
            # calibracao de CADA uma com o Kinect (ver gt.triangulate_aux_pairs).
            pares = {int(i): maos[0]
                     for i, maos in (aux_hands_all or {}).items() if maos}
            pontos, info = self.gt.triangulate_aux_pairs(self.alignment, pares)
            if pontos is not None and info:
                self._triangulated = pontos
                self.alignment.last_triangulated_3d = pontos
                self.alignment.last_triangulated_3d_time = time.monotonic()
                ponto = pontos[HAND_TRACK_LANDMARK]
                if not np.isfinite(ponto).all():
                    ponto = pontos[0]
                if np.isfinite(ponto).all():
                    nomes = "+".join(str(int(i)) for i in info["indices"])
                    return (ponto.astype(float), f"triangulado_aux_{nomes}",
                            int(info["indices"][0]),
                            pares[int(info["indices"][0])])
        if palm_position is not None:
            return palm_position.astype(float), "kinect_depth", None, []
        anchor = self.tracker.body_hand_anchor(prefer_side)
        if anchor is not None:
            return np.asarray(anchor[:3], dtype=float), "esqueletoSDK", \
                None, []
        return None, "", None, []

    def _projection_depths(self, palm_position, wrist3d):
        """Profundidade para projetar o overlay vermelho (prioridade: 3D)."""
        if self._triangulated is not None:
            palm_z = float(self._triangulated[9, 2])
            if not np.isfinite(palm_z):
                palm_z = float(np.nanmedian(self._triangulated[:, 2]))
            return [palm_z]
        if palm_position is not None:
            return [float(palm_position[2])]
        if wrist3d is not None:
            return [float(wrist3d[2])]
        return [self.gt.NOMINAL_HAND_DEPTH_M]

    # ------------------------------------------------- braco (IK) / palma
    def _select_arm(self, joints_all, wrist3d, prefer_side):
        """Escolhe o lado do braco a publicar.

        Preferencia: o lado do cue (esquerda/direita). Sem lado definido
        (circulo ou nada), usa a mao mais PROXIMA do punho medido; se a medida
        3D falhou, usa a mao que estiver se movendo mais rapido (e a mao que
        esta executando o movimento).
        """
        if not joints_all:
            return None
        if prefer_side and prefer_side in joints_all:
            return joints_all[prefer_side]
        if prefer_side in ("left", "right"):
            # A trial DEFINE o lado: publicar o braco do outro lado e' pior do
            # que nao publicar nada (era o `joints_all["right"]` do fallback
            # final: ARM_side saia 1 numa trial da ESQUERDA e a IK recebia o
            # punho da outra mao). Sem o braco do cue, ARM_valid=0.
            return None
        if wrist3d is not None:
            target = np.asarray(wrist3d, np.float64)
            return min(joints_all.values(),
                       key=lambda item: float(np.linalg.norm(item["wrist"]
                                                            - target)))
        side = self._fastest_side(joints_all)
        if side is not None:
            return joints_all[side]
        return joints_all["right"] if "right" in joints_all else next(
            iter(joints_all.values()))

    def _fastest_side(self, joints_all, max_period=1.5):
        """Lado cujo pulso se moveu mais rapido desde o frame anterior.

        Usa apenas os pulsos do proprio frame (velocidade instantanea), sem
        historico longo: e um desempate, nao um filtro de tracking.
        """
        now = time.monotonic()
        speeds = {}
        for side, data in joints_all.items():
            wrist = np.asarray(data["wrist"], np.float64)
            previous = self._arm_prev.get(side)
            self._arm_prev[side] = (wrist, now)
            if previous is None:
                continue
            dt = now - previous[1]
            if dt <= 1e-6 or dt > max_period:
                continue
            speeds[side] = float(np.linalg.norm(wrist - previous[0]) / dt)
        if not speeds:
            return None
        side = max(speeds, key=speeds.get)
        return side if speeds[side] >= ARM_ACTIVE_SPEED_MPS else None

    def _resolve_arm(self, wrist3d, prefer_side, joints_all=None):
        """Geometria do braco: juntas do esqueleto + IK de elos rigidos.

        O alvo da IK e o PUNHO MEDIDO (triangulado stereo/MediaPipe/depth),
        que e a melhor estimativa da mao e a mesma grandeza gravada em KT_*;
        o ombro e o cotovelo vem do esqueleto do SDK. Se o punho medido
        estiver muito longe do pulso do esqueleto (deteccao trocou de mao),
        usa-se o pulso do SDK como alvo.
        """
        if self.tracker is None:
            return None, 0
        if joints_all is None:
            joints_all = self.tracker.arm_joints_all()
        if not joints_all:
            return None, 0
        selected = self._select_arm(joints_all, wrist3d, prefer_side)
        if selected is None:
            return None, 0
        side = selected["side"]
        target = np.asarray(selected["wrist"], np.float64)
        if wrist3d is not None:
            measured = np.asarray(wrist3d, np.float64)
            if np.isfinite(measured).all() and float(np.linalg.norm(
                    measured - target)) <= ARM_WRIST_TRUST_M:
                target = measured
        if self.arm_model is not None:
            arm = self.arm_model.solve_arm(selected["shoulder"],
                                           selected["elbow"], target)
        else:
            arm = self.gt.ArmLinkModel.solve_raw(selected["shoulder"],
                                                 selected["elbow"], target)
        if arm is None:
            return None, ARM_SIDE_CODE.get(side, 0)
        return arm, ARM_SIDE_CODE.get(side, 0)

    def _resolve_palm(self, landmarks):
        """Orientacao da palma (normal + direcao dos dedos) pelo Kinect.

        Prioridade: triangulacao stereo (nos 0, 5, 9, 17, sem ruido de depth
        por landmark) -> depth do Kinect por landmark. Devolve None se a mao
        nao estiver disponivel.
        """
        tri = self._triangulated
        if tri is not None and len(tri) == 21:
            nodes = []
            for index in (0, 5, 9, 17):
                point = np.asarray(tri[index], np.float64)
                nodes.append(point if np.isfinite(point).all() else None)
            if nodes[0] is not None and (nodes[1] is not None
                                         or nodes[3] is not None):
                normal, direction = self.gt.palm_frame(*nodes)
                if normal is not None:
                    return self.gt.palm_angles(normal, direction)
        if landmarks is not None and len(landmarks) == 21:
            normal, direction = self.tracker.palm_orientation_camera(landmarks)
            if normal is not None:
                return self.gt.palm_angles(normal, direction)
        return None

    def _arm_model_info(self):
        """Detalhes do modelo de elos para o JSON de eventos (ou {})."""
        model = self.arm_model
        if model is None or not model.ready:
            return {"ik_ativa": bool(self.use_ik), "modelo": "ausente"}
        return {
            "ik_ativa": bool(self.use_ik),
            "modelo": "calibrado",
            "arquivo": str(model.path),
            "l1_ombro_cotovelo_m": float(model.l1),
            "l2_cotovelo_punho_m": float(model.l2),
            "alcance_m": float(model.reach_m),
            "lado": model.side,
            "amostras": int(model.samples),
            "bend_ref": (None if model.bend_ref is None
                         else [float(v) for v in model.bend_ref]),
            "nota": ("Elos rigidos medidos na calibracao de origem. ARM_ik: "
                     "0=esqueleto cru, 1=IK com dobramento medido, 2=IK com "
                     "bend_ref, 3=IK sem referencia de dobramento."),
        }

    def _sample_arm_links(self, joints_all):
        """Acumula os elos do braco (ambos os lados) na calibracao de origem.

        Chamado apenas durante a janela de origem, com a mao parada na mesa.
        Os dois bracos da mesma pessoa tem elos praticamente iguais (diferenca
        tipica < 1 cm), entao a mediana sobre os dois lados deixa o modelo
        mais robusto; o lado de CADA frame continua sendo escolhido pelo cue.
        """
        if self.arm_model is None or not joints_all:
            return
        sampled = []
        for side, data in joints_all.items():
            if self.arm_model.add_sample(data["shoulder"], data["elbow"],
                                         data["wrist"], side=side):
                sampled.append(side)
        if len(sampled) > 1:
            self.arm_model.side = "both"

    def _hand_code(self, hand_side):
        """Codigo da lateralidade (0/1/2) usando a tabela do modulo do Kinect.

        Mantido local para a thread continuar funcionando com `--sem-kinect`
        (sem importar/instanciar o modulo de ground truth).
        """
        tabela = getattr(self.gt, "HAND_SIDE_CODE", None) if self.gt else None
        if not tabela:
            tabela = {"": 0, "right": 1, "left": 2}
        return int(tabela.get(hand_side, 0))

    def _motion_payload(self, wrist3d, source, imu, arm=None, arm_side=0,
                        palm=None, imu_fused=None, zero_lock=0,
                        fusion=None, aux_used=None, hand_side="", onset_flag=0,
                        imu_blocos=None):
        """Monta os campos publicados no SharedState (movimento + braco + palma)."""
        payload = {
            "x": np.nan if wrist3d is None else float(wrist3d[0]),
            "y": np.nan if wrist3d is None else float(wrist3d[1]),
            "z": np.nan if wrist3d is None else float(wrist3d[2]),
            "roll": np.nan if imu is None else imu.roll_deg,
            "pitch": np.nan if imu is None else imu.pitch_deg,
            "yaw": np.nan if imu is None else imu.yaw_deg,
            "valid": int(wrist3d is not None),
            "src": source,
            # Lateralidade da mao efetivamente rastreada e codigo numerico da
            # fonte de profundidade: sem isso, uma troca silenciosa de mao (com
            # as duas visiveis) contaminaria o alvo do SAND sem deixar rastro.
            "hand": self._hand_code(hand_side),
            "src_code": kt_src_code(source),
            # 1 na(s) amostra(s) em que o INICIO DO MOVIMENTO foi detectado.
            "onset": int(onset_flag),
            "esp_ts_us": np.nan if imu is None else float(imu.timestamp_us),
            "pc_time": time.monotonic(),
            "imu_pos": (np.asarray(imu_fused, np.float64)
                        if imu_fused is not None else _nan3()),
            "imu_vel": np.nan if fusion is None
            else float(np.linalg.norm(fusion.velocity)),
            "zero_lock": int(zero_lock),
            "aux_used": -1 if aux_used is None else int(aux_used),
        }
        if imu_blocos is not None:
            #: DOIS IMUs (um por mao): bloco proprio por lado, consumido pelas
            #: colunas IMU_L_*/IMU_R_* (ver docs/IMU_DUPLO_ESP32_DESENHO.md).
            payload["imu"] = imu_blocos
        if arm is None:
            payload.update(
                arm_shoulder=_nan3(), arm_elbow=_nan3(), arm_wrist=_nan3(),
                arm_elbow_angle=np.nan, arm_shoulder_elev=np.nan,
                arm_shoulder_azim=np.nan, arm_upper_len=np.nan,
                arm_fore_len=np.nan, arm_valid=0, arm_ik=0, arm_clamped=0,
                arm_side=0)
        else:
            payload.update(
                arm_shoulder=np.asarray(arm["shoulder"], float),
                arm_elbow=np.asarray(arm["elbow"], float),
                arm_wrist=np.asarray(arm["wrist"], float),
                arm_elbow_angle=arm["elbow_angle_deg"],
                arm_shoulder_elev=arm["shoulder_elev_deg"],
                arm_shoulder_azim=arm["shoulder_azim_deg"],
                arm_upper_len=arm["l1_m"], arm_fore_len=arm["l2_m"],
                arm_valid=1, arm_ik=int(arm["ik"]),
                arm_clamped=int(arm["clamped"]), arm_side=int(arm_side))
        if palm is None:
            payload.update(
                palm_normal=_nan3(), palm_dir=_nan3(), palm_elev=np.nan,
                palm_azim=np.nan, palm_pitch=np.nan, palm_yaw=np.nan,
                palm_valid=0)
        else:
            payload.update(
                palm_normal=np.asarray(palm["normal"], float),
                palm_dir=np.asarray(palm["dir"], float),
                palm_elev=palm["elev"], palm_azim=palm["azim"],
                palm_pitch=palm["pitch"], palm_yaw=palm["yaw"],
                palm_valid=int(palm["valid"]))
        return payload

    def _draw_arm(self, frame, arm, arm_side):
        """Desenha ombro-cotovelo-punho projetados no RGB do Kinect.

        Ciano = geometria publicada no CSV (esqueleto + IK). O cotovelo ganha
        um circulo: amarelo quando a IK esta ativa (1-3), branco quando o
        valor vem do esqueleto cru (0 = sem modelo de elos). As juntas do SDK
        estao no camera space do depth; projetar com a intrinseca do RGB deixa
        um deslocamento fixo de poucos cm — aceitavel num overlay de conferencia.
        """
        cv2 = self.cv2
        if arm is None or self.alignment is None:
            return
        points = np.vstack((np.asarray(arm["shoulder"], np.float64),
                            np.asarray(arm["elbow"], np.float64),
                            np.asarray(arm["wrist"], np.float64)))
        pixels = self.alignment.project_camera_points(
            points, (self.tracker.color_width, self.tracker.color_height))
        if not np.isfinite(pixels).all():
            return
        pixels = np.round(pixels).astype(int)
        cv2.line(frame, tuple(pixels[0]), tuple(pixels[1]), (255, 255, 0), 2)
        cv2.line(frame, tuple(pixels[1]), tuple(pixels[2]), (255, 255, 0), 2)
        elbow_color = (0, 255, 255) if int(arm["ik"]) else (255, 255, 255)
        for point in pixels:
            cv2.circle(frame, tuple(point), 5, elbow_color, -1)
        label = f"ik={int(arm['ik'])} lado={ARM_SIDE_CODE.get(arm_side, 0)}"
        if int(arm["clamped"]):
            label += " CLAMP"
        cv2.putText(frame, label, (int(pixels[1][0]) + 8, int(pixels[1][1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, elbow_color, 2)

    # -------------------------------------------------------------- origem
    def _collect_origin(self, wrist3d, joints_all=None, source=""):
        """Coleta a origem (10 s) e, no mesmo periodo, os ELOS do braco.

        A mao fica parada na mesa durante a calibracao: e o momento com menor
        ruido para medir ombro->cotovelo e cotovelo->punho com a mediana.
        """
        with self.state.lock:
            if self.state.origin_collect_until is not None:
                active = time.monotonic() < self.state.origin_collect_until
                measure_arm = self.state.measure_arm
                if active:
                    imu = self.imu.get_latest()
                    # 01/12/2026: a origem NAO depende mais do IMU. Antes uma
                    # amostra so' entrava com wrist3d E imu -- IMU morto (sessao
                    # 151734) = origem nao definida mesmo com o Kinect vendo a
                    # mao. Sem IMU o rpy entra NaN (nanmean abaixo).
                    if wrist3d is not None:
                        rpy = ((float(imu.roll_deg), float(imu.pitch_deg),
                                float(imu.yaw_deg)) if imu is not None
                               else (np.nan, np.nan, np.nan))
                        self.state._origin_samples.append(
                            (float(wrist3d[0]), float(wrist3d[1]),
                             float(wrist3d[2])) + rpy)
                        fontes = getattr(self.state, "_origin_fontes", None)
                        if fontes is None:
                            fontes = self.state._origin_fontes = {}
                        fontes[source or "?"] = fontes.get(source or "?", 0) + 1
                    self.state._origin_frames = getattr(
                        self.state, "_origin_frames", 0) + 1
                    if measure_arm:
                        self._sample_arm_links(joints_all)
                    return
                # janela terminou: resume a origem coletada
                samples = self.state._origin_samples
                if len(samples) >= 10:
                    arr = np.asarray(samples, dtype=float)
                    # MEDIANA (robusta a quadro com a mao errada/mixed pixel
                    # na borda da mao no depth); rpy com nan (IMU ausente).
                    self.state.origin_xyz = np.median(arr[:, :3], axis=0)
                    with np.errstate(all="ignore"):
                        self.state.origin_rpy = np.nanmean(arr[:, 3:], axis=0)
                    self.state.origin_qc = _qc_origem(
                        arr, getattr(self.state, "_origin_fontes", {}),
                        getattr(self.state, "_origin_frames", len(arr)))
                    qc = self.state.origin_qc
                    print(f"[origem] definida em "
                          f"{np.round(self.state.origin_xyz, 4)} m "
                          f"(amostras: {len(samples)}; validas "
                          f"{qc['fracao_valida'] * 100:.0f}%; dispersao p95 "
                          f"{qc['p95_mm']:.1f} mm; fontes {qc['fontes']}) -> "
                          f"{qc['veredito']}", flush=True)
                    if qc["veredito"] != "OK":
                        print("[origem] AVISO: origem online RUIM -- serve so' "
                              "de referencia de UI; a origem definitiva sai do "
                              "video offline (janela 500-501). Se quiser, "
                              "repita a sessao/origem com a mao bem visivel "
                              "ao Kinect.", flush=True)
                else:
                    print(f"[origem] AVISO: apenas {len(samples)} amostras "
                          "validas (Kinect/IMU falhando?); origem NAO definida",
                          flush=True)
                if measure_arm and self.arm_model is not None:
                    ok = self.arm_model.finish_calibration()
                    self.state.arm_model_ready = bool(ok)
                    self.state.arm_model_info = self._arm_model_info()
                self.state.arm_model_done = True
                self.state.origin_ready = True
                self.state.origin_collect_until = None

    # ------------------------------------------------- badge / encerramento
    # --------------------------------------------------- video (camera lenta)
    def _buffer_frame(self, color):
        """Guarda uma versao reduzida do RGB do Kinect no buffer circular."""
        if color is None or self.cv2 is None:
            return
        cv2 = self.cv2
        try:
            if color.ndim == 3 and color.shape[2] == 4:
                small = cv2.cvtColor(color, cv2.COLOR_BGRA2BGR)
            else:
                small = color
            small = cv2.resize(small, self._clip_size,
                               interpolation=cv2.INTER_AREA)
        except Exception:
            return
        self._frame_buffer.append(
            (time.monotonic(), np.ascontiguousarray(small)))

    def _emit_onset_marker(self):
        """Publica o marcador CODE_MOVE_ONSET (795) na fila do muxer.

        O muxer fixa o codigo no CSV de EEG na amostra exata do evento, o que
        permite recortar a janela de EEG [onset - 0,5 s, onset + 1,5 s] no
        treino (`--event-code 795 --window-start-sec -0.5`).
        """
        if self.marker_queue is None:
            return
        try:
            self.marker_queue.put({
                "code": CODE_MOVE_ONSET,
                "nome": CODE_NAMES.get(CODE_MOVE_ONSET, "inicio do movimento"),
                "hora": time.strftime("%H:%M:%S"),
                "monotonic_s": round(time.monotonic(), 6),
                "origem": "tracking",
            })
        except Exception as exc:            # fila cheia/indisponivel: nao trava
            print(f"[onset] falha ao publicar o marcador 795: {exc}", flush=True)

    def _clip_window(self, request_time):
        """Intervalo (t0, t1) do movimento mostrado no video de priming.

        ANCORADO NO INICIO DO MOVIMENTO: o clipe comeca no onset e mostra
        SLOWMO_SPAN_SEC segundos a partir dele; em 0,5x isso ocupa ~2x o tempo
        real e cabe na pausa de 2 s.

        O onset NAO e' o instante em que o detector disparou em tempo real: a ME
        ja' acabou quando o clipe e' montado, entao o onset e' RECALCULADO sobre
        a trajetoria INTEIRA da ME (`self._me_track`) com o mesmo criterio
        (`movimento_onset`), que ja' back-data o instante para o inicio do
        movimento. Motivo medido na sessao de 21/10/2026: o criterio antigo
        (0,03 m/s + 5 mm desde a cue) disparava com a MAO PARADA (11x em 6,2 s
        de mao apoiada), entao o clipe comecava 0,2-0,8 s antes do movimento --
        em 29 clipes, 16 comecavam com a mao ainda parada e 6 nao tinham
        movimento nenhum.

        Fallbacks (nesta ordem): sem trajetoria utilizavel (--sem-onset, Kinect
        mudo) -> `onset_time` da deteccao em tempo real, se houver; sem nenhum
        dos dois, ou com a mao parada a ME inteira (deslocamento <
        MOVE_ONSET_MIN_TRAVEL_M), -> recuo fixo do fim da ME (comportamento
        antigo, avisado no console).

        O fim da janela e' LIMITADO ao pedido (`request_time`): se o movimento
        comecou muito tarde (ex.: 7,6 s apos a cue, com a ME de 8 s), os quadros
        do fim ainda nao existem no buffer -- o clipe sai mais curto (o playback
        estica, ver `_video_tick`) em vez de ficar com a cauda vazia.
        """
        track = self._me_track or []
        if self.onset_detector is not None and len(track) >= 4:
            onset, _indice, desloc = movimento_onset(track)
            if onset is not None:
                print(f"[video] ancora: inicio do movimento a "
                      f"{onset - track[0][0]:.2f} s do inicio da ME "
                      f"(deslocamento confirmado {desloc * 100:.1f} cm)",
                      flush=True)
                t1 = min(onset + SLOWMO_SPAN_SEC, request_time - 0.02)
                if t1 - onset < SLOWMO_SPAN_SEC - 0.05:
                    print(f"[video] AVISO: movimento comecou tarde; clipe de "
                          f"{t1 - onset:.2f} s (nao {SLOWMO_SPAN_SEC:g} s)",
                          flush=True)
                return onset, t1
            print(f"[video] ancora: SEM movimento confirmado na ME "
                  f"(maior deslocamento {desloc * 100:.1f} cm < "
                  f"{MOVE_ONSET_MIN_TRAVEL_M * 100:g} cm) -> janela fixa do "
                  "fim da ME", flush=True)
        if self.onset_time is not None:
            return self.onset_time, self.onset_time + SLOWMO_SPAN_SEC
        t1 = request_time - SLOWMO_END_LAG_SEC
        return t1 - SLOWMO_SPAN_SEC, t1

    def _trajectory_pixels(self, t0, t1):
        """Trechos da trajetoria do punho no intervalo, em pixels do quadro.

        Devolve uma LISTA de arrays (um por trecho fisicamente plausivel -- ver
        `separa_trajetoria`) ou None. Antes devolvia um array unico: quando a
        fonte do KT_* ou o lado rastreado trocava, o salto de dezenas de cm
        entrava como uma RETA no desenho e a trajetoria do clipe virava um
        zigue-zague (trial real de 21/10/2026).
        """
        if self.alignment is None or self.tracker is None:
            return None
        pontos = [(quando, posicao) for quando, posicao in self._traj_history
                  if t0 <= quando <= t1]
        trechos = separa_trajetoria(pontos)
        if not trechos:
            return None
        escala = self._clip_size[0] / float(self.tracker.color_width)
        pixels = []
        for trecho in trechos:
            try:
                full = self.alignment.project_camera_points(
                    np.vstack([pos for _t, pos in trecho]),
                    (self.tracker.color_width, self.tracker.color_height))
            except Exception:
                continue
            if not np.isfinite(full).all():
                continue
            pixels.append(np.round(full * escala).astype(np.int32))
        return pixels or None

    def _publish_slowmo(self, pedido):
        """Monta e publica o clipe em camera lenta (0,5x) do movimento."""
        if isinstance(pedido, (tuple, list)):
            request_time, destino = (pedido[0],
                                     pedido[1] if len(pedido) > 1 else None)
        else:                        # compatibilidade: apenas o instante
            request_time, destino = pedido, None
        t0, t1 = self._clip_window(request_time)
        frames = [(quando, quadro) for quando, quadro in self._frame_buffer
                  if t0 <= quando <= t1]
        trechos = self._trajectory_pixels(t0, t1)
        repeticoes = max(1, int(round(1.0 / SLOWMO_SPEED)))
        clipe = []
        for _quando, quadro in frames:
            copia = quadro.copy()
            if trechos:
                # Um `polylines` POR TRECHO (ver `separa_trajetoria`): os
                # saltos de fonte/lado NAO viram retas no meio do desenho.
                for trecho in trechos:
                    if len(trecho) < 2:
                        continue
                    self.cv2.polylines(
                        copia,
                        [trecho.reshape(-1, 1, 2).astype(np.int32)],
                        False, (0, 255, 255), 3)
                self.cv2.circle(copia, tuple(trechos[-1][-1]), 7,
                                (0, 0, 255), -1)
            clipe.extend([copia] * repeticoes)
        # Duracao REAL coberta pelo clipe: o intervalo entre o 1o e o ultimo
        # quadro escolhido do buffer. E' ela que define o 0,5x do playback --
        # e a taxa de captura (fps) impressa abaixo explica um clipe "travado"
        # (o buffer so' recebe um quadro por iteracao do laço do tracking).
        dur_real = (frames[-1][0] - frames[0][0]) if len(frames) > 1 else 0.0
        self.state.publish_video(clipe, duracao_real=dur_real)
        taxa = ((len(frames) - 1) / dur_real) if dur_real > 0 else 0.0
        print(f"[video] clipe do movimento: {len(frames)} quadros reais em "
              f"{dur_real:.2f} s de movimento ({taxa:.1f} fps de captura) -> "
              f"{len(clipe)} em {SLOWMO_SPEED:g}x "
              f"({len(clipe) / SLOWMO_CAPTURE_FPS:.1f} s de video)", flush=True)
        if destino:
            self._save_clip(clipe, destino)

    def _save_clip(self, clipe, destino):
        """Grava o clipe do priming em disco (#7).

        Custo medido: ~1 s de movimento em 640x360 a 30 fps em MJPG da'
        ~200-400 kB por trial (~60-100 MB por sessao; ~1,5-2,5 GB nas 25
        sessoes do estudo). Vale a pena porque permite (a) auditar o priming
        mostrado e (b) usar o video como ground truth VISUAL da ME, para
        rejeitar na analise as trials em que o movimento nao ocorreu como
        planejado.
        """
        if not clipe or self.cv2 is None:
            return
        try:
            pasta = os.path.dirname(destino)
            if pasta:
                os.makedirs(pasta, exist_ok=True)
            height, width = clipe[0].shape[:2]
            fourcc = self.cv2.VideoWriter_fourcc(*"MJPG")
            escritor = self.cv2.VideoWriter(destino, fourcc,
                                            SLOWMO_CAPTURE_FPS, (width, height))
            if not escritor.isOpened():
                print(f"[video] nao foi possivel gravar {destino} "
                      f"(codec MJPG indisponivel?)", flush=True)
                return
            for quadro in clipe:
                escritor.write(quadro)
            escritor.release()
            tamanho = os.path.getsize(destino)
            self._clips_saved += 1
            self._clips_bytes += tamanho
            print(f"[video] clipe salvo: {os.path.basename(destino)} "
                  f"({tamanho / 1024.0:.0f} kB)", flush=True)
        except Exception as exc:
            print(f"[video] falha ao salvar o clipe {destino}: {exc}",
                  flush=True)

    def _draw_badge(self, frame, phase, message):
        cv2 = self.cv2
        label = {"": "aguardando", PHASE_ORIGIN: "CALIBRACAO ORIGEM",
                 PHASE_HOME: "repouso (home)",
                 PHASE_ME: "fase ME (execucao)",
                 PHASE_ANIM: "animacao esquematica",
                 PHASE_VIDEO: "video real 0,5x (legado)",
                 PHASE_MI: "fase MI (imaginacao)"}[phase]
        if self.state.cue:
            label += f" | {self.state.cue}"
        if message:
            label = f"{message} | {label}"
        if phase != PHASE_ORIGIN:
            # Fora da calibracao o participante NAO deve ver o movimento no
            # overlay do Kinect (na ME ele executa; na MI ele imagina, sem
            # feedback). O overlay segue desenhado para o experimentador.
            frame[:, :, 0] = (frame[:, :, 0] * 0.35).astype(frame.dtype)
            frame[:, :, 1] = (frame[:, :, 1] * 0.35).astype(frame.dtype)
            frame[:, :, 2] = (frame[:, :, 2] * 0.35).astype(frame.dtype)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 46), (0, 0, 0), -1)
        cv2.putText(frame, label, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)

    def _shutdown(self):
        if self.video is not None:
            try:
                self.video.close()
            except Exception:
                pass
            self.video = None
        if self.tracker is not None:
            try:
                self.tracker.close()
            except Exception:
                pass
        for capture in self.auxiliaries.values():
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
        self.auxiliaries = {}
        self.auxiliary = None
        if self.cv2 is not None and self.show_window:
            # So' destroi a janela que ESTA thread criou (com
            # --sem-janela-tracking nao existe janela nenhuma, e um
            # destroyAllWindows aqui poderia fechar janelas de outro modulo).
            try:
                self.cv2.destroyWindow(self.WINDOW_NAME)
            except Exception:
                pass
        print("[tracking] encerrado", flush=True)


# =============================================================================
# Paradigma Qt (janela de estimulos + maquina de estados)
# =============================================================================
# ----------------------------------------------------------------------------
# Geometria do cue (objeto + simbolo da mao): funcoes PURAS, fora da classe,
# teste travar a folga e a costura SEM renderizar (Qt).
# ----------------------------------------------------------------------------
CAIXA_OBJETO_FRAC = 0.30      # lado da caixa quadrada do objeto / menor lado
LINHA_CUE_FRAC = 0.40         # cy do objeto e do simbolo (linha do cue)
MARGEM_SETA_FRAC = 0.06       # margem do simbolo na borda (era da seta)
COMPRIMENTO_SETA_FRAC = 0.30  # comprimento da faixa reservada (era a seta)
FOLGA_CUE_FRAC = 0.05         # folga minima objeto <-> simbolo (menor lado)


def geometria_cue(width, height, mao=None):
    """Caixa do objeto e faixa x reservada ao lado, em pixels (sem Qt).

    A faixa (`seta_x`) e' o corredor entre a borda da tela e a folga do
    objeto, ENCURTADO para respeitar `FOLGA_CUE_FRAC` em QUALQUER proporcao de
    tela. Motivo (medido em 30/09/2026, quando ali estava a SETA): em telas
    quasi-quadradas a cauda da seta invadia o objeto (900x900 = -9 px,
    700x900 = -7 px; em 1920x1050 havia 372 px de folga), e foi o que o
    usuario viu ("a seta sobreposta no icone").

    Desde 21/10/2026 quem ocupa essa faixa e' o SIMBOLO DA MAO
    (`geometria_mao`), nao mais a seta -- mas o calculo da faixa continua
    sendo ele: e' a garantia de folga/margem que o teste trava (e a regressao
    dos -9 px de 900x900).

    Retorna: `lado` da caixa, `cx`/`cy`, `objeto_x` (x_esq, x_dir),
    `folga`, `seta_x` (x_min, x_max; None se `mao` nao e' lateral) e
    `comprimento`.
    """
    menor = min(width, height)
    lado = menor * CAIXA_OBJETO_FRAC
    cx = width / 2.0
    cy = height * LINHA_CUE_FRAC
    folga = menor * FOLGA_CUE_FRAC
    margem = width * MARGEM_SETA_FRAC
    objeto_x = (cx - lado * 0.5, cx + lado * 0.5)
    seta_x, comprimento = None, 0.0
    if mao == "esquerda":
        ponta = margem                     # ponta encostada na borda esquerda
        limite = objeto_x[0] - folga       # x maximo da CAUDA
        comprimento = min(menor * COMPRIMENTO_SETA_FRAC, limite - ponta)
        seta_x = (ponta, ponta + comprimento)
    elif mao == "direita":
        ponta = width - margem             # ponta na borda direita
        limite = objeto_x[1] + folga       # x minimo da CAUDA
        comprimento = min(menor * COMPRIMENTO_SETA_FRAC, ponta - limite)
        seta_x = (ponta - comprimento, ponta)
    return {"lado": lado, "cx": cx, "cy": cy, "objeto_x": objeto_x,
            "folga": folga, "seta_x": seta_x, "comprimento": comprimento}


# ----------------------------------------------------------------------------
# SIMBOLO DA MAO (substituiu a SETA em 21/10/2026)
#
# Queixa do participante no trial real de 21/10: "a seta para a esquerda (mao
# esquerda) deixa entender que a bola esta a esquerda, mas muitas vezes o
# objeto esta no lado direito da mesa". A seta dizia o lado da MAO, mas era
# lida como o lado do OBJETO -- e a leitura errada muda a interpretacao do
# estimulo (a mao muda, o objeto nao). O simbolo da mao diz QUAL MAO usar e
# nao tem leitura direcional: fica sempre AO LADO do objeto, com o dedao do
# lado de dentro do icone (a mao direita vista de frente tem o dedao a
# esquerda de quem olha, e a esquerda e' o ESPELHO) e um rotulo curto embaixo.
#
# Geometria PURA (sem Qt), como o resto do cue: o teste mede em 9 telas que o
# simbolo nao encosta no objeto (mesma `FOLGA_CUE_FRAC` da seta), nao invade a
# borda (mesma `MARGEM_SETA_FRAC`) e que o rotulo cabe no corredor que sobra.
# ----------------------------------------------------------------------------
CAIXA_MAO_FRAC = 0.62           # lado da caixa da mao / lado da caixa do objeto
ALTURA_ROTULO_MAO_FRAC = 0.040  # altura "desejada" do rotulo / menor lado
FOLGA_ROTULO_MAO_FRAC = 0.02    # folga vertical mao <-> rotulo / menor lado
LINHA_ROTULO_EM = 1.6           # altura de UMA linha / tamanho da fonte Arial
TAMANHO_MINIMO_ROTULO = 12      # abaixo disso nao se le de longe: sem rotulo
MOSTRAR_ROTULO_MAO = True       # rotulo curto sob o simbolo (acessibilidade)
#: avanco medido no Arial Bold do proprio Qt (QFontMetricsF, 100 pt):
#: "MÃO ESQUERDA" = 0,9175 em/caractere e "MÃO DIREITA" = 0,7909. Usamos 0,95
#: (~3% de folga) para a estimativa NUNCA subestimar a largura real -- e' ela
#: que garante, sem Qt, que o rotulo desenhado nao invade o objeto.
LARGURA_CARACTERE_EM = 0.95
ROTULO_MAO = {"esquerda": "MÃO ESQUERDA", "direita": "MÃO DIREITA"}

#: Palma/dedos/dedao em coordenadas NORMALIZADAS do viewBox 0..100 (y para
#: BAIXO), com a mesma linguagem dos outros icones: traco branco de ponta
#: redonda, SEM preenchimento. "M"/"L"/"C" = moveTo/lineTo/cubica (3 pontos) --
#: exatamente os comandos que a pintura monta no QPainterPath.
_MAO_VISTA = 100.0
_MAO_PALMA = (("M", (26.0, 50.0)),
              ("L", (25.0, 74.0)),
              ("C", (24.0, 90.0), (34.0, 95.0), (50.0, 96.0)),
              ("C", (66.0, 95.0), (76.0, 90.0), (75.0, 74.0)),
              ("L", (74.0, 50.0)))
_MAO_DEDOS = ((34.0, 22.0),      # indicador (o lado do dedao)
              (45.5, 12.0),      # medio (o mais longo)
              (57.0, 17.0),      # anelar
              (67.5, 29.0))      # minimo (o mais curto)
_MAO_BASE_DEDOS = 52.0           # os dedos entram por dentro da "boca" da palma
_MAO_DEDAO = ((29.0, 58.0), (15.0, 39.0))
#: espessura de cada traco / lado da caixa (11-15 px num icone de 167 px: o
#: mesmo peso do traco do objeto, que e' 4,5% da caixa dele).
_MAO_ESPESSURA = (0.070, 0.075, 0.095)     # palma, dedos, dedao


def _mao_limites_vista():
    """(x0, y0, x1, y1) da TINTA da mao DIREITA no viewBox 0..100.

    Cada ponto cresce o RAIO da espessura do seu proprio traco (as pontas sao
    redondas): e' o que prova que a tinta nao vaza da caixa.
    """
    palma, dedos, dedao = _MAO_ESPESSURA
    pontos = [(p, palma) for comando in _MAO_PALMA for p in comando[1:]]
    pontos += [((x, _MAO_BASE_DEDOS), dedos) for (x, _ponta) in _MAO_DEDOS]
    pontos += [((x, ponta), dedos) for (x, ponta) in _MAO_DEDOS]
    pontos += [(p, dedao) for p in _MAO_DEDAO]
    raio = [(_MAO_VISTA * esp * 0.5) for (_p, esp) in pontos]
    xs = [p[0] for (p, _esp) in pontos]
    ys = [p[1] for (p, _esp) in pontos]
    return (min(x - r for x, r in zip(xs, raio)),
            min(y - r for y, r in zip(ys, raio)),
            max(x + r for x, r in zip(xs, raio)),
            max(y + r for y, r in zip(ys, raio)))


def _mao_deslocamento():
    """Deslocamento (dx, dy) que CENTRA a tinta na caixa do simbolo.

    Sem ele a mao "andaria" para um lado dentro da caixa (o dedao puxa a tinta
    para fora do centro) e o espelho esquerda/direita nao cairia na MESMA
    caixa: a mao esquerda ficaria mais longe do objeto que a direita.
    """
    x0, y0, x1, y1 = _mao_limites_vista()
    return (_MAO_VISTA * 0.5 - (x0 + x1) * 0.5,
            _MAO_VISTA * 0.5 - (y0 + y1) * 0.5)


#: calculados uma vez, na importacao (aritmetica pura, sem Qt)
_MAO_DESLOCAMENTO = _mao_deslocamento()


def _mao_tinta():
    """(x0, y0, x1, y1) da tinta no viewBox, JA' centrada na caixa."""
    dx, dy = _MAO_DESLOCAMENTO
    x0, y0, x1, y1 = _mao_limites_vista()
    return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)


_MAO_TINTA = _mao_tinta()


def _mao_vista(mao):
    """(palma, dedos, dedao) normalizados, CENTRADOS na caixa e espelhados.

    A mao DIREITA e' o desenho da tabela acima (dedao a esquerda, que e' o que
    ela mostra para quem olha de frente); a ESQUERDA e' o espelho em x.
    """
    dx, dy = _MAO_DESLOCAMENTO
    espelhar = mao == "esquerda"

    def ponto(p):
        x = p[0] + dx
        if espelhar:
            x = _MAO_VISTA - x
        return (x, p[1] + dy)

    palma = tuple((c[0],) + tuple(ponto(p) for p in c[1:]) for c in _MAO_PALMA)
    dedos = tuple((ponto((x, _MAO_BASE_DEDOS)), ponto((x, ponta)))
                  for (x, ponta) in _MAO_DEDOS)
    dedao = tuple(ponto(p) for p in _MAO_DEDAO)
    return palma, dedos, dedao


def geometria_mao(width, height, mao):
    """Simbolo da mao ao lado da caixa do objeto, em pixels (sem Qt).

    O simbolo fica ADJACENTE ao objeto (a `FOLGA_CUE_FRAC` de sempre, ou seja,
    a mesma garantia anti-sobreposicao que a seta tinha) e o lado dele e'
    limitado pelo CORREDOR que sobra ate' a `MARGEM_SETA_FRAC` da borda --
    assim ele cabe entre o objeto e a borda em QUALQUER proporcao de tela.

    Retorna (None se `mao` nao e' lateral): `lado` da caixa quadrada,
    `caixa` (x0, y0, x1, y1), `centro`, `faixa` (corredor livre, para o
    rotulo), `palma`/`dedos`/`dedao` JA' em pixels (`comando[0]` = "M"/"L"/"C"
    e `comando[1:]` = os pontos), `espessuras` em pixels, `tinta` (contorno da
    TINTA, ja' com a espessura) e `pontos` (todos os pontos, para o teste
    provar que o desenho nao vaza da caixa).
    """
    if mao not in ("esquerda", "direita"):
        return None
    geo = geometria_cue(width, height, mao)
    margem = width * MARGEM_SETA_FRAC
    if mao == "esquerda":
        faixa = (margem, geo["objeto_x"][0] - geo["folga"])
        limite = faixa[1]              # x da borda DIREITA do simbolo
    else:
        faixa = (geo["objeto_x"][1] + geo["folga"], width - margem)
        limite = faixa[0]              # x da borda ESQUERDA do simbolo
    lado_mao = max(0.0, min(geo["lado"] * CAIXA_MAO_FRAC, faixa[1] - faixa[0]))
    x0 = limite - lado_mao if mao == "esquerda" else limite
    cx, cy = x0 + lado_mao * 0.5, geo["cy"]
    caixa = (x0, cy - lado_mao * 0.5, x0 + lado_mao, cy + lado_mao * 0.5)
    k = lado_mao / _MAO_VISTA
    palma, dedos, dedao = _mao_vista(mao)

    def converte(p):
        return (x0 + p[0] * k, caixa[1] + p[1] * k)

    pontos = tuple(converte(p) for comando in palma for p in comando[1:])
    pontos += tuple(converte(p) for dedo in dedos for p in dedo)
    pontos += tuple(converte(p) for p in dedao)
    tinta0 = converte((_MAO_TINTA[0], _MAO_TINTA[1]))
    tinta1 = converte((_MAO_TINTA[2], _MAO_TINTA[3]))
    return {
        "mao": mao,
        "lado": lado_mao,
        "caixa": caixa,
        "centro": (cx, cy),
        "faixa": faixa,
        "palma": tuple((c[0],) + tuple(converte(p) for p in c[1:])
                       for c in palma),
        "dedos": tuple((converte(a), converte(b)) for (a, b) in dedos),
        "dedao": tuple(converte(p) for p in dedao),
        "espessuras": tuple(lado_mao * e for e in _MAO_ESPESSURA),
        "tinta": (tinta0[0], tinta0[1], tinta1[0], tinta1[1]),
        "pontos": pontos,
    }


def geometria_rotulo_mao(width, height, mao, texto=None):
    """Caixa e tamanho do rotulo curto do simbolo (pixels), ou None.

    O rotulo e' OPCIONAL (acessibilidade: quem nao reconhece o icone le a
    palavra) e cabe INTEIRO no corredor livre entre a mao e o objeto: se o
    texto nao couber legivel numa linha ele quebra nas palavras ("MÃO" /
    "ESQUERDA"), e se nem assim couber nao e' desenhado.
    """
    if not MOSTRAR_ROTULO_MAO:
        return None
    texto = texto or ROTULO_MAO.get(mao, "")
    geo = geometria_mao(width, height, mao)
    if not texto or geo is None or geo["lado"] < 8:
        return None
    menor = min(width, height)
    faixa = geo["faixa"]
    corredor = faixa[1] - faixa[0]
    desejado = ALTURA_ROTULO_MAO_FRAC * menor
    palavras = texto.split()
    em = len(texto) * LARGURA_CARACTERE_EM
    linhas = 1
    tamanho = int(min(desejado, corredor / em)) if em > 0 else 0
    if tamanho < TAMANHO_MINIMO_ROTULO and len(palavras) > 1:
        em = max(len(p) for p in palavras) * LARGURA_CARACTERE_EM
        tamanho = int(min(desejado, corredor / em))
        linhas = len(palavras)
    if tamanho < TAMANHO_MINIMO_ROTULO:
        return None
    largura = min(corredor, em * tamanho)
    altura = LINHA_ROTULO_EM * tamanho * linhas
    y0 = geo["caixa"][3] + FOLGA_ROTULO_MAO_FRAC * menor
    y1 = y0 + altura
    if y1 > height - FOLGA_ROTULO_MAO_FRAC * menor:
        return None                      # sem espaco vertical: sem rotulo
    x0 = min(max(geo["centro"][0] - largura * 0.5, faixa[0]),
             faixa[1] - largura)
    return {"texto": texto, "caixa": (x0, y0, x0 + largura, y1),
            "tamanho": tamanho, "linhas": linhas}


#: Costuras da bola de tenis: portadas do SVG do Twemoji (U+1F3BE), em
#: coordenadas do viewBox 36x36 (circulo em (18,18) com r=18). Cada costura e'
#: a borda INTERNA do crescente branco do Twemoji: comeca na borda do circulo
#: (pe em ~46 graus), mergulha ate' 0,39 R na linha do centro e volta para a
#: borda; as duas sao espelho uma da outra. Mesma linguagem dos outros icones:
#: TRACO branco com ponta arredondada.
#: ANTES (bug): moveTo+arcTo deixava uma RETA atravessada e dois arcos 10%
#: maiores que o circulo (para FORA) -> "circulo com um risco"; e a cubica do
#: OpenMoji (tentada primeiro) fechava quase no pe e parecia uma LAMPADA.
_BOLA_CENTRO_VISTA = (18.0, 18.0)
_BOLA_RAIO_VISTA = 18.0
#: (inicio, ((c1, c2, fim), ...)) por costura -- inicio + 2 cubicas; a
#: costura da esquerda e' o espelho em x (36 - x), o que da a simetria.
_BOLA_COSTURAS = (
    (
        (30.374, 4.95),
        (
            ((27.406, 6.605), (25.0, 10.578), (25.0, 18.0)),
            ((25.0, 25.421), (27.406, 29.395), (30.374, 31.05)),
        ),
    ),
    (
        (5.626, 4.95),
        (
            ((8.594, 6.605), (11.0, 10.578), (11.0, 18.0)),
            ((11.0, 25.421), (8.594, 29.395), (5.626, 31.05)),
        ),
    ),
)


def _bola_px(cx, cy, raio, ponto):
    """Ponto do viewBox do Twemoji -> pixel do canvas da bola."""
    k = raio / _BOLA_RAIO_VISTA
    return (cx + (ponto[0] - _BOLA_CENTRO_VISTA[0]) * k,
            cy + (ponto[1] - _BOLA_CENTRO_VISTA[1]) * k)


def costura_bola(cx, cy, raio):
    """Ancoras + controles das DUAS costuras, em pixels (14 pontos).

    Fora da classe de teste: o teste comprova que os PES ficam SOBRE o
    circulo, todo o resto fica POR DENTRO (o mergulho a 0,39 R) e o conjunto
    e' simetrico esquerda/direita -- ou seja, e' costura de bola de tenis e
    nao o circulo desenhado de novo.
    """
    pontos = []
    for inicio, segmentos in _BOLA_COSTURAS:
        pontos.append(_bola_px(cx, cy, raio, inicio))
        for c1, c2, fim in segmentos:
            pontos.extend((_bola_px(cx, cy, raio, c1),
                           _bola_px(cx, cy, raio, c2),
                           _bola_px(cx, cy, raio, fim)))
    return tuple(pontos)


def _ajusta_tamanho_fonte(texto, largura, altura, tamanho_inicial,
                          tamanho_minimo, medida):
    """Menor tamanho de fonte (ate' `tamanho_minimo`) em que o texto cabe.

    `medida(texto, tamanho)` devolve (largura, altura) do bloco com o
    texto JA' quebrado em palavras na `largura` dada. O passo e' par
    porque tamanhos em pt vao de2 em2 sem perda perceptivel e o pior
    caso custa ~12 medidas.
    """
    tamanho = int(tamanho_inicial)
    minimo = int(tamanho_minimo)
    while tamanho > minimo:
        larg, alt = medida(texto, tamanho)
        if larg <= largura and alt <= altura:
            return tamanho
        tamanho -= 2
    return minimo


class _StimulusCanvas(QWidget):
    """Tela do participante: tudo desenhado em vetor (sem arquivos de imagem).

    Modos:
      home      -> ponto de fixacao + marca de "home" (mao na posicao inicial);
      cue       -> fixacao + OBJETO alvo (garrafa/bola) + simbolo da MAO
                   indicada (esquerda/direita) ao lado do objeto;
      anim      -> animacao ESQUEMATICA da trajetoria (mesa, home, alvo e
                   ponto em movimento), fundo neutro e SEM video real;
      video     -> LEGADO: quadro do video do movimento em camera lenta
                   (0,5x; so' com --video-real);
      message   -> texto grande (instrucoes, pausas, baseline);
      aviso     -> aviso centralizado de video indisponivel (legado);
      countdown -> numero da contagem regressiva.
    Teclas: ESPACO avisa o controlador (pular pausa) e ESC encerra a sessao.
    """

    WHITE = QColor(245, 245, 245)
    DIM = QColor(120, 120, 120)
    NEUTRAL = QColor(26, 26, 29)      # fundo neutro da animacao/MI
    TABLE = QColor(58, 58, 64)        # contorno da mesa na animacao
    TARGET = QColor(255, 210, 90)     # alvo da animacao
    PATH = QColor(135, 135, 143)      # trajetoria planejada (pontilhada)

    def __init__(self):
        super().__init__()
        self.mode = "message"
        self.text = ""
        self.object_name = None
        self.hand = None
        self.image = None
        self.on_skip = None
        self.on_abort = None
        self.on_cancel_trial = None
        self.on_pause = None             # P: pausa do experimentador
        self.show_home()

    # ---------------------------------------------------------------- modos
    def show_home(self):
        self.mode = "home"
        self.image = None
        self.update()

    def show_condition(self, object_name, hand, pulsante=False):
        self.mode = "cue"
        self.object_name = object_name
        self.hand = hand
        self._pulsante = bool(pulsante)
        self._pulse_t0 = time.monotonic()
        self.image = None
        self.update()

    def show_mi(self, pulsante=False):
        """MI: tela NEUTRA com MI_TEXTO (sem simbolo, sem mao, sem video).

        (19/10/2026) O cue permanecia na tela durante a MI inteira e o
        participante ficava olhando para o ESTIMULO em vez de imaginar;
        agora a MI mostra apenas o texto e o ONSET vem do bipe sonoro.
        """
        self.mode = "mi"
        self.text = MI_TEXTO
        self._pulsante = bool(pulsante)
        self._pulse_t0 = time.monotonic()
        self.image = None
        self.update()

    def pulse_tick(self):
        """--mi-desenho: repinta para pulsar simbolo da mao durante a MI."""
        if getattr(self, "_pulsante", False):
            self.update()

    def show_animation(self, object_name, hand, duration=ANIM_SEC):
        """ANIMACAO ESQUEMATICA da trajetoria (protocolo 2.0-pose).

        Substitui o video real da mao na pausa pos-ME: fundo neutro, mesa,
        posicao `home`, alvo (garrafa a direita / bola a esquerda) e um ponto
        que percorre a trajetoria. `hand` so' rotula a mao que executa; a
        posicao do objeto NAO muda com o lado da mao.
        """
        self.mode = "anim"
        self.object_name = object_name
        self.hand = hand
        self._anim_t0 = time.monotonic()
        self._anim_dur = max(0.0, float(duration))
        self.image = None
        self.update()

    def show_mi_animation(self, object_name, hand, trajectory, duration=MI_SEC):
        """ANIMACAO DA MI baseada na trajetoria REAL da ME.

        Desenha: mesa, home, alvo, caminho da trajetoria real (linha),
        marcador movel (ponto), e objeto acompanhando nas fases de
        levantamento/retorno. Fundo neutro, SEM video real da mao.
        """
        self.mode = "mi_anim"
        self.object_name = object_name
        self.hand = hand
        self._mi_anim_traj = trajectory  # list of (t, np.array([x,y,z]))
        self._mi_anim_t0 = time.monotonic()
        self._mi_anim_dur = max(0.0, float(duration))
        self.image = None
        self.update()

    def anim_tick(self):
        """Repinta a animacao (chamada pelo controlador a ~ANIM_FPS)."""
        if self.mode == "anim":
            self.update()

    def mi_anim_tick(self):
        """Repinta a animacao da MI (chamada pelo controlador a ~ANIM_FPS)."""
        if self.mode == "mi_anim":
            self.update()

    def show_message(self, text):
        self.mode = "message"
        self.text = text
        self.image = None
        self.update()

    def show_countdown(self, number):
        self.mode = "countdown"
        self.text = str(number)
        self.image = None
        self.update()

    def show_video_frame(self, image):
        self.mode = "video"
        self.image = image
        self.update()

    def show_video_aviso(self, texto):
        """Aviso centralizado de video indisponivel (Kinect sem frame).

        Modo `aviso`: o paintEvent desenha `self.text` com o MESMO layout de
        `_paint_text` em vez da cue. `show_video_frame` normal sobrescreve o
        aviso quando o clipe chega depois (mode vira "video").
        """
        self.mode = "aviso"
        self.text = texto
        self.image = None
        self.update()

    # -------------------------------------------------------------- pintura
    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        # Protocolo 2.0-pose: animacao e MI usam fundo NEUTRO (cinza escuro),
        # sem imagem da mao; os demais modos mantem o fundo preto.
        painter.fillRect(self.rect(),
                         self.NEUTRAL if self.mode in ("anim", "mi", "mi_anim")
                         else Qt.black)
        width, height = self.width(), self.height()
        if self.mode == "video" and self.image is not None:
            self._paint_image(painter, width, height)
            return
        if self.mode == "anim":
            self._paint_animation(painter, width, height)
            return
        if self.mode == "mi_anim":
            self._paint_mi_animation(painter, width, height)
            return
        if self.mode == "cue":
            if getattr(self, "_pulsante", False):
                geo = geometria_cue(width, height)
                self._aplica_pulso(painter, geo["cx"], geo["cy"])
            self._paint_object(painter, width, height)
            self._paint_hand(painter, width, height)
            if getattr(self, "_pulsante", False):
                painter.restore()
        elif self.mode == "mi":
            # --mi-desenho: o MESMO pulso suave, agora em volta do TEXTO.
            if getattr(self, "_pulsante", False):
                self._aplica_pulso(painter, width * 0.5, height * 0.5)
            self._paint_text(painter, width, height)
            if getattr(self, "_pulsante", False):
                painter.restore()
        elif self.mode == "home":
            self._paint_home_hint(painter, width, height)
        elif self.mode == "countdown":
            self._paint_text(painter, width, height)
            return
        elif self.mode == "message":
            self._paint_text(painter, width, height)
        elif self.mode == "aviso":
            self._paint_text(painter, width, height)
        self._paint_fixation(painter, width, height)

    def _aplica_pulso(self, painter, cx, cy):
        """--mi-desenho: escala suave (1.0 <-> 1.08, periodo 1,6 s) em volta
        de (cx, cy) -- ajuda a mentalizacao sem MOVER o estimulo (que seria
        um movimento visual real)."""
        escala = 1.0 + 0.08 * float(np.sin(
            2.0 * np.pi * (time.monotonic()
                           - getattr(self, "_pulse_t0",
                                     time.monotonic())) / 1.6))
        painter.save()
        painter.translate(cx, cy)
        painter.scale(escala, escala)
        painter.translate(-cx, -cy)

    def _paint_fixation(self, painter, width, height):
        """Ponto de fixacao central (mantem o olhar no centro da tela)."""
        size = max(18, int(min(width, height) * 0.018))
        thickness = max(3, int(size * 0.22))
        painter.setPen(QPen(self.WHITE, thickness, Qt.SolidLine, Qt.RoundCap))
        cx, cy = width // 2, height // 2
        painter.drawLine(cx - size, cy, cx + size, cy)
        painter.drawLine(cx, cy - size, cx, cy + size)

    def _paint_home_hint(self, painter, width, height):
        """Marca discreta da posicao inicial da mao (home)."""
        radius = max(26, int(min(width, height) * 0.03))
        painter.setPen(QPen(self.DIM, 4))
        painter.setBrush(Qt.NoBrush)
        cx, cy = width // 2, int(height * 0.82)
        painter.drawEllipse(QPointF(cx, cy), radius, radius)
        painter.setPen(QPen(self.DIM, 3))
        painter.setFont(QFont("Arial", max(12, int(radius * 0.42))))
        painter.drawText(QRectF(cx - radius * 2.2, cy + radius * 1.1,
                                radius * 4.4, radius * 1.4),
                         Qt.AlignHCenter, "home")

    @staticmethod
    def _bezier_point(p0, p1, p2, t):
        """Ponto da Bezier quadratica p0 -> p1 (controle) -> p2 em [0, 1]."""
        u = 1.0 - float(t)
        return QPointF(u * u * p0.x() + 2.0 * u * t * p1.x() + t * t * p2.x(),
                       u * u * p0.y() + 2.0 * u * t * p1.y() + t * t * p2.y())

    def _paint_animation(self, painter, width, height):
        """Animacao esquematica da trajetoria (substitui o video real).

        Desenha uma mesa vista de cima, a posicao `home` (mao apoiada), o alvo
        na posicao FISICA do objeto (garrafa a direita, bola a esquerda) e um
        ponto que percorre a trajetoria planejada. Fundo neutro, sem imagem da
        mao e sem video: e' um esquema, nao um feedback do movimento real.
        """
        lado = OBJECT_SIDE.get(self.object_name, "direita")
        home = QPointF(width * 0.5, height * 0.80)
        alvo = QPointF(width * (0.76 if lado == "direita" else 0.24),
                       height * 0.38)
        esp = max(2.0, min(width, height) * 0.004)
        mesa = QRectF(width * 0.06, height * 0.20, width * 0.88, height * 0.72)
        painter.setPen(QPen(self.TABLE, esp))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(mesa, 18, 18)

        # Percurso completo (4 fases): home -> objeto -> levanta no ar ->
        # devolve o objeto -> volta ao home. A linha tracejada mostra o
        # percurso inteiro; a linha cheia, o trecho ja percorrido.
        desvio = width * (0.10 if lado == "direita" else -0.10)
        lift = QPointF(alvo.x(), max(height * 0.15, alvo.y() - height * 0.22))
        controle_ida = QPointF(
            (home.x() + alvo.x()) * 0.5 + desvio,
            min(home.y(), alvo.y()) - height * 0.05)
        controle_volta = QPointF(
            (home.x() + alvo.x()) * 0.5 - desvio,
            min(home.y(), alvo.y()) - height * 0.02)

        ida = QPainterPath(home)
        ida.quadTo(controle_ida, alvo)
        levanta = QPainterPath(alvo)
        levanta.lineTo(lift)
        desce = QPainterPath(lift)
        desce.lineTo(alvo)
        volta = QPainterPath(alvo)
        volta.quadTo(controle_volta, home)
        fases = [(ida, 0.30), (levanta, 0.20), (desce, 0.20), (volta, 0.30)]

        painter.setPen(QPen(self.PATH, esp * 1.2, Qt.DashLine, Qt.RoundCap))
        painter.setBrush(Qt.NoBrush)
        for caminho_fase, _ in fases:
            painter.drawPath(caminho_fase)

        duracao = max(1e-3, float(getattr(self, "_anim_dur", ANIM_SEC)))
        decorrido = time.monotonic() - getattr(self, "_anim_t0",
                                               time.monotonic())
        progresso = min(1.0, max(0.0, decorrido / duracao))
        suave = progresso * progresso * (3.0 - 2.0 * progresso)
        restante = suave
        ponto = home
        parcial = QPainterPath(home)
        for caminho_fase, fracao in fases:
            if restante <= 0.0:
                break
            u = min(1.0, restante / fracao)
            passos = max(2, int(48 * u))
            for k in range(1, passos + 1):
                parcial.lineTo(caminho_fase.pointAtPercent(u * k / passos))
            if u >= 1.0:
                ponto = caminho_fase.pointAtPercent(1.0)
            else:
                ponto = caminho_fase.pointAtPercent(u)
            restante -= fracao
        painter.setPen(QPen(self.WHITE, esp * 1.8, Qt.SolidLine, Qt.RoundCap))
        painter.drawPath(parcial)

        raio_ponto = max(8.0, min(width, height) * 0.014)
        painter.setPen(QPen(QColor(20, 20, 22), esp))
        painter.setBrush(self.WHITE)
        painter.drawEllipse(ponto, raio_ponto, raio_ponto)

        raio = max(24.0, min(width, height) * 0.05)
        painter.setPen(QPen(self.TARGET, esp * 1.4))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(alvo, raio, raio)
        em_transporte = 0.30 <= suave <= 0.70
        pos_obj = ponto if em_transporte else alvo
        caixa = QRectF(pos_obj.x() - raio * 0.62,
                       pos_obj.y() - raio * 0.62,
                       raio * 1.24, raio * 1.24)
        painter.setPen(QPen(self.WHITE, max(4.0, esp * 2.0)))
        painter.setBrush(Qt.NoBrush)
        if self.object_name == "garrafa":
            self._draw_bottle(painter, caixa)
        else:
            self._draw_ball(painter, caixa)

        fonte_fase = QFont("Arial", max(9, int(min(width, height) * 0.020)),
                           QFont.Bold)
        painter.setFont(fonte_fase)
        painter.setPen(QPen(self.DIM))
        painter.drawText(QRectF(width * 0.06, height * 0.60,
                                width * 0.24, height * 0.06),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         "1 alcanca  ->  2 levanta")
        painter.drawText(QRectF(width * 0.70, height * 0.60,
                                width * 0.24, height * 0.06),
                         Qt.AlignRight | Qt.AlignVCenter,
                         "3 devolve  ->  4 home")

        # home (ponto de partida).
        raio_home = max(16.0, min(width, height) * 0.028)
        painter.setPen(QPen(self.DIM, esp * 1.2))
        painter.drawEllipse(home, raio_home, raio_home)

        # rotulos discretos (sem simbolo de mao: a animacao e' da TRAJETORIA).
        fonte = QFont("Arial", max(12, int(min(width, height) * 0.026)),
                      QFont.Bold)
        painter.setFont(fonte)
        painter.setPen(QPen(self.WHITE))
        mao = "DIREITA" if self.hand == "direita" else "ESQUERDA"
        painter.drawText(
            QRectF(home.x() - width * 0.20, home.y() + raio_home * 1.4,
                   width * 0.40, height * 0.08),
            Qt.AlignHCenter | Qt.AlignTop, f"MAO {mao} (home)")
        painter.drawText(
            QRectF(alvo.x() - width * 0.22, alvo.y() - raio * 2.4,
                   width * 0.44, height * 0.08),
            Qt.AlignHCenter | Qt.AlignBottom,
            f"{str(self.object_name).upper()} ({lado.upper()})")
        painter.setPen(QPen(self.DIM))
        painter.setFont(QFont("Arial",
                              max(10, int(fonte.pointSize() * 0.72)),
                              QFont.Bold))
        painter.drawText(QRectF(width * 0.10, height * 0.045,
                                width * 0.80, height * 0.07),
                         Qt.AlignHCenter | Qt.AlignVCenter,
                         "ANIMACAO ESQUEMATICA DA TRAJETORIA")


    def _paint_mi_animation(self, painter, width, height):
        """Animacao da MI baseada na trajetoria REAL da ME.

        Projeta os pontos 3D em 2D (normalizando bounds, ignorando outliers/saltos).
        Desenha: mesa, home, alvo, caminho (linha continua), marcador movel (ponto),
        objeto acompanhando nas fases de levantamento/retorno.
        Fallback para esquema generico se nao houver trajetoria valida.
        """
        # Get trajectory data
        traj = getattr(self, "_mi_anim_traj", None)
        if not traj or len(traj) < 2:
            # Fallback: draw generic 4-phase animation like _paint_animation
            self._paint_animation(painter, width, height)
            return

        # Extract positions (ignore times, use only 3D positions)
        positions = []
        for t, pos in traj:
            if pos is not None and np.isfinite(pos).all():
                positions.append(np.asarray(pos, np.float64))

        if len(positions) < 2:
            self._paint_animation(painter, width, height)
            return

        positions = np.array(positions)  # (n, 3)

        # Normalize bounds: center and scale to fit in view
        # Remove outliers (points beyond 3 std from median)
        med = np.median(positions, axis=0)
        std = np.std(positions, axis=0)
        mask = np.all(np.abs(positions - med) <= 3 * std, axis=1)
        if np.sum(mask) < 2:
            self._paint_animation(painter, width, height)
            return
        positions = positions[mask]

        # Project to 2D: use X (left-right) and Z (depth) as horizontal/vertical
        # Y is height (up-down), we'll use it for lift visualization
        x_vals = positions[:, 0]
        z_vals = positions[:, 2]
        y_vals = positions[:, 1]

        # Normalize to [0, 1] range
        x_min, x_max = np.min(x_vals), np.max(x_vals)
        z_min, z_max = np.min(z_vals), np.max(z_vals)
        y_min, y_max = np.min(y_vals), np.max(y_vals)

        # Avoid division by zero
        x_range = max(x_max - x_min, 1e-3)
        z_range = max(z_max - z_min, 1e-3)
        y_range = max(y_max - y_min, 1e-3)

        # Map to screen coordinates (table area)
        # Table area: left=6%, right=94%, top=20%, bottom=92% of screen
        table_left = width * 0.06
        table_right = width * 0.94
        table_top = height * 0.20
        table_bottom = height * 0.92
        table_w = table_right - table_left
        table_h = table_bottom - table_top

        # Home position (center bottom of table)
        home_x = width * 0.5
        home_y = height * 0.80

        # Target position (object side)
        lado = OBJECT_SIDE.get(self.object_name, "direita")
        alvo_x = width * (0.76 if lado == "direita" else 0.24)
        alvo_y = height * 0.38

        # Convert trajectory to screen coordinates
        screen_points = []
        for i in range(len(positions)):
            # Normalize X to table width (relative to home)
            norm_x = (x_vals[i] - x_min) / x_range
            # Normalize Z to table depth (relative to home at back)
            norm_z = 1.0 - (z_vals[i] - z_min) / z_range  # flip so depth goes up
            # Screen position
            sx = table_left + norm_x * table_w
            sy = table_top + norm_z * table_h
            screen_points.append(QPointF(sx, sy))

        # Draw table
        esp = max(2.0, min(width, height) * 0.004)
        mesa = QRectF(table_left, table_top, table_w, table_h)
        painter.setPen(QPen(self.TABLE, esp))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(mesa, 18, 18)

        # Draw full trajectory path (dashed)
        path_full = QPainterPath()
        if screen_points:
            path_full.moveTo(screen_points[0])
            for pt in screen_points[1:]:
                path_full.lineTo(pt)

        painter.setPen(QPen(self.PATH, esp * 1.2, Qt.DashLine, Qt.RoundCap))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path_full)

        # Animation progress
        duracao = max(1e-3, float(getattr(self, "_mi_anim_dur", MI_SEC)))
        decorrido = time.monotonic() - getattr(self, "_mi_anim_t0", time.monotonic())
        progresso = min(1.0, max(0.0, decorrido / duracao))
        suave = progresso * progresso * (3.0 - 2.0 * progresso)  # smoothstep

        # Draw partial path (solid) up to current progress
        n_pts = len(screen_points)
        if n_pts >= 2:
            idx = max(1, min(n_pts - 1, int(suave * (n_pts - 1))))
            path_partial = QPainterPath()
            path_partial.moveTo(screen_points[0])
            for i in range(1, idx + 1):
                path_partial.lineTo(screen_points[i])
            painter.setPen(QPen(self.WHITE, esp * 1.8, Qt.SolidLine, Qt.RoundCap))
            painter.drawPath(path_partial)

            # Current position marker
            current_pt = screen_points[idx]
            raio_ponto = max(8.0, min(width, height) * 0.014)
            painter.setPen(QPen(QColor(20, 20, 22), esp))
            painter.setBrush(self.WHITE)
            painter.drawEllipse(current_pt, raio_ponto, raio_ponto)

        # Draw target (alvo)
        raio = max(24.0, min(width, height) * 0.05)
        painter.setPen(QPen(self.TARGET, esp * 1.4))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(alvo_x, alvo_y), raio, raio)

        # Object follows hand during transport (approximate: middle 40% of trajectory)
        em_transporte = 0.30 <= suave <= 0.70
        pos_obj = QPointF(current_pt) if (em_transporte and n_pts >= 2) else QPointF(alvo_x, alvo_y)
        caixa = QRectF(pos_obj.x() - raio * 0.62,
                       pos_obj.y() - raio * 0.62,
                       raio * 1.24, raio * 1.24)
        painter.setPen(QPen(self.WHITE, max(4.0, esp * 2.0)))
        painter.setBrush(Qt.NoBrush)
        if self.object_name == "garrafa":
            self._draw_bottle(painter, caixa)
        else:
            self._draw_ball(painter, caixa)

        # Home position
        raio_home = max(16.0, min(width, height) * 0.028)
        painter.setPen(QPen(self.DIM, esp * 1.2))
        painter.drawEllipse(QPointF(home_x, home_y), raio_home, raio_home)

        # Labels
        fonte = QFont("Arial", max(12, int(min(width, height) * 0.026)), QFont.Bold)
        painter.setFont(fonte)
        painter.setPen(QPen(self.WHITE))
        mao = "DIREITA" if self.hand == "direita" else "ESQUERDA"
        painter.drawText(
            QRectF(home_x - width * 0.20, home_y + raio_home * 1.4,
                   width * 0.40, height * 0.08),
            Qt.AlignHCenter | Qt.AlignTop, f"MAO {mao} (home)")
        painter.drawText(
            QRectF(alvo_x - width * 0.22, alvo_y - raio * 2.4,
                   width * 0.44, height * 0.08),
            Qt.AlignHCenter | Qt.AlignBottom,
            f"{str(self.object_name).upper()} ({lado.upper()})")
        painter.setPen(QPen(self.DIM))
        painter.setFont(QFont("Arial",
                              max(10, int(fonte.pointSize() * 0.72)),
                              QFont.Bold))
        painter.drawText(QRectF(width * 0.10, height * 0.045,
                                width * 0.80, height * 0.07),
                         Qt.AlignHCenter | Qt.AlignVCenter,
                         "ANIMACAO MI: TRAJETORIA REAL DA ME")

    def _paint_object(self, painter, width, height):
        """Objeto alvo, grande e centralizado (garrafa / bola; caneta=legado)."""
        # mesma caixa/linha que `geometria_cue`/`geometria_mao` usam
        geo = geometria_cue(width, height)
        lado, cx, cy = geo["lado"], geo["cx"], geo["cy"]
        box = QRectF(cx - lado * 0.5, cy - lado * 0.5, lado, lado)
        painter.setPen(QPen(self.WHITE, max(5, int(lado * 0.045))))
        painter.setBrush(Qt.NoBrush)
        if self.object_name == "garrafa":
            self._draw_bottle(painter, box)
        elif self.object_name == "bola":
            self._draw_ball(painter, box)
        elif self.object_name == "caneta":      # legado (nao sorteada)
            self._draw_pen(painter, box)

    @staticmethod
    def _draw_bottle(painter, box):
        body = QRectF(box.left() + box.width() * 0.22,
                      box.top() + box.height() * 0.30,
                      box.width() * 0.56, box.height() * 0.68)
        neck = QRectF(box.left() + box.width() * 0.41,
                      box.top() + box.height() * 0.10,
                      box.width() * 0.18, box.height() * 0.22)
        cap = QRectF(box.left() + box.width() * 0.38,
                     box.top() + box.height() * 0.03,
                     box.width() * 0.24, box.height() * 0.09)
        painter.drawRoundedRect(body, box.width() * 0.12, box.width() * 0.12)
        painter.drawRect(neck)
        painter.drawRoundedRect(cap, 4, 4)

    @staticmethod
    def _draw_ball(painter, box):
        """Bola de tenis: circulo + as duas costuras (Twemoji U+1F3BE)."""
        radius = box.width() * 0.46
        center = box.center()
        painter.drawEllipse(center, radius, radius)
        caminho = QPainterPath()
        for inicio, segmentos in _BOLA_COSTURAS:
            p0 = _bola_px(center.x(), center.y(), radius, inicio)
            caminho.moveTo(p0[0], p0[1])
            for c1, c2, fim in segmentos:
                a = _bola_px(center.x(), center.y(), radius, c1)
                b = _bola_px(center.x(), center.y(), radius, c2)
                p_fim = _bola_px(center.x(), center.y(), radius, fim)
                caminho.cubicTo(a[0], a[1], b[0], b[1], p_fim[0], p_fim[1])
        painter.drawPath(caminho)

    @staticmethod
    def _draw_pen(painter, box):
        body = QRectF(box.left() + box.width() * 0.16,
                      box.top() + box.height() * 0.40,
                      box.width() * 0.62, box.height() * 0.20)
        painter.drawRoundedRect(body, 8, 8)
        tip = QPolygonF([QPointF(body.right(), body.top()),
                         QPointF(box.right() - box.width() * 0.02,
                                 box.center().y()),
                         QPointF(body.right(), body.bottom())])
        painter.drawPolygon(tip)
        clip = QRectF(body.left() - box.width() * 0.06, body.top(),
                      box.width() * 0.06, body.height())
        painter.drawRect(clip)

    def _paint_hand(self, painter, width, height):
        """SIMBOLO DA MAO do lado pedido, ao lado do objeto (era uma seta).

        Substituiu a seta em 21/10/2026: a seta dizia o lado da MAO, mas o
        participante lia como o lado do OBJETO na mesa ("a seta para a
        esquerda deixa entender que a bola esta a esquerda"). Quem decide
        onde o simbolo fica e' `geometria_mao` (pura): adjacente ao objeto,
        com a folga e a margem de borda de sempre, em qualquer proporcao de
        tela. Os tracos vem em PIXELS, entao aqui so' se desenha.
        """
        geo = geometria_mao(width, height, self.hand)
        if geo is None or geo["lado"] < 8:
            return
        e_palma, e_dedo, e_dedao = geo["espessuras"]
        caminho = QPainterPath()
        for comando in geo["palma"]:
            tipo, pontos = comando[0], comando[1:]
            if tipo == "M":
                caminho.moveTo(QPointF(*pontos[0]))
            elif tipo == "L":
                caminho.lineTo(QPointF(*pontos[0]))
            else:
                caminho.cubicTo(QPointF(*pontos[0]), QPointF(*pontos[1]),
                                QPointF(*pontos[2]))
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(self.WHITE, e_palma, Qt.SolidLine,
                            Qt.RoundCap, Qt.RoundJoin))
        painter.drawPath(caminho)
        painter.setPen(QPen(self.WHITE, e_dedo, Qt.SolidLine, Qt.RoundCap))
        for base, ponta in geo["dedos"]:
            painter.drawLine(QPointF(*base), QPointF(*ponta))
        painter.setPen(QPen(self.WHITE, e_dedao, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(QPointF(*geo["dedao"][0]),
                         QPointF(*geo["dedao"][1]))
        self._paint_rotulo_mao(painter, width, height)

    def _paint_rotulo_mao(self, painter, width, height):
        """Rotulo curto sob o simbolo ("MÃO ESQUERDA"), sempre dentro da faixa.

        A caixa vem de `geometria_rotulo_mao` (pura, corredor entre a mao e o
        objeto); aqui a fonte ainda ENCOLHE pelo `_ajusta_tamanho_fonte` com a
        metrica REAL do Qt -- se o Arial for substituido por uma fonte mais
        larga, o texto cabe na caixa mesmo assim (a caixa nao cresce).
        """
        rotulo = geometria_rotulo_mao(width, height, self.hand)
        if rotulo is None:
            return
        x0, y0, x1, y1 = rotulo["caixa"]
        rect = QRectF(x0, y0, x1 - x0, y1 - y0)
        flags = Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap

        def medida(texto, tamanho):
            fonte = QFont("Arial", int(tamanho), QFont.Bold)
            caixa = QFontMetricsF(fonte).boundingRect(rect, flags, texto)
            return caixa.width(), caixa.height()

        tamanho = _ajusta_tamanho_fonte(rotulo["texto"], rect.width(),
                                        rect.height(), rotulo["tamanho"],
                                        TAMANHO_MINIMO_ROTULO, medida)
        painter.setPen(QPen(self.WHITE))
        painter.setFont(QFont("Arial", int(tamanho), QFont.Bold))
        painter.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap,
                         rotulo["texto"])

    def _paint_text(self, painter, width, height):
        """Mensagem grande (instrucoes, pausas, preparacao) SEM cortar.

        O drawText antigo usava a janela INTEIRA e fonte fixa (0,045 x o
        menor lado) sem quebra de palavra: nos slides de instrucao do
        primeiro trial (14/10) a linha mais longa media ~1050 px em Arial
        Bold 40 pt e era CORTADA na janela de 900 px. Agora o texto quebra
        em palavras (Qt.TextWordWrap) e a fonte encolhe ate' o bloco caber
        na caixa com margem de 5% -- a medicao usa o proprio
        painter.fontMetrics(), ou seja o MESMO layout que o drawText vai
        desenhar.
        """
        if self.mode == "countdown":
            painter.setPen(QPen(self.WHITE))
            painter.setFont(QFont("Arial", 420, QFont.Bold))
            painter.drawText(self.rect(), Qt.AlignCenter, self.text)
            return
        margem_x = max(16, int(width * 0.05))
        margem_y = max(16, int(height * 0.05))
        rect = self.rect().adjusted(margem_x, margem_y, -margem_x, -margem_y)
        flags_medida = Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap
        inicial = max(22, int(min(width, height) * 0.045))

        def medida(txt, tamanho):
            painter.setFont(QFont("Arial", int(tamanho), QFont.Bold))
            br = painter.fontMetrics().boundingRect(rect, flags_medida, txt)
            return br.width(), br.height()

        tamanho = _ajusta_tamanho_fonte(self.text, rect.width(), rect.height(),
                                        inicial, 16, medida)
        painter.setPen(QPen(self.WHITE))
        painter.setFont(QFont("Arial", int(tamanho), QFont.Bold))
        painter.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, self.text)

    def _paint_image(self, painter, width, height):
        """Quadro do video (camera lenta) ajustado a tela mantendo proporcao."""
        image = self.image
        scale = min(width / image.width(), height / image.height())
        target_w = int(image.width() * scale)
        target_h = int(image.height() * scale)
        painter.drawImage(
            QRectF((width - target_w) / 2, (height - target_h) / 2,
                   target_w, target_h), image)

    def keyPressEvent(self, event):
        """Teclas do experimentador quando a JANELA DO QT tem o foco.

        ESPACO pula a espera, C descarta a trial atual e ESC aborta a sessao.
        Estas teclas so' chegam aqui com o Qt em foco; o caminho que funciona
        SEMPRE (inclusive com a janela do OpenCV na frente) sao os hotkeys
        globais de `hotkeys.py` + o painel do experimentador.
        """
        if event.isAutoRepeat():
            # Tecla SEGURADA nao repete a acao: um ESPACO segurado na pausa
            # entre blocos confirmaria o proximo bloco sozinho (e um C
            # segurado cancelaria varias trials de uma vez).
            return
        if event.key() == Qt.Key_Space:
            if self.on_skip is not None:
                self.on_skip()
        elif event.key() == Qt.Key_C:
            if self.on_cancel_trial is not None:
                self.on_cancel_trial()
        elif event.key() == Qt.Key_P:
            if getattr(self, "on_pause", None) is not None:
                self.on_pause()
        elif event.key() == Qt.Key_Escape:
            if self.on_abort is not None:
                self.on_abort()
        else:
            super().keyPressEvent(event)


class StimulusWindow(QMainWindow):
    """Janela do participante (pode ir a tela cheia) com a tela de estimulos."""

    def __init__(self, full_screen=False, on_close=None, on_skip=None,
                 on_abort=None, on_cancel_trial=None, on_pause=None):
        super().__init__()
        self.setWindowTitle("Paradigma ME/MI - sessao de gravacao")
        self.canvas = _StimulusCanvas()
        self.canvas.on_skip = on_skip
        self.canvas.on_abort = on_abort
        self.canvas.on_cancel_trial = on_cancel_trial
        self.canvas.on_pause = on_pause
        self.setCentralWidget(self.canvas)
        self.resize(900, 900)
        if full_screen:
            self.showFullScreen()
        self._progress = QLabel("")
        self._progress.setStyleSheet("color: white; background: black;")
        self.statusBar().addPermanentWidget(self._progress)
        # ATALHOS DE APLICACAO: valem com qualquer janela DO QT em foco (o
        # `keyPressEvent` do canvas exige o foco do canvas, que se perde, por
        # exemplo, para o escopo do g.Pype). A janela NATIVA do OpenCV/Kinect
        # nao participa do Qt: para ela e' que existem os hotkeys globais.
        self._shortcuts = []
        if on_skip is not None:
            self._shortcuts.append(self._atalho(Qt.Key_Space, on_skip))
        if on_cancel_trial is not None:
            self._shortcuts.append(self._atalho(Qt.Key_C, on_cancel_trial))
        if on_pause is not None:
            self._shortcuts.append(self._atalho(Qt.Key_P, on_pause))
        if on_abort is not None:
            self._shortcuts.append(self._atalho(Qt.Key_Escape, on_abort))
        self._on_close = on_close
        # Faixa de ALARME de EEG sobre a tela (oculta quando tudo esta' bem).
        self._alarme = QLabel("", self.canvas)
        self._alarme.setAlignment(Qt.AlignCenter)
        self._alarme.hide()
        self._alarme_timer = None
        self.show_home()

    def set_alarme(self, alarme):
        """Mostra (nivel, texto) numa faixa no topo; None esconde."""
        if alarme is None:
            self._alarme.hide()
            return
        nivel, texto = alarme
        fundo = "#c00000" if nivel == taxa_eeg.ALERTA else "#b36b00"
        self._alarme.setStyleSheet(
            f"background: {fundo}; color: white; font-size: 20px; "
            "font-weight: bold;")
        self._alarme.setText(texto)
        self._alarme.setGeometry(0, 0, max(1, self.canvas.width()), 44)
        self._alarme.show()
        self._alarme.raise_()

    def monitorar_alarmes(self, state, periodo_ms=500):
        """Consulta o SharedState na thread do Qt e atualiza a faixa."""
        self._alarme_timer = QTimer(self)
        self._alarme_timer.timeout.connect(
            lambda: self.set_alarme(state.alarme_aquisicao()))
        self._alarme_timer.start(int(periodo_ms))

    def _atalho(self, tecla, callback):
        """Registra um atalho de APLICACAO (funciona com qualquer janela Qt)."""
        atalho = QShortcut(QKeySequence(tecla), self)
        atalho.setContext(Qt.ApplicationShortcut)
        # Segurar a tecla NAO repete: na pausa entre blocos o ESPACO e' a
        # CONFIRMACAO do proximo bloco -- com auto-repeat o mesmo toque
        # segurado confirmaria sozinho depois do PAUSE_CONFIRM_DWELL_SEC.
        atalho.setAutoRepeat(False)
        atalho.activated.connect(callback)
        return atalho

    # --- API usada pelo controlador do paradigma ---
    def show_home(self):
        self.canvas.show_home()

    def show_condition(self, object_name, hand, pulsante=False):
        self.canvas.show_condition(object_name, hand, pulsante=pulsante)

    def show_mi(self, pulsante=False):
        self.canvas.show_mi(pulsante=pulsante)

    def show_mi_animation(self, object_name, hand, trajectory, duration=MI_SEC):
        """Animacao da MI baseada na trajetoria REAL da ME."""
        self.canvas.show_mi_animation(object_name, hand, trajectory, duration=duration)

    def show_animation(self, object_name, hand, duration=ANIM_SEC):
        """Animacao esquematica da trajetoria (protocolo 2.0-pose)."""
        self.canvas.show_animation(object_name, hand, duration=duration)

    def mi_anim_tick(self):
        """Repinta a animacao da MI (chamada pelo controlador)."""
        self.canvas.mi_anim_tick()

    def pulse_tick(self):
        self.canvas.pulse_tick()

    def show_message(self, text):
        self.canvas.show_message(text)

    def show_countdown(self, number):
        self.canvas.show_countdown(number)

    def show_video_frame(self, image):
        self.canvas.show_video_frame(image)

    def show_video_aviso(self, texto):
        self.canvas.show_video_aviso(texto)

    def show_trial_progress(self, done, total, pratica=False):
        rotulo = "PRATICA " if pratica else "Trial "
        self._progress.setText(f"{rotulo}{done}/{total}")

    def closeEvent(self, event):
        if self._on_close is not None:
            self._on_close()
        event.accept()

class ExperimenterPanel(QMainWindow):
    """Painel do experimentador: os 3 controles da sessao SEMPRE a mao.

    Por que existe (bancada, 25/09/2026): as teclas do paradigma dependem do foco
    da janela do Qt, e a janela de video do Kinect (nativa do OpenCV/Win32) toma
    o foco -- o experimentador ficou sem como pular/cancelar o trial. Este painel
    e' pequeno, fica SEMPRE NO TOPO (Qt.WindowStaysOnTopHint) e tem botao para as
    tres acoes, alem do status (bloco/trial/fase) que antes so' aparecia no CSV.

    O teclado continua valendo: SPACE/ESC/C funcionam GLOBALMENTE pelo
    hotkeys.py, e na janela do Qt pelos atalhos do StimulusWindow. O painel e'
    apenas o caminho "a prova de foco" (mouse).

    Nao aparece com --tela-cheia (taparia a tela do participante) nem com
    --sem-painel-controle.
    """

    def __init__(self, on_skip, on_cancel_trial, on_abort, on_pause=None):
        super().__init__(None, Qt.Tool | Qt.WindowStaysOnTopHint)
        self.setWindowTitle("Controle da sessao (experimentador)")
        self._status = QLabel("iniciando...")
        self._status.setWordWrap(True)
        self._status.setStyleSheet("color: #eee; background: #222; "
                                   "padding: 4px; font-weight: bold;")
        self._botoes = []
        corpo = QWidget()
        layout = QVBoxLayout(corpo)
        layout.addWidget(self._status)
        layout.addWidget(self._botao(
            "Pular/continuar  [ESPACO]", on_skip,
            dica="Encerra a espera/pausa atual (preparacao, baseline). Na "
                 "PAUSA ENTRE BLOCOS: o 1o ESPACO encurta a contagem, o 2o "
                 "INICIA o proximo bloco. Nao descarta a trial."))
        layout.addWidget(self._botao(
            "Cancelar trial  [C]", on_cancel_trial,
            dica="Descarta a trial em andamento (marca 796 no CSV) e segue "
                 "para a proxima."))
        if on_pause is not None:
            layout.addWidget(self._botao(
                "PAUSAR / retomar  [P | Num0]", on_pause, cor="#c80",
                dica="Interrompe a trial em andamento (796, motivo=pausa) e "
                     "PARA a sessao ate' o ESPACO (ou P de novo); a trial "
                     "interrompida e' REPETIDA depois da contagem 5-4-3-2-1. "
                     "Na pausa de 2 s depois da MI, a pausa entra antes da "
                     "proxima trial (nada e' descartado)."))
        layout.addWidget(self._botao(
            "ABORTAR SESSAO  [ESC]", on_abort,
            cor="#a11", dica="Encerra a sessao: fecha CSV/JSON, salva o resumo "
                             "e sai do programa."))
        self.setCentralWidget(corpo)
        self.resize(380, 250)

    def _botao(self, texto, callback, cor="#2d6", dica=""):
        botao = QPushButton(texto)
        botao.setStyleSheet(
            f"QPushButton {{ background: {cor}; color: white; "
            "font-size: 15px; font-weight: bold; padding: 10px; }"
            "QPushButton:pressed { background: #555; }")
        if dica:
            botao.setToolTip(dica)
        botao.clicked.connect(callback)
        self._botoes.append(botao)
        return botao

    def set_status(self, texto):
        """Atualiza a linha de status (chamada pelo tick dos hotkeys)."""
        self._status.setText(texto)

    def closeEvent(self, event):
        """Fechar o painel NAO encerra a sessao (evita cancelar sem querer).

        Motivo: era `Qt.Tool`, entao um ALT+F4/click no X fecharia so' o
        controle, mas o experimentador pode achar que encerrou a sessao. Aqui o
        fechamento e' apenas visual: a sessao segue rodando.
        """
        event.accept()




class _ParadigmController(QObject):
    """Maquina de estados do paradigma ME/MI (roda na thread principal do Qt).

    Protocolo 2.1. Sequencia por trial (22 s):
      768 home/repouso 2 s (ponto de fixacao)
      -> cue + ME 8 s (769/770 + 778 + 811-814; o simbolo permanece e o
         participante EXECUTA alcance/preensao/hold/retorno)
      -> 779 + 794: ANIMACAO esquematica da trajetoria, 4 s, fundo neutro
      -> MI 8 s (780; BIPE + tela neutra "AGORA IMAGINE"; sem video real)
      -> fim MI (781) -> proximo trial.
    Sessao: 100 trials (4 classes x 25) em 4 blocos de 25, pausa de 3-5 min
    entre blocos (confirmacao por ESPACO). A calibracao de origem (500/501,
    10 s, mao apoiada na mesa) acontece uma unica vez antes do primeiro trial.
    """

    def __init__(self, window, marker_queue, state, config, **kwargs):
        super().__init__(**kwargs)
        self._window = window
        self._queue = marker_queue
        self._state = state
        self._cfg = config
        self._generation = 0
        self._finished = False
        # pausas (preparacao, baseline e entre blocos): deadline + ESPACO
        self._pause_on_end = None
        self._pause_end = 0.0
        self._pause_skip = False
        self._pause_prefix = ""
        #: Pausa que NAO termina sozinha (a pausa entre blocos): ao zerar a
        #: contagem a tela pede ESPACO e so' um ESPACO NOVO chama `on_end`.
        self._pause_confirmar = False
        self._pause_confirmar_texto = PAUSE_CONFIRM_TEXT
        #: True = contagem encerrada, esperando o ESPACO de confirmacao.
        self._pause_esperando = False
        #: monotonic em que a tela de confirmacao abriu (ver dwell).
        self._pause_confirm_t0 = 0.0
        self._pause_confirm_dwell = PAUSE_CONFIRM_DWELL_SEC
        #: monotonic do inicio da pausa e do fim da CONTAGEM (para o 793).
        self._pause_inicio = 0.0
        self._pause_fim_contagem = 0.0
        #: O que encerrou a contagem: "tempo" (zerou) ou "espaco" (encurtada).
        self._pause_motivo = "tempo"
        # navegacao
        self._baseline_steps = []
        self._trial_index = 0
        self._bloco = 0
        #: guarda contra a MESMA tecla fisica chegar por dois caminhos
        #: (QShortcut do Qt + hotkey global) e cancelar/pular duas vezes.
        self._ultima_acao = {}
        self._anim_deadline = 0.0          # fim da animacao esquematica (4 s)
        self._video_deadline = 0.0
        self._video_t0_ini = 0.0
        # Playback do clipe CRONOMETRADO (sem congelar): ancora na 1a chegada
        # de quadro, passo por quadro derivado do relogio e indice ja' mostrado
        # (repinta so' quando o indice muda).
        self._video_t0 = None
        self._video_passo = None
        self._video_idx = -1
        self._video_aviso_feito = False
        #: True durante a PREPARACAO (tela com o painel de impedancias).
        self._prep_active = False
        #: True depois do ESC/Ctrl+C: o `abort` so' roda UMA vez (dois ESC nao
        #: podem disparar dois teardowns/hard-exit em paralelo).
        self._aborting = False
        #: True durante os trials de PRATICA (instrucoes; ver _start_practice).
        self._pratica = False
        #: True durante a contagem 5-4-3-2-1 de retomada (C fica ignorado).
        self._retomando = False
        #: PAUSA DO EXPERIMENTADOR (P / Num0, 02/12/2026): ativa / pedida
        #: durante a pausa pos-MI (entra antes da proxima trial) / instante.
        self._pausa_exp_ativa = False
        self._pausa_pedida = False
        self._pausa_exp_t0 = 0.0
        #: True entre o fim da MI e o inicio da proxima trial (pausa de 2 s).
        self._em_pos_mi = False
        #: Lista ativa de trials: a pratica tem a propria; None = sessao real.
        self._active_trials = None
        #: --mi-desenho: pulsa o cue durante a MI (apagada no _end_mi/stop).
        self._mi_pulse_active = False
        #: Teardown curto + saida garantida (fornecido pelo main()):
        #: callable(motivo). Sem ele o abort cai no QApplication.quit().
        self._panic = config.get("on_abort")
        #: Painel do experimentador (botoes sempre a mao) ou None.
        self._panel = config.get("panel")
        #: Fila de acoes dos HOTKEYS GLOBAIS. Os callbacks do vigia rodam na
        #: thread dele, entao NADA de Qt la' dentro: ele so' enfileira, e o
        #: QTimer `_poll_hotkeys` (thread principal) executa.
        self._hotkeys = config.get("hotkeys")
        if self._hotkeys is not None:
            self._poll_hotkeys()

    @staticmethod
    def build_trial_list(trials_por_bloco, blocos, rng):
        """Lista pseudoaleatorizada das 4 classes (2 objetos x 2 maos).

        Protocolo 2.0-pose: 25 trials por classe por sessao = 100 trials em 4
        blocos de 25. A distribuicao e' feita BLOCO a bloco (6/6/6/7,
        rotacionando quem recebe o 7o) para a sessao fechar 25 por classe e
        cada bloco ficar o mais equilibrado possivel. Dentro do bloco a ordem
        e' sorteada com a regra "no maximo 2 classes iguais consecutivas"; a
        regra vale tambem na fronteira entre blocos.

        `trials_por_bloco`/`blocos` continuam valendo para os modos de teste
        (`--blocos 1 --trials-por-bloco 2`): o total e' o produto e a sobra e'
        distribuida sem repetir a mesma classe mais de 2 vezes.
        """
        blocos = max(1, int(blocos))
        por_bloco = max(0, int(trials_por_bloco))
        condicoes = list(CONDITIONS)
        ultimas = []                 # as 2 ultimas classes (fronteira inclusa)
        sorteio = []

        def _sequencia(quota):
            restante = {cond: int(q) for cond, q in quota.items() if q > 0}
            while restante:
                bloqueada = None
                if len(ultimas) >= 2 and ultimas[-1] == ultimas[-2]:
                    bloqueada = ultimas[-1]
                candidatos = [c for c in restante if c != bloqueada]
                if not candidatos:           # quota degenerada: libera a regra
                    candidatos = list(restante)
                maior = max(restante[c] for c in candidatos)
                # entre as classes mais "atrasadas" (mais restantes), sorteia:
                # mantem a distribuicao equilibrada e evita tripla no fim.
                top = [c for c in candidatos if restante[c] == maior]
                cond = rng.choice(top)
                sorteio.append(cond)
                restante[cond] -= 1
                if restante[cond] <= 0:
                    del restante[cond]
                ultimas.append(cond)
                del ultimas[:-2]

        for bloco in range(blocos):
            base, sobra = divmod(por_bloco, len(condicoes))
            quota = {cond: base for cond in condicoes}
            if sobra:
                inicio = (bloco * sobra) % len(condicoes)
                for k in range(sobra):
                    quota[condicoes[(inicio + k) % len(condicoes)]] += 1
            _sequencia(quota)
        return [{"objeto": obj, "mao": mao, "condicao": f"{obj}_{mao}"}
                for obj, mao in sorteio]

    # ------------------------------------------------------------ controle
    def start(self, delay_ms=300):
        self._generation += 1
        self._finished = False
        QTimer.singleShot(int(delay_ms), self._begin_preparation)

    def _acao_repetida(self, nome, intervalo=None):
        """True se a MESMA acao chegou de novo em menos de `intervalo` s."""
        intervalo = (HOTKEY_REPEAT_GUARD_SEC if intervalo is None
                     else float(intervalo))
        agora = time.monotonic()
        ultimo = self._ultima_acao.get(nome)
        if ultimo is not None and (agora - ultimo) < intervalo:
            print(f"[paradigma] {nome} ignorado: repeticao em "
                  f"{agora - ultimo:.2f} s (mesma tecla por dois caminhos)",
                  flush=True)
            return True
        self._ultima_acao[nome] = agora
        return False

    def skip(self):
        """ESPACO do experimentador: encerra/encurta a espera atual.

        Nao mexe no trial: so' mexe na espera corrente (preparacao, baseline,
        pausa entre blocos) e o paradigma segue normalmente. Durante a
        contagem/animacao nao ha' espera para pular -- para descartar a trial
        inteira use `cancel_trial` (tecla C).

        PAUSA ENTRE BLOCOS: sao DOIS ESPACOS (relato de 21/10/2026). O 1o
        encurta a contagem e a tela PARA em "PRESSIONE ESPACO PARA CONTINUAR";
        o 2o inicia o proximo bloco. Zerar o timer nao inicia nada sozinho.
        """
        if self._acao_repetida("pular", 0.20):
            return
        if self._pause_on_end is not None:
            self._pause_skip = True
            # Aplica JA' (nao espera o proximo tick de 250 ms): o botao do
            # painel precisa responder na hora, mesmo se o Qt estiver ocupado.
            self._pause_tick()
        else:
            print("[paradigma] ESPACO ignorado: nenhuma espera/pausa ativa "
                  f"(fase {self._state.phase or 'idle'}); use C para "
                  "cancelar a trial", flush=True)

    def cancel_trial(self):
        """CANCELA o trial atual (tecla C / botao do painel) e vai ao proximo.

        Diferenca entre os tres controles (documentado para nao confundir na
        bancada):
          ESPACO (`skip`)          -> so' encurta a espera/pausa corrente;
          C (`cancel_trial`)       -> DESCARTA a trial em andamento (marca 796
                                      no CSV) e segue para a proxima;
          ESC (`abort`)            -> encerra a SESSION inteira.

        A trial cancelada fica registrada no CSV/JSON: a analise pode excluir
        exatamente ela em vez de adivinhar pelo buraco no tempo.
        """
        if self._finished or self._aborting:
            return
        if self._acao_repetida("cancelar", 0.35):
            return
        if self._pause_on_end is not None:
            # Nao ha' trial em andamento: a tela e' uma espera/pausa (e o
            # proximo bloco so' comeca com ESPACO). Deixar o C passar aqui
            # iniciaria o bloco por um caminho que NAO e' a confirmacao.
            print("[paradigma] C ignorado: espera/pausa em andamento "
                  "(use ESPACO para continuar)", flush=True)
            return
        if getattr(self, "_retomando", False):
            # Contagem 5-4-3-2-1 em andamento: nao ha' trial para cancelar.
            print("[paradigma] C ignorado: contagem de retomada em andamento",
                  flush=True)
            return
        trial = self._trial_index
        # Mata TUDO o que estava agendado para o trial atual (fim da ME, video,
        # fim da MI...) antes de comecar o proximo: sem isso o fim da MI antiga
        # dispararia no meio do trial novo.
        self._generation += 1
        self._pause_on_end = None
        self._pause_skip = False
        self._pause_esperando = False
        self._state.clear_video()
        self._state.set_phase(PHASE_IDLE, cue="")
        # Na PRATICA a lista e' a da pratica (antes usava sempre a da sessao:
        # o C na pratica pulava para o indice da lista REAL de 100 trials).
        lista = (self._active_trials if self._active_trials is not None
                 else self._cfg["trials"])
        total = len(lista)
        condicao = (lista[trial]["condicao"] if 0 <= trial < total else "")
        self._emit(CODE_TRIAL_CANCEL, trial=trial + 1, condicao=condicao,
                   bloco=self._bloco + 1)
        rotulo = "PRATICA " if self._pratica else ""
        print(f"[paradigma] {rotulo}trial {trial + 1}/{total} CANCELADO pelo "
              f"experimentador ({condicao}) -> seguindo para o proximo",
              flush=True)
        proximo = trial + 1
        if proximo >= total:
            if self._pratica:
                self._end_practice()
            else:
                self._finish()
            return
        # Mesma regra do fim normal da trial: ao fechar o bloco, a pausa entra
        # (a pausa ja' tem a contagem depois do ESPACO).
        if (not self._pratica
                and proximo % self._cfg["trials_por_bloco"] == 0):
            self._end_block(proximo)
        else:
            self._contagem_retomada(lambda: self._run_trial(proximo),
                                    "TRIAL CANCELADO")

    def pause_trial(self):
        """PAUSA do experimentador (tecla P / Num0 / botao do painel).

        Pedido do piloto de 02/12/2026: poder parar para FALAR com o
        participante no meio da sessao (antes so' havia pular e cancelar).
          - durante uma trial (repouso, ME, pausa pos-ME, MI): a trial e'
            INTERROMPIDA (796, motivo=pausa) e sera' REPETIDA (mesma condicao,
            mesmo numero) depois da pausa -- o balanceamento das classes fica;
          - na pausa de 2 s depois da MI: a trial ja' terminou; a pausa entra
            antes da proxima (nada e' descartado);
          - com a pausa ativa: P de novo = ESPACO = retomar (contagem 5-4-3-2-1);
          - em esperas que ja' param (instrucoes, baseline, pausa entre
            blocos, contagem de retomada, palmas, origem): ignorado.
        Marcadores 786/787 delimitam a pausa.
        """
        if self._finished or self._aborting:
            return
        if self._acao_repetida("pausar", 0.35):
            return
        if self._pausa_exp_ativa:
            self.skip()                      # P de novo = retomar
            return
        if self._pause_on_end is not None or self._retomando:
            print("[paradigma] P ignorado: ja' e' uma espera/pausa (ESPACO "
                  "continua)", flush=True)
            return
        if self._em_pos_mi:
            self._pausa_pedida = True
            print("[paradigma] PAUSA pedida: entra ao fim desta trial (pausa "
                  "pos-MI), sem descartar nada", flush=True)
            return
        fase = self._state.phase
        if fase not in (PHASE_HOME, PHASE_ME, PHASE_ANIM, PHASE_VIDEO,
                        PHASE_MI):
            print(f"[paradigma] P ignorado: fora de trial (fase "
                  f"{fase or 'idle'})", flush=True)
            return
        trial = self._trial_index
        self._generation += 1                # mata o que estava agendado
        self._mi_pulse_active = False
        self._mi_ending = False
        self._state.clear_video()
        self._state.set_phase(PHASE_IDLE, cue="")
        lista = (self._active_trials if self._active_trials is not None
                 else self._cfg["trials"])
        condicao = (lista[trial]["condicao"] if 0 <= trial < len(lista)
                    else "")
        self._emit(CODE_TRIAL_CANCEL, trial=trial + 1, condicao=condicao,
                   bloco=self._bloco + 1, motivo="pausa", repetida=1)
        print(f"[paradigma] trial {trial + 1} INTERROMPIDA pela pausa "
              f"({condicao}); sera' repetida", flush=True)
        self._entrar_pausa_exp(trial, f"trial {trial + 1} interrompida")

    def _entrar_pausa_exp(self, indice, motivo):
        """Tela de pausa indefinida; ESPACO (ou P) retoma a trial indice."""
        self._pausa_exp_ativa = True
        self._pausa_exp_t0 = time.monotonic()
        self._emit(CODE_EXP_PAUSE_START, trial=indice + 1,
                   bloco=self._bloco + 1, motivo=motivo)
        print(f"[paradigma] PAUSA do experimentador ({motivo}): ESPACO ou P "
              "retoma", flush=True)

        def _fim():
            self._pausa_exp_ativa = False
            self._emit(CODE_EXP_PAUSE_END, trial=indice + 1,
                       duracao_s=round(time.monotonic()
                                       - self._pausa_exp_t0, 3))
            self._contagem_retomada(lambda: self._run_trial(indice),
                                    "RETOMANDO")

        self._start_pause_phase(
            0, "PAUSA\n\nAguarde as orientações do experimentador.", _fim,
            confirmar=True,
            confirmar_texto="(experimentador: ESPAÇO ou P retoma)")

    def abort(self):
        """ESC/Ctrl+C: ABORTA a sessao e sai -- com saida GARANTIDA.

        Antes so' chamava QApplication.quit(); se a thread de tracking estivesse
        presa no Kinect/OpenCV (bancada de 25/09/2026) o `finally` do main()
        nunca voltava e o processo ficava vivo. Agora o `_panic` (definido no
        main) faz um teardown com tempo LIMITE e termina com os._exit.
        """
        if self._aborting:
            return
        self._aborting = True
        print("[paradigma] sessao ABORTADA pelo experimentador (ESC/Ctrl+C)",
              flush=True)
        self.stop()
        if self._panic is not None:
            self._panic("ESC/Ctrl+C do experimentador")
            return
        QApplication.quit()

    def info(self):
        """Linha de status para o painel: fase, trial e o que cada tecla faz."""
        cfg = self._cfg
        lista = self._active_trials if self._active_trials is not None \
            else cfg["trials"]
        total = len(lista)
        rotulo = "PRATICA " if self._pratica else ""
        if self._pausa_exp_ativa:
            fase = "PAUSA do experimentador: ESPACO/P retoma"
        elif self._pausa_pedida:
            fase = "pausa PEDIDA: entra ao fim desta trial"
        elif self._pause_esperando:
            # A pausa entre blocos so' termina com o ESPACO: o painel avisa
            # (e' o caminho "a prova de foco" do experimentador).
            fase = "PAUSA: ESPACO inicia o proximo bloco"
        elif self._pause_on_end is not None:
            fase = "espera em andamento (ESPACO pula)"
        else:
            fase = f"fase {self._state.phase or 'idle'}"
        return (f"bloco {self._bloco + 1}/{cfg['blocos']} | "
                f"{rotulo}trial {self._trial_index + 1}/{total} | {fase}")

    def set_panel(self, panel):
        """Liga (ou desliga, com None) o painel do experimentador.

        Separado do construtor porque o painel precisa dos callbacks do
        controlador, e o controlador precisa da janela: criar os dois no mesmo
        passo exigiria um objeto meio-construido.
        """
        self._panel = panel

    def _poll_hotkeys(self):
        """Consome as acoes dos hotkeys GLOBAIS na thread do Qt.

        O vigia (hotkeys.GlobalHotkeyWatcher) roda numa thread propria e so'
        enfileira strings; quem mexe no paradigma/Qt e' este tick, na thread
        principal. O tick tambem serve de pulso de Python durante a espera: e'
        ele que faz o Ctrl+C ser percebido em no maximo `HOTKEY_POLL_MS`.
        """
        acoes = {"pular": self.skip, "cancelar": self.cancel_trial,
                 "abortar": self.abort, "pausar": self.pause_trial}
        while True:
            try:
                acao = self._hotkeys.get_nowait()
            except queue.Empty:
                break
            if acao is None:                 # fio de encerramento
                continue
            handler = acoes.get(str(acao))
            if handler is None:
                continue
            print(f"[paradigma] hotkey global: {acao}", flush=True)
            handler()
            if self._aborting:
                return                       # o abort ja' esta' terminando o app
        if self._panel is not None:
            self._panel.set_status(self.info())
        QTimer.singleShot(HOTKEY_POLL_MS, self._poll_hotkeys)

    def stop(self):
        self._generation += 1
        self._pause_on_end = None
        self._pause_skip = False
        self._pause_esperando = False
        self._mi_pulse_active = False

    def _emit(self, code, **extra):
        """Publica um evento (codigo + legenda + instante + metadados)."""
        if getattr(self, "_pratica", False):
            # Trials de pratica marcam TODOS os seus eventos: a analise
            # exclui o que tiver `pratica=1` (e o 789 delimita o bloco).
            extra.setdefault("pratica", 1)
        evento = {
            "code": code,
            "nome": CODE_NAMES.get(code, "desconhecido"),
            "hora": time.strftime("%H:%M:%S"),
            "monotonic_s": round(time.monotonic(), 6),
        }
        evento.update(extra)
        self._queue.put(evento)

    # ------------------------------------------------------------- pausas
    def _start_pause_phase(self, seconds, prefix, on_end, confirmar=False,
                           confirmar_texto=None):
        """Pausa com contagem na tela.

        Args:
            seconds: duracao da contagem (s).
            prefix: texto fixo do topo (ex.: "PAUSA\\nBloco 1 de 5 concluido").
            on_end: callback chamado quando a espera REALMENTE termina.
            confirmar: True = a pausa NAO termina sozinha. Zerada a contagem
                (ou encurtada com ESPACO), a tela PARA em
                "PRESSIONE ESPACO PARA CONTINUAR" e so' um ESPACO NOVO chama
                `on_end`. E' o caso da pausa entre blocos.
            confirmar_texto: texto da tela de espera (None = PAUSE_CONFIRM_TEXT).

        Sem `confirmar` (preparacao, baseline) a fase segue sozinha ao zerar a
        contagem: sao trechos CRONOMETRADOS do protocolo, e o ESPACO so' os
        encurta como antes.
        """
        agora = time.monotonic()
        self._pause_inicio = agora
        self._pause_end = agora + float(seconds)
        self._pause_fim_contagem = 0.0
        self._pause_motivo = "tempo"
        self._pause_skip = False
        self._pause_prefix = prefix
        self._pause_on_end = on_end
        self._pause_confirmar = bool(confirmar)
        self._pause_confirmar_texto = (confirmar_texto or PAUSE_CONFIRM_TEXT)
        self._pause_esperando = False
        self._pause_confirm_t0 = 0.0
        self._pause_tick()

    def _pause_tick(self):
        if self._pause_on_end is None:
            return
        if self._pause_esperando:
            self._pause_confirmacao_tick()
            return
        remaining = self._pause_end - time.monotonic()
        venceu = remaining <= 0
        if venceu or self._pause_skip:
            if self._pause_confirmar:
                self._abra_confirmacao("tempo" if venceu else "espaco")
                return
            callback = self._pause_on_end
            self._pause_on_end = None
            callback()
            return
        minutos, segundos = divmod(int(remaining) + 1, 60)
        if self._pause_prefix:
            self._window.show_message(
                f"{self._pause_prefix}\n\n{minutos:02d}:{segundos:02d}\n\n"
                f"{PAUSE_SKIP_HINT}")
        self._schedule(250, self._pause_tick)

    def _abra_confirmacao(self, motivo):
        """Contagem encerrada (tempo ou ESPACO): PARA e espera o ESPACO.

        O `_pause_skip` que encerrou a contagem e' CONSUMIDO aqui: ele NAO vale
        como confirmacao (e' o mesmo toque que abriu esta tela). O proximo bloco
        so' comeca com um ESPACO NOVO, depois de `_pause_confirm_dwell` s com a
        tela "PRESSIONE ESPACO PARA CONTINUAR" a' vista.
        """
        agora = time.monotonic()
        self._pause_skip = False
        self._pause_esperando = True
        self._pause_end = 0.0
        self._pause_fim_contagem = agora
        self._pause_confirm_t0 = agora
        self._pause_motivo = motivo
        print(f"[paradigma] pausa encerrada pelo {motivo.upper()} "
              f"({agora - self._pause_inicio:.1f} s de contagem): aguardando "
              "ESPACO para iniciar o proximo bloco", flush=True)
        texto = self._pause_confirmar_texto
        if self._pause_prefix:
            texto = f"{self._pause_prefix}\n\n{texto}"
        self._window.show_message(texto)
        self._schedule(150, self._pause_tick)

    def _pause_confirmacao_tick(self):
        """Tela "PRESSIONE ESPACO": espera o ESPACO do experimentador.

        Um toque FISICO de ESPACO chega aqui DUAS vezes (atalho do Qt do
        `StimulusWindow` + vigia global de `hotkeys.py`), entao os pedidos de
        pular que chegarem nos primeiros `_pause_confirm_dwell` segundos sao
        DESCARTADOS: a confirmacao tem de ser um ESPACO novo, com a tela ja'
        visivel. Nada aqui inicia o bloco por tempo.
        """
        if self._pause_skip:
            self._pause_skip = False          # todo pedido e' consumido
            if (time.monotonic() - self._pause_confirm_t0
                    >= self._pause_confirm_dwell):
                callback = self._pause_on_end
                self._pause_on_end = None
                self._pause_esperando = False
                callback()
                return
            print("[paradigma] pausa: ESPACO ignorado (chegou junto com o que "
                  "encerrou a contagem; confirme com um ESPACO novo)",
                  flush=True)
        self._schedule(150, self._pause_tick)

    # --- abertura da sessao ---
    def _begin_preparation(self):
        """Fase de PREPARACAO (~10 min): EEG, Kinect e sinal; ESPACO inicia.

        A tela mostra o PAINEL DE IMPEDANCIAS ao vivo (#23/#24): o
        experimentador acompanha canal a canal e so' inicia a sessao (ESPACO)
        quando todos os eletrodos estao dentro do limite.
        """
        if not self._cfg.get("preparacao", True):
            self._entrada_sessao()
            return
        self._prep_active = True
        self._prep_tick()
        print("[paradigma] PREPARACAO: aguardando ESPACO para iniciar "
              "(painel de impedancias ativo)", flush=True)
        self._start_pause_phase(1e9, "", self._entrada_sessao)

    def _priming_file(self, indice):
        """Caminho do arquivo do clipe de priming da trial (#7) ou None.

        Nome: <pasta_priming>/tNNN_<condicao>.avi -- o indice e' o numero da
        trial na sessao (1-based), o que permite cruzar o clipe com o JSON de
        eventos e com o CSV de EEG sem ambiguidade.
        """
        if not self._cfg.get("salvar_priming", True):
            return None
        if self._pratica:
            return None          # pratica nao gera clipe em disco
        pasta = self._cfg.get("priming_dir") or ""
        if not pasta:
            return None
        trial = self._cfg["trials"][indice]
        return os.path.join(pasta,
                            f"t{indice + 1:03d}_{trial['condicao']}.avi")

    def _prep_tick(self):
        """Refresca a tela de preparacao com a tabela de impedancias atual."""
        if not getattr(self, "_prep_active", False):
            return
        valores, texto = self._state.impedance_snapshot()
        if not texto:
            texto = "(medindo impedancias...)"
        veredito = ""
        if valores:
            ativos = _indices_ativos(len(valores))
            bons = sum(1 for i in ativos
                       if valores[i] is not None
                       and 0 <= valores[i] <= IMPEDANCE_LIMIT_KOHM)
            marca = "TODOS OK" if bons == len(ativos) else "VER ELETRODOS"
            veredito = (f"ELETRODOS: {bons}/{len(ativos)} BONS "
                        f"({marca}, <= {IMPEDANCE_LIMIT_KOHM:g} kOhm)\n\n")
        rotulo_sessao = (f"SESSAO {self._cfg['sessao']} de "
                         f"{self._cfg.get('sessoes', SESSIONS)}\n\n"
                         if self._cfg.get("sessao") else "")
        self._window.show_message(
            rotulo_sessao +
            "PREPARACAO\n\n"
            "1) Eletrodos / impedancia (abaixo; medida ao abrir o programa,\n"
            "   com o stream parado -- para medir de novo, feche e reabra ou\n"
            "   use --impedancia)\n"
            "2) Instrucoes + pratica\n"
            "3) Calibracao do Kinect\n"
            "4) Teste de sinal\n\n"
            f"{veredito}{texto}\n\n"
            f"{self._linha_sensores()}"
            "ESPACO inicia")
        self._schedule(1000, self._prep_tick)

    def _linha_sensores(self):
        """Estado dos IMUs na tela de PREPARACAO (02/12/2026).

        No piloto de 02/12 o hotspot estava DESLIGADO e os dois IMUs ficaram
        sem nenhum pacote a sessao inteira; o alarme so' apareceu no console.
        Agora a tela do experimentador mostra cada lado antes do ESPACO.
        """
        status = self._cfg.get("status_sensores")
        if status is None:
            return ""
        try:
            return str(status()) + "\n\n"
        except Exception as exc:              # noqa: BLE001
            return f"(estado dos sensores indisponivel: {exc})\n\n"

    # --- entrada da sessao: instrucoes -> pratica -> sessao real (#55) ---
    def _entrada_sessao(self):
        """Preparacao acabou: instrucoes e pratica ANTES da sessao real.

        A pratica roda ANTES do CODE_SESSION (32766): os trials de teste
        ficam fora da janela de analise mesmo que o CSV os grave (todos os
        seus eventos levam `pratica=1` e o codigo 789 delimita o bloco).
        """
        self._prep_active = False
        if self._cfg.get("instrucoes", True):
            self._begin_instructions()
        else:
            self._begin_session()

    def _begin_instructions(self):
        """Slides de instrucao (ESPACO avanca) -> demo dos simbolos -> pratica."""
        print("[paradigma] INSTRUCOES: "
              f"{len(self._slides())} slides + demo dos simbolos + "
              f"{self._cfg.get('trials_teste', 0)} trials de pratica",
              flush=True)
        self._show_slide(0)

    def _slides(self):
        video = self._cfg.get("video_instrucao") or None
        if video and not os.path.isfile(str(video)):
            video = None
        return slides_instrucao(video)

    def _show_slide(self, indice):
        slides = self._slides()
        if indice >= len(slides):
            self._demo_simbolos(0)
            return
        seguinte = lambda: self._show_slide(indice + 1)  # noqa: E731
        slide = slides[indice]
        if isinstance(slide, dict) and slide.get("tipo") == "diagrama":
            cfg = self._cfg
            try:
                imagem = desenhar_diagrama_trial(
                    cfg["home_sec"], cfg["me_sec"], cfg["video_sec"],
                    cfg["mi_sec"], cfg.get("pos_mi_sec", 0.0))
                self._window.show_video_frame(imagem)
                self._pause_on_end = seguinte
                self._pause_skip = False
                self._pause_esperando = False
                self._espaco_tick()
            except Exception as exc:          # noqa: BLE001 - nunca travar
                print(f"[paradigma] diagrama do trial falhou ({exc})",
                      flush=True)
                seguinte()
            return
        if isinstance(slide, dict) and slide.get("tipo") == "video":
            self._video_avanca(seguinte, slide["arquivo"])
            return
        self._espaco_avanca(seguinte, slide)

    def _video_avanca(self, callback, caminho):
        """Video de demonstracao em LOOP ate' o ESPACO (02/12/2026)."""
        import cv2
        cap = cv2.VideoCapture(str(caminho))
        if not cap.isOpened():
            print(f"[paradigma] video de instrucao nao abriu: {caminho}",
                  flush=True)
            callback()
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        passo_ms = int(max(15, 1000.0 / min(max(fps, 5.0), 60.0)))
        print(f"[paradigma] video de instrucao: {caminho} (ESPACO avanca)",
              flush=True)

        def _fim():
            cap.release()
            callback()

        self._pause_on_end = _fim
        self._pause_skip = False
        self._pause_esperando = False

        def _quadro():
            if self._pause_on_end is not _fim:
                cap.release()
                return
            if self._pause_skip:
                self._pause_on_end = None
                self._pause_skip = False
                _fim()
                return
            ok, q = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)    # loop
                ok, q = cap.read()
            if ok:
                rgb = cv2.cvtColor(q, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                img = QImage(rgb.data, w, h, 3 * w,
                             QImage.Format_RGB888).copy()
                self._window.show_video_frame(img)
            self._schedule(passo_ms, _quadro)

        _quadro()

    def _demo_simbolos(self, indice):
        """Mostra os 4 cues da sessao em sequencia (1,2 s cada)."""
        condicoes = list(CONDITIONS)
        if indice >= len(condicoes):
            self._inicio_pratica()
            return
        objeto, mao = condicoes[indice]
        self._window.show_condition(objeto, mao)
        print(f"[paradigma] demo do simbolo: {objeto}/{mao}", flush=True)
        self._schedule(1200, lambda: self._demo_simbolos(indice + 1))

    def _inicio_pratica(self):
        total = int(self._cfg.get("trials_teste", 0))
        if total <= 0:
            self._begin_session()
            return
        self._espaco_avanca(
            self._start_practice,
            f"PRATICA\n\nAgora {total} trials de TESTE "
            "(nao contam na sessao).\nExecute e imagine como na sessao "
            "real.\n\nESPACO comeca")

    def _start_practice(self):
        self._pratica = True
        self._active_trials = build_practice_list(
            int(self._cfg.get("trials_teste", 0)))
        print(f"[paradigma] PRATICA: {len(self._active_trials)} trials "
              "(marcadores com pratica=1; inicio 789)", flush=True)
        self._run_trial(0)

    def _end_practice(self):
        self._pratica = False
        self._active_trials = None
        self._bloco = 0
        # Zera o contador: sem isto o painel mostrava "trial 8/100" durante
        # todo o baseline (relato de 01/12/2026) e parecia que a sessao real
        # tinha andado 8 trials e voltado a zero.
        self._trial_index = 0
        self._window.show_trial_progress(0, len(self._cfg["trials"]))
        print("[paradigma] pratica concluida", flush=True)
        self._espaco_avanca(
            self._begin_session,
            "PRATICA CONCLUIDA\n\nAgora comeca a sessao REAL "
            f"({len(self._cfg['trials'])} trials).\n\nESPACO inicia "
            "(baseline + calibracao)")

    def _espaco_avanca(self, callback, texto):
        """Tela de texto SEM contagem: ESPACO avanca para o callback."""
        self._window.show_message(texto)
        self._pause_on_end = callback
        self._pause_skip = False
        self._pause_esperando = False     # esta tela nao e' a de confirmacao
        self._espaco_tick()

    def _espaco_tick(self):
        if self._pause_on_end is None:
            return
        if self._pause_skip:
            callback = self._pause_on_end
            self._pause_on_end = None
            self._pause_skip = False
            callback()
            return
        self._schedule(150, self._espaco_tick)

    def _begin_session(self):
        """Baseline (olhos ABERTOS e depois FECHADOS) -> palmas -> origem."""
        callback = self._cfg.get("on_session_start")
        if callback is not None:
            try:
                callback()
            except Exception as exc:
                print(f"[paradigma] aviso: on_session_start falhou ({exc})",
                      flush=True)
        cfg = self._cfg
        # O evento de inicio leva a SESSAO (1/2) para a analise separar as duas
        # sessoes do participante sem depender do nome do arquivo.
        extras_sessao = {}
        if cfg.get("sessao"):
            extras_sessao = {"sessao": cfg["sessao"],
                             "sessoes_por_participante":
                                 cfg.get("sessoes", SESSIONS),
                             "protocolo_versao": PROTOCOL_VERSION}
        self._emit(CODE_SESSION, **extras_sessao)
        trial_sec = (cfg["home_sec"] + cfg["me_sec"] + cfg["video_sec"]
                     + cfg["mi_sec"] + cfg.get("pos_mi_sec", 0.0))
        rotulo_sessao = (f"sessao {cfg['sessao']}/"
                         f"{cfg.get('sessoes', SESSIONS)} | "
                         if cfg.get("sessao") else "")
        print(f"[paradigma] {rotulo_sessao}sessao iniciada | "
              f"{len(cfg['trials'])} trials | "
              f"{cfg['blocos']} blocos de {cfg['trials_por_bloco']} | "
              f"trial {trial_sec:g} s "
              f"(ME {cfg['me_sec']:g} + pausa {cfg['video_sec']:g} + "
              f"MI {cfg['mi_sec']:g} + pausa {cfg.get('pos_mi_sec', 0.0):g})",
              flush=True)
        # 21/10/2026 (pedido do experimentador no trial real): o baseline tem
        # uma TELA DE INSTRUCAO antes de comecar (explica a ordem -- olhos
        # FECHADOS e depois ABERTOS -- e os bips) e ESPACO para iniciar; os
        # passos so' sao montados/armados no callback `_preparar_baseline`.
        self._espaco_avanca(self._preparar_baseline, BASELINE_INSTRUCAO)

    def _preparar_baseline(self):
        """Monta e inicia as etapas do baseline.

        Ordem (01/12/2026, decidida com o usuario): olhos ABERTOS e DEPOIS
        olhos FECHADOS, 2 min cada -- a mesma ordem do BCI Competition IV
        2a/2b e de Dreyer 2023. (De 21/10 a 01/12 era FECHADOS -> ABERTOS.)
        A tela de `BASELINE_INSTRUCAO` anuncia exatamente esta ordem. Cada
        etapa tem um BIP no inicio e outro no fim (ver `_run_next_baseline`).
        O repouso ativo saiu do padrao (BASELINE_REST_SEC = 0).
        """
        cfg = self._cfg
        self._baseline_steps = []
        if cfg["olhos_abertos"] > 0:
            self._baseline_steps.append(
                ("olhos ABERTOS (olhe o ponto de fixacao)",
                 CODE_EYES_OPEN, cfg["olhos_abertos"]))
        if cfg["olhos_fechados"] > 0:
            self._baseline_steps.append(
                ("olhos FECHADOS (relaxe, sem dormir)",
                 CODE_EYES_CLOSED, cfg["olhos_fechados"]))
        if cfg["repouso_ativo"] > 0:
            self._baseline_steps.append(
                ("repouso ATIVO (maos na posicao inicial)",
                 CODE_BASELINE_REST, cfg["repouso_ativo"]))
        self._run_next_baseline()

    def _run_next_baseline(self):
        if not self._baseline_steps:
            if self._cfg.get("sync_palma", True):
                self._sync_palma_start()
            else:
                self._origin_calibration()
            return
        label, code, seconds = self._baseline_steps.pop(0)
        self._emit(code)
        self._state.set_phase(PHASE_IDLE, cue="", message=label)
        print(f"[paradigma] baseline: {label} por {seconds:g} s", flush=True)
        # BIP de INICIO da etapa (tom agudo): o participante sabe que comecou
        # sem precisar olhar a tela (que fica sem contagem, so' o texto).
        _beep_async(BASELINE_BEEP_INICIO_HZ, BASELINE_BEEP_MS)
        prefixo = (f"BASELINE\n\n{label.upper()}\n\n"
                   "O BIP marcou o INÍCIO desta etapa.\n"
                   "Aguarde o BIP do FINAL.")

        def _terminou_etapa():
            # BIP de FIM (tom mais grave) e breve espera para nao colar no BIP
            # de INICIO da proxima etapa.
            _beep_async(BASELINE_BEEP_FIM_HZ, BASELINE_BEEP_MS)
            self._schedule(BASELINE_GAP_SEC * 1000, self._run_next_baseline)

        self._start_pause_phase(seconds, prefixo, _terminou_etapa)

    # --- sincronizacao EEG/video/IMU por palmas ---
    def _sync_palma_start(self):
        """Tres palmas guiadas por BIPE para alinhar EEG, video e IMU.

        Cada BIPE emite CODE_SYNC_CLAP (785) no EEG e toca o bipe no mesmo
        instante. A palma aparece no Kinect/auxiliares e gera um pico de
        aceleracao no IMU da mao; depois da sessao comparamos os tres relogios
        pelo instante do bipe.

        02/12/2026 (piloto): antes as palmas vinham logo depois do baseline de
        olhos FECHADOS, a cada 2 s e sem aviso -- as duas primeiras se
        perderam. Agora ha' uma tela de instrucao (ESPACO do experimentador,
        que tambem da' tempo de abrir os olhos) e uma contagem 3-2-1 visivel
        antes de CADA palma; o BIPE cai no "zero".
        """
        self._sync_palma_i = 0
        self._state.set_phase(PHASE_IDLE, message="Sincronizacao por palmas")
        print("[sync] fase de palmas: instrucao na tela; ESPACO inicia as 3 "
              "palmas (contagem 3-2-1 antes de cada BIPE)", flush=True)
        self._espaco_avanca(self._sync_palma_next, SYNC_PALMA_INSTRUCAO)

    def _sync_palma_next(self):
        total = int(SYNC_PALMA_COUNT)
        if getattr(self, "_sync_palma_i", 0) >= total:
            self._window.show_message(
                "SINCRONIZAÇÃO CONCLUÍDA\n\n"
                "Obrigado. Agora apoie a mão PARADA na mesa\n"
                "para calibrar a origem.")
            self._schedule(2500, self._origin_calibration)
            return
        self._sync_palma_i = int(getattr(self, "_sync_palma_i", 0)) + 1
        indice = self._sync_palma_i
        passos = max(1, int(round(SYNC_PALMA_DELAY_SEC)))
        self._window.show_message(
            f"PALMA {indice} de {total}\n\nPrepare as mãos...")
        for k in range(passos):
            self._schedule(600 + k * 1000,
                           lambda k=k: self._window.show_countdown(passos - k))
        self._schedule(600 + passos * 1000, lambda: self._sync_palma_bipe(
            indice, total))

    def _sync_palma_bipe(self, indice, total):
        # Marcador e bipe no MESMO passo; o audio/video/IMU sao posteriores.
        self._emit(CODE_SYNC_CLAP, indice=indice, total=total, tipo="palma")
        _beep_async(880, 250)
        self._window.show_message(f"PALMA!\n\n({indice} de {total})")
        print(f"[sync] palma {indice}/{total} (marcador {CODE_SYNC_CLAP})",
              flush=True)
        self._schedule(int(SYNC_PALMA_INTERVAL_SEC * 1000),
                       self._sync_palma_next)
    # --- calibracao de origem (mao apoiada na mesa = 0,0,0) ---
    def _origin_calibration(self):
        # Se os elos do braco ainda nao estao calibrados (primeira sessao ou
        # modelo apagado), aproveita os 10 s da origem para medi-los: e o
        # momento em que a mao fica mais parada na mesa.
        need_arm = self._state.needs_arm_calibration
        self._emit(CODE_ORIGIN_START)
        self._state.set_phase(PHASE_ORIGIN, message="Mao parada na mesa")
        self._state.start_origin_collection(ORIGIN_CAL_SEC, measure_arm=need_arm)
        mensagem = (f"Calibracao da origem ({ORIGIN_CAL_SEC:g} s)\n"
                    "Apóie a mao PARADA na mesa")
        if need_arm:
            mensagem += "\n(medindo tambem os elos do braco)"
        self._window.show_message(mensagem)
        print(f"[paradigma] calibracao de origem: {ORIGIN_CAL_SEC:g} s"
              + (" (medindo elos do braco)" if need_arm else ""), flush=True)
        self._schedule(ORIGIN_CAL_SEC * 1000, self._origin_done)

    def _origin_done(self):
        ok = self._state.finish_origin_collection()
        origin_xyz, origin_rpy = self._state.origin_snapshot()
        self._emit(CODE_ORIGIN_END)
        self._window.show_message("Origem calibrada. Relaxe a mao.")
        if origin_xyz is None:
            print("[paradigma] AVISO: origem nao definida; os valores KT_* "
                  "no CSV ficarao ABSOLUTOS (ver JSON de eventos)")
        else:
            print(f"[paradigma] origem: xyz={np.round(origin_xyz, 4)} "
                  f"rpy={np.round(origin_rpy, 2)} (ok={ok})")
        self._schedule(2000, self._countdown)

    def _countdown(self):
        n = self._cfg["contagem"]
        self._window.show_message("Prepare-se...")
        for k in range(n):
            self._schedule(k * 1000, lambda k=k: self._window.show_countdown(n - k))
        self._schedule(n * 1000, lambda: self._run_trial(0))

    # --- trial (22 s: home 2 + cue/ME 8 + animacao 4 + MI 8) ---
    def _run_trial(self, index):
        cfg = self._cfg
        lista = self._active_trials if self._active_trials is not None \
            else cfg["trials"]
        total = len(lista)
        if index >= total:
            if self._pratica:
                self._end_practice()
            else:
                self._finish()
            return
        self._trial_index = index
        self._em_pos_mi = False
        trial = lista[index]
        self._window.show_trial_progress(index + 1, total, pratica=self._pratica)
        self._window.show_home()
        self._state.set_phase(PHASE_HOME, cue="")
        self._emit(CODE_TRIAL_PRACTICE if self._pratica else CODE_TRIAL,
                   bloco=self._bloco + 1, trial=index + 1,
                   objeto=trial["objeto"], mao=trial["mao"],
                   condicao=trial["condicao"])
        rotulo = "PRATICA " if self._pratica else ""
        print(f"[paradigma] {rotulo}trial {index + 1}/{total} "
              f"({trial['condicao']})", flush=True)
        # REPOUSO (mao no home) -> CUE + ME
        self._schedule(cfg["home_sec"] * 1000,
                       lambda: self._start_cue_me(trial))

    def _start_cue_me(self, trial):
        """CUE na tela + inicio da execucao motora (mesma imagem volta na MI)."""
        cfg = self._cfg
        objeto, mao = trial["objeto"], trial["mao"]
        self._window.show_condition(objeto, mao)
        self._state.set_phase(PHASE_ME, cue=trial["condicao"])
        # Codigos: mao no onset do cue; ME e condicao logo depois. Os offsets
        # evitam colisao na coluna Marker (um codigo por amostra).
        self._emit(CODE_HAND[mao], objeto=objeto, mao=mao,
                   condicao=trial["condicao"], bloco=self._bloco + 1,
                   trial=self._trial_index + 1)
        if cfg.get("bipe_inicio_me", True):
            # Inicio da ME (pedido de 02/12/2026): o mesmo tom agudo do onset
            # da MI, no mesmo passo do marcador da mao -- ME e MI passam a ter
            # o mesmo estimulo auditivo no onset.
            _beep_async(MI_BEEP_FREQ, MI_BEEP_MS)
        self._schedule(50, lambda: self._emit(CODE_ME_START))
        self._schedule(100, lambda: self._emit(
            CODE_CONDITION[(objeto, mao)], objeto=objeto, mao=mao,
            condicao=trial["condicao"], bloco=self._bloco + 1,
            trial=self._trial_index + 1))
        self._schedule(cfg["me_sec"] * 1000, self._start_video_pause)

    def _start_video_pause(self):
        """Fim da ME -> pausa de 4 s antes da MI.

        Protocolo 2.2-pose: o padrao e' uma PAUSA NEUTRA (soltar o objeto e
        descansar a mao). A animacao esquematica do protocolo anterior fica
        disponivel apenas como opcao (`--animacao-me`); o video real continua
        no caminho legado (`--video-real`).
        """
        self._emit(CODE_ME_END)
        if self._cfg.get("bipe_fim", True):
            # Fim do hold da ME (01/12/2026): tom grave = "acabou, solte".
            _beep_async(FIM_FASE_BEEP_HZ, FIM_FASE_BEEP_MS)
        if self._cfg.get("video_real", False):
            self._start_video_pause_legado()
        elif self._cfg.get("animacao_me", False):
            self._start_animacao()
        else:
            self._start_pausa_me()

    def _start_pausa_me(self):
        """Pausa neutra de 4 s entre ME e MI (protocolo 2.2-pose)."""
        cfg = self._cfg
        if cfg["video_sec"] <= 0:
            self._start_mi()
            return
        self._emit(CODE_ANIM_START, tipo="pausa_me")
        self._state.set_phase(PHASE_IDLE, cue="")
        mensagem = ("PAUSA\n\nSolte o objeto e descanse a mao.\n\n"
                    "Aguarde o bipe para imaginar o movimento.")
        self._window.show_message(mensagem)
        print(f"[paradigma] pausa pos-ME ({cfg['video_sec']:g} s)", flush=True)
        self._schedule(int(cfg["video_sec"] * 1000), self._start_mi)

    def _start_animacao(self):
        """ANIMACAO ESQUEMATICA (4 s) entre a ME e a MI.

        Fundo neutro, mesa, home, alvo (garrafa a direita / bola a esquerda) e
        ponto percorrendo a trajetoria. A tela NAO mostra a mao do participante
        nem o video do Kinect: e' um esquema do movimento pedido. O codigo 794
        e' emitido no inicio (mesmo codigo do antigo video, por compatibilidade
        das analises).
        """
        cfg = self._cfg
        self._emit(CODE_ANIM_START)
        if cfg["video_sec"] <= 0:            # --sem-video: pula a animacao
            self._start_mi()
            return
        lista = self._active_trials if self._active_trials is not None \
            else cfg["trials"]
        trial = lista[self._trial_index]
        self._state.set_phase(PHASE_ANIM, cue=trial["condicao"])
        mostrar = getattr(self._window, "show_animation", None)
        if mostrar is not None:
            mostrar(trial["objeto"], trial["mao"], cfg["video_sec"])
        print(f"[paradigma] animacao esquematica ({trial['condicao']}, "
              f"{cfg['video_sec']:g} s)", flush=True)
        self._anim_deadline = time.monotonic() + cfg["video_sec"]
        self._schedule(max(1, int(1000.0 / ANIM_FPS)), self._anim_tick)

    def _anim_tick(self):
        """Repinta a animacao ate' a deadline; depois inicia a MI."""
        if time.monotonic() >= self._anim_deadline:
            self._start_mi()
            return
        tick = getattr(self._window, "anim_tick", None)
        if tick is not None:
            tick()
        self._schedule(max(1, int(1000.0 / ANIM_FPS)), self._anim_tick)

    def _start_video_pause_legado(self):
        """LEGADO (--video-real): PAUSA com o video real em camera lenta (0,5x)."""
        cfg = self._cfg
        self._emit(CODE_SLOWMO_START)
        self._state.set_phase(PHASE_VIDEO)
        if cfg["video_sec"] <= 0:
            self._start_mi()
            return
        self._state.request_slowmo(
            destino=self._priming_file(self._trial_index))
        print("[paradigma] pausa + video em camera lenta (0,5x) [LEGADO]",
              flush=True)
        self._video_deadline = time.monotonic() + cfg["video_sec"]
        self._video_t0_ini = self._video_deadline - cfg["video_sec"]
        self._video_t0 = None            # ancora quando o clipe CHEGAR
        self._video_passo = None
        self._video_idx = -1
        self._video_aviso_feito = False
        self._schedule(int(1000 / SLOWMO_CAPTURE_FPS), self._video_tick)

    def _video_tick(self):
        """Toca o clipe cobrindo exatamente o tempo RESTANTE da pausa.

        O clipe NAO e' consumido quadro-a-quadro (o buffer do Kinect capta
        devagar -- o laço roda 3x MediaPipe por iteracao -- entao o clipe
        acabava em 0,2-0,4 s e a tela congelava no ultimo quadro ate' o fim
        da pausa: sintoma de 30/09/2026). Aqui o indice vem do RELOGIO, com
        passo = restante/n: os quadros sao ESPACADOS para terminar
        EXATAMENTE na deadline -- nunca antes (nao congela; a pose final do
        movimento aparece) e nunca depois (a MI comeca com o cue). Com o
        clipe cheio (1 s de movimento na pausa de 2 s) o passo da ~0,5x, como
        pede o protocolo; com clipe curto (buffer lento) o mesmo clipe e'
        espacado em vez de acabar cedo. So' repinta quando o indice muda
        (evita copias de QImage a 30 Hz). Sem clipe, mostra um AVISO na tela
        (metade da pausa) para o operador saber que e' o sensor e nao o
        paradigma.
        """
        agora = time.monotonic()
        if agora >= self._video_deadline:
            self._state.clear_video()
            self._start_mi()
            return
        quadros, dur_real = self._state.video_snapshot()
        if quadros:
            if self._video_passo is None:
                self._video_t0 = agora
                restante = max(self._video_deadline - agora, 1e-3)
                self._video_passo = max(1e-3, restante / len(quadros))
                if dur_real > restante * 1.2:
                    # Tracking atrasado/captura rara: o clipe nao cabe no
                    # 0,5x da pausa. O playback encaixa (nao congela), mas a
                    # camera lenta fica mais rapida que o protocolo -- avisa.
                    print(f"[video] AVISO: clipe de {dur_real:.2f} s de "
                          f"movimento em so' {restante:.2f} s de pausa "
                          "(tracking atrasado?); playback > 0,5x", flush=True)
            decorrido = max(agora - self._video_t0, 0.0)
            idx = min(len(quadros) - 1,
                      int(decorrido / self._video_passo))
            if idx != self._video_idx:
                self._video_idx = idx
                self._window.show_video_frame(self._to_qimage(quadros[idx]))
        else:
            # Clipe NUNCA CHEGOU (Kinect mudo/sem frame): em vez de deixar a
            # tela presa na cue sem explicacao, avisa o operador uma unica
            # vez que e' o SENSOR e nao o paradigma. So' depois da metade da
            # pausa para nao piscar o aviso quando o clipe so' esta atrasado;
            # se o clipe CHEGAR depois, o show_video_frame normal sobrescreve.
            fracao = 1.0 - max(self._video_deadline - agora, 0.0) / max(
                self._video_deadline - self._video_t0_ini, 1e-3)
            if not self._video_aviso_feito and fracao >= 0.5:
                self._video_aviso_feito = True
                self._window.show_video_aviso(
                    "VIDEO INDISPONIVEL\n(Kinect sem frame)")
                print("[video] AVISO: clipe de priming nao chegou "
                      "(Kinect sem frame?); pausa segue sem video", flush=True)
        self._schedule(int(1000 / SLOWMO_CAPTURE_FPS), self._video_tick)

    @staticmethod
    def _to_qimage(frame):
        """ndarray BGR (Kinect) -> QImage (copia: o buffer pode ser reusado)."""
        height, width = frame.shape[:2]
        if frame.ndim == 3 and frame.shape[2] == 3:
            image = QImage(frame.data, width, height, 3 * width,
                           QImage.Format_BGR888)
        else:
            image = QImage(frame.data, width, height, 4 * width,
                           QImage.Format_ARGB32)
        return image.copy()

    def _start_mi(self):
        """MI: BIPE no onset + tela neutra "AGORA IMAGINE" (imaginacao).

        (19/10/2026) A MI NAO mostra mais o cue: o participante ficava
        olhando para o SIMBOLO em vez de imaginar (a tela distrai a
        mentalizacao -- pedido da bancada). O onset da janela vem do BIPE
        sonoro (thread propria: nao bloqueia o Qt) e a tela vira apenas o
        texto MI_TEXTO -- olhar para DENTRO.

        Opcoes OPT-IN (14/10/2026):
        --mi-desenho    -> pulse suave do TEXTO durante a MI (ajuda a
                           mentalizacao; padrao DESLIGADO porque muda o que o
                           participante ve -- comparar condicoes exige cuidado);
        --mi-auto-onset -> o timer da MI so' comeca quando o KINECT VE o
                           movimento (onset, marcador 795; o bipe so' toca
                           nesse onset); --mi-auto-timeout limita a espera.
                           Padrao DESLIGADO: a janela fixa pos-cue e' o que a
                           maioria dos estudos de MI usa e mantem o alvo
                           epocado no tempo (com auto o onset e' que ancora
                           a epoca; janela de reacao varia).
        --mi-animacao   -> anima a trajetoria REAL da ME durante a MI (8 s):
                           caminho (linha), marcador movel, home/alvo, objeto
                           acompanhando nas fases de levantamento/retorno.
                           Padrao LIGADO (o usuario pediu). Use --sem-mi-animacao
                           para desligar (cai no esquema generico de 4 fases).
        """
        cfg = self._cfg
        self._mi_ending = False
        self._mi_anim_deadline = 0.0
        self._emit(CODE_MI_START)
        trial = (self._active_trials if self._active_trials is not None
                 else cfg["trials"])[self._trial_index]
        self._state.set_phase(PHASE_MI, cue=trial["condicao"])
        # (19/10) A janela estava em modo "video" (quadro do clipe da
        # pausa); `show_mi` troca o modo -- o bug antigo do quadro
        # CONGELADO na MI inteira (30/09) morria aqui e continua morto.
        # A MI mostra APENAS o texto (sem cue/mao/objeto): olhar para o
        # estimulo distrai a imaginacao. O bipe marca o onset; com
        # --mi-auto-onset ele so' toca quando o Kinect ve o MOVIMENTO
        # (o inicio real da janela da imaginacao).
        self._mi_pulse_active = bool(cfg.get("mi_desenho", False))

        # Check if MI animation with real trajectory is enabled
        mi_anim_enabled = bool(cfg.get("mi_animacao", True))
        if mi_anim_enabled:
            # Get the real trajectory from ME
            mi_traj = self._state.get_mi_traj()
            if mi_traj and len(mi_traj) >= 2:
                # Start MI animation with real trajectory
                self._emit(CODE_MI_ANIM_START, trial=self._trial_index + 1,
                           condicao=trial["condicao"], bloco=self._bloco + 1)
                self._window.show_mi_animation(
                    trial["objeto"], trial["mao"], mi_traj, cfg["mi_sec"])
                self._mi_anim_deadline = time.monotonic() + cfg["mi_sec"]
                self._schedule(max(1, int(1000.0 / ANIM_FPS)), self._mi_anim_tick)
            else:
                # Fallback: no real trajectory, use generic text display
                mi_anim_enabled = False

        if not cfg.get("mi_auto_onset", False):
            _beep_async(MI_BEEP_FREQ, MI_BEEP_MS)

        if not mi_anim_enabled:
            # Standard MI: just text display
            self._window.show_mi(pulsante=self._mi_pulse_active)
            if self._mi_pulse_active:
                self._mi_pulse_tick()
        if cfg.get("mi_auto_onset", False):
            _ = self._state.take_mi_onset()      # limpa marca velha
            self._mi_deadline = (time.monotonic()
                                 + float(cfg.get("mi_auto_timeout", 4.0)))
            print("[paradigma] MI aguardando o MOVIMENTO (onset) para "
                  "comecar a janela da imaginacao", flush=True)
            self._mi_onset_tick()
            return
        self._schedule(cfg["mi_sec"] * 1000, self._end_mi)

    def _mi_onset_tick(self):
        """--mi-auto-onset: espera o onset (ou o timeout) e entao cronometra."""
        if not self._cfg.get("mi_auto_onset", False):
            return
        if self._state.take_mi_onset():
            _beep_async(MI_BEEP_FREQ, MI_BEEP_MS)
            print(f"[paradigma] onset na MI: janela da imaginacao comeca "
                  f"agora ({self._cfg['mi_sec']:g} s)", flush=True)
            self._schedule(self._cfg["mi_sec"] * 1000, self._end_mi)
            return
        if time.monotonic() >= self._mi_deadline:
            print("[paradigma] AVISO: sem MOVIMENTO na MI dentro de "
                  f"{self._cfg.get('mi_auto_timeout', 4.0):g} s "
                  "(Kinect perdeu a mao?); seguindo para o proximo trial",
                  flush=True)
            self._end_mi()
            return
        self._schedule(100, self._mi_onset_tick)

    def _mi_pulse_tick(self):
        """--mi-desenho: repinta a tela da MI em ~8 Hz para pulsar o cue."""
        if not self._mi_pulse_active:
            return
        self._window.pulse_tick()
        self._schedule(120, self._mi_pulse_tick)

    def _mi_anim_tick(self):
        """Repinta a animacao da MI (trajetoria real) ate' a deadline.

        NAO encerra a MI: o fim e' do timer normal (`_schedule(mi_sec,
        _end_mi)`) ou do `_mi_onset_tick` no modo auto-onset. Antes este tick
        tambem chamava `_end_mi`, e o timer normal chamava de novo: a MI
        avancava DOIS trials.
        """
        if time.monotonic() >= self._mi_anim_deadline:
            return
        tick = getattr(self._window, "mi_anim_tick", None)
        if tick is not None:
            tick()
        self._schedule(max(1, int(1000.0 / ANIM_FPS)), self._mi_anim_tick)

    def _end_mi(self):
        if getattr(self, "_mi_ending", False):
            return
        self._mi_ending = True
        cfg = self._cfg
        self._mi_pulse_active = False
        self._emit(CODE_MI_END)
        if cfg.get("bipe_fim", True):
            # Fim da imaginacao (01/12/2026): mesmo tom grave do fim da ME.
            _beep_async(FIM_FASE_BEEP_HZ, FIM_FASE_BEEP_MS)
        # Emit MI animation end event if animation was running
        if hasattr(self, "_mi_anim_deadline") and self._mi_anim_deadline > 0:
            lista = (self._active_trials if self._active_trials is not None
                     else cfg["trials"])
            condicao = (lista[self._trial_index]["condicao"]
                        if 0 <= self._trial_index < len(lista) else "")
            self._emit(CODE_MI_ANIM_END, trial=self._trial_index + 1,
                       condicao=condicao, bloco=self._bloco + 1)
            self._mi_anim_deadline = 0
        self._state.set_phase(PHASE_IDLE, cue="")
        # Pausa de 2 s depois da MI (protocolo 2.2-pose).
        self._emit(CODE_POS_MI_PAUSE_START,
                   duracao_s=float(cfg.get("pos_mi_sec", POST_MI_PAUSE_SEC)))
        self._window.show_message(
            "PAUSA\n\nRelaxe a mao.\n\nO proximo trial comeca em instantes.")
        proximo = self._trial_index + 1
        self._em_pos_mi = True
        self._schedule(
            int(float(cfg.get("pos_mi_sec", POST_MI_PAUSE_SEC)) * 1000),
            lambda: self._advance_after_mi(proximo))

    def _advance_after_mi(self, proximo):
        """Encerra a pausa pos-MI e segue para o proximo trial/bloco/fim."""
        self._emit(CODE_POS_MI_PAUSE_END)
        self._em_pos_mi = False
        cfg = self._cfg
        lista = self._active_trials if self._active_trials is not None \
            else cfg["trials"]
        fim_de_bloco = (not self._pratica and proximo < len(lista)
                        and proximo % cfg["trials_por_bloco"] == 0)
        if self._pausa_pedida:
            self._pausa_pedida = False
            if proximo < len(lista) and not fim_de_bloco:
                # Pausa pedida na pausa pos-MI: nada a descartar.
                self._entrar_pausa_exp(proximo, "pedida apos a MI")
                return
            # fim de bloco/sessao: a pausa entre blocos ja' para a sessao.
        if self._pratica:
            # Pratica nao tem blocos/pausa: trials seguidos ate' acabar.
            self._run_trial(proximo)
        elif proximo < len(lista) and proximo % cfg["trials_por_bloco"] == 0:
            self._end_block(proximo)
        else:
            self._run_trial(proximo)

    def _end_block(self, index):
        """Fim do bloco -> pausa (contagem) + CONFIRMACAO -> proximo bloco.

        A contagem e' so' o tempo de descanso do participante: quando ela zera
        (ou quando o ESPACO a encurta) a tela PARA em "PRESSIONE ESPACO PARA
        CONTINUAR" e o proximo bloco NAO comeca sozinho -- so' um ESPACO NOVO
        chama `_finish_block_pause` (relato do trial de 21/10/2026).
        """
        self._emit(CODE_BLOCK_END)
        bloco = index // self._cfg["trials_por_bloco"]
        # 792/793 delimitam a espera REAL (contagem + confirmacao): o JSON
        # leva os tempos para a analise cortar o trecho sem EEG util.
        self._emit(CODE_PAUSE_START, bloco=bloco,
                   duracao_prevista_s=float(self._cfg["pausa_bloco_sec"]))
        self._window.show_message("PAUSA entre blocos")
        print(f"[paradigma] bloco {bloco}/{self._cfg['blocos']} concluido "
              f"({index} trials) | pausa de "
              f"{self._cfg['pausa_bloco_sec']:g} s + ESPACO para iniciar o "
              f"bloco {bloco + 1}", flush=True)
        self._start_pause_phase(
            self._cfg["pausa_bloco_sec"],
            f"PAUSA\n\nBloco {bloco} de {self._cfg['blocos']} concluido",
            lambda: self._finish_block_pause(index),
            confirmar=True,
            confirmar_texto=("Contagem encerrada.\n"
                             "PRESSIONE ESPACO PARA CONTINUAR\n"
                             f"(inicia o bloco {bloco + 1})"))

    def _finish_block_pause(self, index):
        """ESPACO de confirmacao: fecha a pausa REAL e inicia o proximo bloco."""
        agora = time.monotonic()
        fim_contagem = self._pause_fim_contagem or agora
        inicio = self._pause_inicio or fim_contagem
        contagem = max(0.0, fim_contagem - inicio)
        espera = max(0.0, agora - fim_contagem)
        self._emit(CODE_PAUSE_END,
                   duracao_s=round(agora - inicio, 3),
                   contagem_s=round(contagem, 3),
                   espera_confirmacao_s=round(espera, 3),
                   contagem_encerrada_por=self._pause_motivo)
        print(f"[paradigma] pausa encerrada por ESPACO: {contagem:.1f} s de "
              f"contagem + {espera:.1f} s de espera pela confirmacao",
              flush=True)
        bloco = index // self._cfg["trials_por_bloco"]
        self._contagem_retomada(lambda: self._start_block(bloco),
                                f"BLOCO {bloco + 1} de {self._cfg['blocos']}")

    def _contagem_retomada(self, callback, titulo=""):
        """Contagem 5-4-3-2-1 antes de RETOMAR os trials (01/12/2026).

        Usada depois do ESPACO que encerra a pausa entre blocos e depois de
        cancelar um trial (C): o participante volta a postura neutra antes do
        proximo cue. Durante a contagem o C e' ignorado (`_retomando`), para
        nao cancelar de novo o trial que acabou de ser cancelado.
        """
        n = int(self._cfg.get("contagem_retomada", RETOMADA_CONTAGEM_SEC))
        if n <= 0:
            callback()
            return
        self._retomando = True
        self._state.set_phase(PHASE_IDLE, cue="")
        texto = (f"{titulo}\n\n" if titulo else "") + (
            "Volte as maos para a POSICAO NEUTRA.\n\n"
            f"Recomeca em {n} s")
        self._window.show_message(texto)
        print(f"[paradigma] contagem de retomada ({n} s)"
              + (f": {titulo}" if titulo else ""), flush=True)
        inicio_ms = 1500
        for k in range(n):
            self._schedule(inicio_ms + k * 1000,
                           lambda k=k: self._window.show_countdown(n - k))

        def _fim():
            self._retomando = False
            callback()

        self._schedule(inicio_ms + n * 1000, _fim)

    def _start_block(self, bloco):
        self._bloco = bloco
        self._emit(CODE_BLOCK_START, bloco=bloco + 1,
                   trials_por_bloco=self._cfg["trials_por_bloco"])
        print(f"[paradigma] bloco {bloco + 1}/{self._cfg['blocos']}",
              flush=True)
        self._run_trial(bloco * self._cfg["trials_por_bloco"])

    def _finish(self):
        if self._finished:
            return
        self._finished = True
        self._emit(CODE_SESSION_END)
        self._window.show_message("Sessao concluida.\nObrigado!")
        print("[paradigma] sessao concluida", flush=True)
        self._schedule(3000, QApplication.quit)


    def _schedule(self, delay_ms, fn):
        generation = self._generation

        def wrapped():
            if generation == self._generation:
                fn()

        QTimer.singleShot(int(delay_ms), wrapped)


# =============================================================================
# Nos da pipeline (muxer + writer)
# =============================================================================
class CountsToMicrovolts(IONode):
    """Converte os counts crus do ADC do g.Nautilus para microvolts (uV).

    O g.Nautilus entrega counts de um ADC de 24 bits e o no GNautilus do
    g.Pype e' pass-through (nao aplica escala). A conversao do fabricante e':

        uV = (count * Factor + Offset) * (sensibilidade / 2**24) / 1000

    onde a "sensibilidade" do aparelho esta em nV (fundo de escala do ADC),
    logo o LSB vale sensibilidade/2**24 nV, e Factor/Offset vem de
    get_scaling() (calibracao de ganho/offset do proprio aparelho). Com
    sensibilidade = 2250000 nV o LSB vale 0.134 nV/count, ou seja ~7.5
    counts/uV: as colunas EEG_ChNN do CSV passam a ficar em uV (faixa tipica
    de EEG ~1-100 uV) e podem ser lidas direto por qualquer ferramenta.
    """

    def __init__(self, sensitivity_nv=2250000.0, factor=1.0, offset=0.0,
                 **kwargs):
        super().__init__(**kwargs)
        self._sensitivity_nv = float(sensitivity_nv)
        self._lsb_uv = self._sensitivity_nv / float(2 ** 24) / 1000.0
        self._factor = float(factor)
        self._offset = float(offset)

    def setup(self, data, port_context_in):
        port_context_out = super().setup(data, port_context_in)
        ctx = port_context_in[PORT_IN]
        canais = int(ctx[Constants.Keys.CHANNEL_COUNT])
        print(f"[escala] counts -> uV | sensibilidade={self._sensitivity_nv:.0f} "
              f"nV | LSB={self._lsb_uv * 1000:.4f} nV/count "
              f"({self._lsb_uv ** -1:.2f} counts/uV) | "
              f"Factor={self._factor:.6f} Offset={self._offset:.3f} | "
              f"{canais} canais", flush=True)
        return port_context_out

    def step(self, data):
        block = data.get(PORT_IN)
        if block is None or len(block) == 0:
            return None
        convertido = (np.asarray(block, dtype=np.float64) * self._factor
                      + self._offset) * self._lsb_uv
        return {PORT_OUT: convertido}


def _relative3(vector, origin):
    """Tripla (m) relativa a origem; NaN onde nao houver medida."""
    values = np.asarray(vector, np.float64).reshape(3)
    if origin is not None:
        values = values - np.asarray(origin, np.float64).reshape(3)
    return [float(v) for v in values]


def _imu_do_lado(motion, lado, orpy):
    """Le um lado (1 = direita, 2 = esquerda) do dicionario de movimento.

    Dois IMUs: `motion["imu"][lado] = {"rpy_deg": (r,p,y), "accel_g": (x,y,z),
    "pos_m": (x,y,z), "valid": 1, "zero_lock": 0}`; o `orpy_deg` do PROPRIO lado
    (opcional) e' usado na zeragem de orientacao -- cada sensor e' montado com um
    offset diferente.

    Formato antigo (um IMU): as chaves legadas (roll/pitch/yaw, imu_pos,
    zero_lock) sao atribuidas ao lado da MAO ATIVA (`motion["hand"]`); o outro
    lado sai com NaN e valid=0.
    """
    por_lado = motion.get("imu") or {}
    if lado in por_lado:
        dados = dict(por_lado[lado])
        rpy = tuple(float(v) for v in
                    np.asarray(dados.get("rpy_deg", _nan3()),
                               np.float64).reshape(3))
        referencia = dados.get("orpy_deg", orpy)
        if referencia is not None and np.isfinite(rpy).all():
            rpy = tuple(_wrap180(valor - base) for valor, base
                        in zip(rpy, np.asarray(referencia, np.float64)))
        return {"rpy": rpy,
                "accel_g": dados.get("accel_g", _nan3()),
                "pos": dados.get("pos_m", _nan3()),
                "valid": dados.get("valid", 0),
                "zero_lock": dados.get("zero_lock", 0)}
    ativo = int(motion.get("hand", 0) or 0)
    if ativo == 0:
        # Um so' IMU e mao desconhecida: usa o lado DECLARADO da sessao
        # (`imu_lado`, padrao 1 = direita). Nunca duplicar o mesmo sensor nos
        # dois blocos -- isso seria dado mal rotulado.
        ativo = int(motion.get("imu_lado", 1) or 1)
    if ativo == int(lado):            # legado: um IMU, atribuido a mao ativa
        rpy = (motion["roll"], motion["pitch"], motion["yaw"])
        if orpy is not None and np.isfinite(np.asarray(rpy, np.float64)).all():
            rpy = tuple(_wrap180(valor - base) for valor, base
                        in zip(rpy, np.asarray(orpy, np.float64)))
        return {"rpy": rpy,
                "accel_g": motion.get("imu_accel_g", _nan3()),
                "pos": motion.get("imu_pos", _nan3()),
                "valid": motion.get("valid", 0),
                "zero_lock": motion.get("zero_lock", 0)}
    return {"rpy": (np.nan,) * 3, "accel_g": _nan3(), "pos": _nan3(),
            "valid": 0, "zero_lock": 0}


def _bloco_imu(motion, sufixo, origin, orpy):
    """11 valores do lado `sufixo` ("L" | "R"), na ordem de _imu_block()."""
    lado = 1 if sufixo == "R" else 2
    dados = _imu_do_lado(motion, lado, orpy)
    return (list(dados["rpy"])
            + [float(valor) for valor in
               np.asarray(dados["accel_g"], np.float64).reshape(3)]
            + _relative3(dados["pos"], origin)
            + [float(dados["valid"]), float(dados["zero_lock"])])


def build_motion_row(motion, origin, orpy):
    """Linha de movimento na ORDEM de MOTION_COLUMNS.

    Compartilhada entre o RecordingMuxer (quando o movimento vai embutido no
    CSV de EEG) e o MotionRecorder (arquivo proprio a MOTION_HZ), garantindo
    que os dois caminhos gerem exatamente as mesmas colunas.

    KT_* e ARM_* (posicoes) sao relativos a origem; IMU_* e' relativo a origem
    de orientacao; angulos articulares do braco e versores da palma sao
    absolutos (transladar a origem nao muda angulo nem versor).
    """
    x, y, z = (motion["x"], motion["y"], motion["z"])
    if origin is not None:
        x, y, z = x - origin[0], y - origin[1], z - origin[2]
    # Ordem: KT (3) + bloco de CADA lado (11 + 11) + IMU_hand (1) + KTT_valid (1).
    # A zeragem de orientacao de cada lado e' feita em `_imu_do_lado` (cada
    # sensor tem o seu proprio offset de montagem).
    row = [x, y, z]
    row += _bloco_imu(motion, "L", origin, orpy)
    row += _bloco_imu(motion, "R", origin, orpy)
    row += [float(motion.get("hand", 0)), float(motion["valid"])]
    row += _relative3(motion["arm_shoulder"], origin)
    row += _relative3(motion["arm_elbow"], origin)
    row += _relative3(motion["arm_wrist"], origin)
    row += [
        motion["arm_elbow_angle"], motion["arm_shoulder_elev"],
        motion["arm_shoulder_azim"], motion["arm_upper_len"],
        motion["arm_fore_len"], float(motion["arm_valid"]),
        float(motion["arm_ik"]), float(motion["arm_clamped"]),
        float(motion["arm_side"]),
    ]
    row += [float(v) for v in np.asarray(motion["palm_normal"]).reshape(3)]
    row += [float(v) for v in np.asarray(motion["palm_dir"]).reshape(3)]
    row += [
        motion["palm_elev"], motion["palm_azim"], motion["palm_pitch"],
        motion["palm_yaw"], float(motion["palm_valid"]),
    ]
    # Lateralidade da mao usada na amostra (0/1/2) e a FONTE da posicao 3D
    # (1=triangulado, 2=depth do Kinect, 3=esqueleto SDK, 4=modelo, ...).
    row += [float(motion.get("hand", 0)), float(motion.get("src_code", 0))]
    # 1 na(s) amostra(s) em que o INICIO DO MOVIMENTO foi detectado (item do
    # protocolo: ancora da janela de planejamento motor e do clipe de priming).
    row += [float(motion.get("onset", 0))]
    return row


class RecordingMuxer(IONode):
    """Adiciona colunas de movimento (KT_*/IMU_*/ARM_*/PALM_*/valid) e Marker.

    Entrada unica de EEG (pipeline 100% sincrona). A cada amostra:
      - drena a fila de eventos (thread-safe, preenchida pelo controlador Qt)
        e fixa o codigo na coluna "Marker" por hold_s (precisao de 1 amostra
        com frame_size=1);
      - le o estado compartilhado da thread de tracking (zero-order hold: o
        ultimo valor do Kinect/ESP32 e repetido ate chegar medida nova) e
        acrescenta, na ordem de MOTION_COLUMNS:
          * KT_x/y/z  = punho 3D (m) RELATIVO a origem;
          * IMU_roll/pitch/yaw = ESP32, RELATIVOS a origem;
          * KTT_valid = 1 se a posicao 3D e do frame atual;
          * ARM_*  = braco (ombro/cotovelo/punho) com cinematica inversa de
            elos rigidos: posicoes RELATIVAS a origem, angulos articulares
            (invariantes a translacao, logo absolutos), elos efetivos em m e
            diagnostico da IK;
          * PALM_* = orientacao da palma pelo Kinect (normal + direcao dos
            dedos, vetores unitarios em camera space, ABSOLUTOS: a origem de
            translacao nao define um referencial de rotacao do Kinect);
      - em stop(), grava o JSON *_eventos.json com a amostra exata de cada
        evento e a origem medida.
    """

    def __init__(self, marker_queue, state, hold_s=1.0, fs=FS,
                 events_path=None, write_motion=MOTION_IN_EEG_CSV, meta=None,
                 rate_monitor=None, **kwargs):
        super().__init__(**kwargs)
        # eeg_rate_monitor.EegRateMonitor (ou None): alimentado a cada bloco.
        self._rate = rate_monitor
        self._queue = marker_queue
        self._state = state
        # False (padrao): o CSV de EEG sai com EEG + Marker apenas; o
        # movimento vai para o MotionRecorder (arquivo a MOTION_HZ).
        self._write_motion = bool(write_motion)
        self._n_motion = N_MOTION_COLS if self._write_motion else 0
        self._hold = max(1, int(round(hold_s * fs)))
        self._fs = float(fs)
        self._events_path = events_path
        # Metadados da sessao (#2): identidade, unidades, versoes, hashes das
        # calibracoes e ordem dos trials. Vao para o JSON de eventos.
        self._meta = dict(meta or {})
        self._counter = 0
        self._marker = 0
        self._remaining = 0
        self._channel_count = None
        self._events = []
        self._pending = []               # eventos adiados por colisao na amostra
        self._last_status = 0.0

    def setup(self, data, port_context_in):
        ctx = port_context_in[PORT_IN]
        bloco = int(ctx[Constants.Keys.FRAME_SIZE])
        if bloco != 1:
            print(f"[RecordingMuxer] AVISO: frame_size={bloco}: o marcador "
                  f"passa a ter resolucao de {bloco} amostras "
                  f"({1000.0 * bloco / self._fs:.0f} ms); sample_index = "
                  "primeira linha do bloco", flush=True)
        self._channel_count = int(ctx[Constants.Keys.CHANNEL_COUNT])
        self._counter = 0
        port_context_out = super().setup(data, port_context_in)
        # O muxer acrescenta as colunas de movimento (opcional) + 1 Marker: o
        # contexto de saida precisa anunciar channel_count + n_motion + 1.
        self._n_motion = N_MOTION_COLS if self._write_motion else 0
        for context in port_context_out.values():
            context[Constants.Keys.CHANNEL_COUNT] = (
                self._channel_count + self._n_motion + 1)
        if self._write_motion:
            print(f"[RecordingMuxer] {self._channel_count} canais de EEG + "
                  f"{N_MOTION_COLS} de movimento ({len(KT_COLUMNS)} KT + "
                  f"{len(IMU_COLUMNS)} IMU + 1 valid + {len(ARM_COLUMNS)} ARM + "
                  f"{len(PALM_COLUMNS)} PALM) + 1 Marker "
                  f"(codigo retido por {self._hold} amostras)", flush=True)
        else:
            print(f"[RecordingMuxer] {self._channel_count} canais de EEG + "
                  f"1 Marker (codigo retido por {self._hold} amostras) | "
                  f"movimento em arquivo separado a {MOTION_HZ:g} Hz",
                  flush=True)
        return port_context_out

    @property
    def samples_written(self):
        """Amostras de EEG ja processadas (usado pelo LinkWatchdog/#15)."""
        return self._counter

    @property
    def current_marker(self):
        """Codigo de marcador vigente (usado pelo MarkerFanout do escopo)."""
        return self._marker

    def _apply_event(self, event):
        """Aplica um evento: registra no JSON e fixa o codigo no Marker.

        A coluna Marker guarda UM codigo por amostra. Se dois eventos cairem
        na MESMA amostra, o segundo e adiado (self._pending) e aplicado na
        amostra seguinte: assim o codigo anterior nao e engolido em silencio
        (ex.: cue 769/770 perdido porque a ME 778 chegou no mesmo instante).
        """
        if self._rate is not None:
            _estado, taxa, atraso = self._rate.instantaneo()
            event["atraso_eeg_s"] = round(atraso, 3)
            event["taxa_janela_hz"] = None if taxa is None else round(taxa, 1)
        self._events.append(event)
        self._marker = int(event["code"])
        self._remaining = self._hold
        print(f"[marca] {event['code']} ({event['nome']}) "
              f"@ amostra {event['sample_index']}", flush=True)

    def step(self, data):
        block = data.get(PORT_IN)
        if block is None or len(block) == 0:
            return None
        n = block.shape[0]
        if self._rate is not None:
            self._rate.update(n, time.monotonic())
        # --- eventos (drain) ---
        # 1) eventos adiados por colisao entram QUANDO o hold do anterior
        #    termina (self._remaining <= 0): cada codigo preserva a janela
        #    inteira no Marker, sem ser engolido pelo proximo. Processa TODOS
        #    os pendentes prontos (antes era um por step e os demais ficavam
        #    atrasados indefinidamente numa colisao multipla).
        while self._pending and self._remaining <= 0:
            event = self._pending.pop(0)
            event["sample_index"] = self._counter
            self._apply_event(event)
        # 2) fila nova
        try:
            while True:
                event = self._queue.get_nowait()
                event["sample_index"] = self._counter
                # indice no momento em que o evento SAIU da fila: um evento
                # adiado por colisao troca `sample_index` depois.
                event["sample_index_emissao"] = self._counter
                if (self._events
                        and self._events[-1]["sample_index"] == self._counter):
                    # mesmo indice que o anterior: espera o hold terminar
                    self._pending.append(event)
                else:
                    self._apply_event(event)
        except queue.Empty:
            pass
        marker_column = np.zeros((n, 1), dtype=block.dtype)
        for i in range(n):
            if self._remaining > 0:
                marker_column[i, 0] = self._marker
                self._remaining -= 1
                if self._remaining == 0:
                    self._marker = 0
            else:
                self._marker = 0
        # --- movimento (zero-order hold + origem) ---
        motion, _phase, _cue, _msg = self._state.snapshot()
        origin = self._state.origin_xyz if self._state.origin_ready else None
        orpy = self._state.origin_rpy if self._state.origin_ready else None
        self._counter += n
        self._console_status(motion)
        if not self._write_motion:
            return {PORT_OUT: np.column_stack((block, marker_column))}
        motion_row = np.array(build_motion_row(motion, origin, orpy),
                              dtype=block.dtype)
        motion_columns = np.tile(motion_row, (n, 1))
        return {PORT_OUT: np.column_stack(
            (block, motion_columns, marker_column))}

    def _console_status(self, motion, period=2.0):
        """Status periodico no console (EEG/movimento/braco/palma/validade)."""
        now = time.monotonic()
        if now - self._last_status < period:
            return
        self._last_status = now
        taxa_txt = ""
        if self._rate is not None:
            estado, taxa, atraso = self._rate.instantaneo()
            if taxa is not None:
                taxa_txt = f"fs={taxa:.0f}Hz({estado}) atraso={atraso:+.1f}s "
        print(f"[rec] amostra={self._counter} {taxa_txt}"
              f"KT=({motion['x']:+.3f},{motion['y']:+.3f},{motion['z']:+.3f}) "
              f"[{motion['src'] or '-'}] valid={motion['valid']} "
              f"IMU=({motion['roll']:.1f},{motion['pitch']:.1f},"
              f"{motion['yaw']:.1f}) "
              f"ARM(ik={motion['arm_ik']},lado={motion['arm_side']},"
              f"cot={motion['arm_elbow_angle']:.1f}deg,"
              f"clamp={motion['arm_clamped']}) "
              f"PALM(el={motion['palm_elev']:.0f},az={motion['palm_azim']:.0f},"
              f"pit={motion['palm_pitch']:.0f},yaw={motion['palm_yaw']:.0f})",
              flush=True)

    def stop(self):
        resumo_taxa = None
        if self._rate is not None:
            resumo_taxa = self._rate.fechar()
            media = resumo_taxa["fs_efetivo_medio"]
            print(f"[taxa] {resumo_taxa['veredito']}: media "
                  f"{'-' if media is None else f'{media:.1f}'} Hz de "
                  f"{resumo_taxa['fs_nominal']:g} | atraso final "
                  f"{resumo_taxa['atraso_final_s']:+.1f} s | alertas "
                  f"{resumo_taxa['n_alertas']} | avisos "
                  f"{resumo_taxa['n_avisos']}", flush=True)
        if self._events_path and self._events:
            origin_xyz, origin_rpy = self._state.origin_snapshot()
            payload = {
                "fs": self._fs,
                "canais_eeg": self._channel_count,
                "movimento_no_csv_de_eeg": bool(self._write_motion),
                "colunas_movimento": MOTION_COLUMNS,
                "meta": self._meta,
                "hold_samples": self._hold,
                "legenda_codigos": CODE_NAMES,
                "origem_xyz_m": (None if origin_xyz is None
                                 else origin_xyz.tolist()),
                "origem_rpy_deg": (None if origin_rpy is None
                                   else origin_rpy.tolist()),
                "nota_origem": ("KT_*/IMU_* sao RELATIVOS a esta origem "
                                "apos o evento 501; antes disso sao "
                                "absolutos. Origem = mao apoiada na mesa."),
                "origem_qc": getattr(self._state, "origin_qc", None),
                "modelo_braco": self._state.arm_model_info,
                "nota": ("sample_index = indice (0-based) da primeira linha "
                         "do CSV em que o codigo aparece na coluna Marker"),
                "numero_de_eventos": len(self._events),
                "taxa_efetiva": resumo_taxa,
                "eventos": self._events,
            }
            try:
                with open(self._events_path, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=2)
                print(f"[RecordingMuxer] {len(self._events)} eventos salvos "
                      f"em {self._events_path}", flush=True)
            except OSError as exc:
                print(f"[RecordingMuxer] falha ao salvar eventos: {exc}",
                      flush=True)
        self._events = []
        return super().stop()


def _wrap180(angle_deg):
    """Normaliza angulo para (-180, 180]."""
    value = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return value if value > -180.0 else 180.0


class MarkerFanout(IONode):
    """Acrescenta a coluna do marcador (valor atual do muxer) a um bloco EEG.

    O CSV grava o sinal CRU, mas o escopo de monitoramento deve mostrar a EEG
    FILTRADA com as linhas de evento. Este no copia o codigo corrente do
    RecordingMuxer para a ultima coluna, sem drenar a fila de eventos (quem
    drena e' o muxer, que e' tambem quem grava o CSV cru).
    """

    def __init__(self, muxer, **kwargs):
        super().__init__(**kwargs)
        self._muxer = muxer
        self._channels = None

    def setup(self, data, port_context_in):
        context = port_context_in[PORT_IN]
        self._channels = int(context[Constants.Keys.CHANNEL_COUNT])
        port_context_out = super().setup(data, port_context_in)
        for out_context in port_context_out.values():
            out_context[Constants.Keys.CHANNEL_COUNT] = self._channels + 1
        return port_context_out

    def step(self, data):
        block = data.get(PORT_IN)
        if block is None or len(block) == 0:
            return None
        n = block.shape[0]
        marker = np.full((n, 1), float(self._muxer.current_marker),
                         dtype=block.dtype)
        return {PORT_OUT: np.column_stack((block, marker))}


def _fmt_num(value):
    """Formata um numero para o CSV de movimento (compacto; 'nan' se invalido)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(number):
        return "nan"
    return f"{number:.6g}"


class MotionRecorder(threading.Thread):
    """Grava o movimento (KT_*/IMU_*/ARM_*/PALM_*) em CSV proprio a MOTION_HZ.

    O EEG roda a 500 Hz e as cameras entregam ~30 Hz: repetir as 40 colunas de
    movimento em cada amostra de EEG era o maior consumidor de disco do
    projeto sem ganho de informacao (a banda do movimento e' ~15 Hz, logo
    30 Hz ja satisfaz Nyquist). Aqui o movimento e' amostrado a 30 Hz
    (~7 kB/s = ~25 MB/h), ficando independente da taxa do EEG.

    Alinhamento com o EEG: o JSON de eventos traz, para cada evento, o
    (sample_index) no EEG e o (monotonic_s) do mesmo instante; dois eventos
    definem a reta amostra <-> relogio de parede. A coluna t_mono_s deste
    arquivo usa o mesmo relogio (time.monotonic).
    """

    def __init__(self, state, path, hz=MOTION_HZ, fs=FS):
        super().__init__(daemon=True)
        self._state = state
        self._path = str(path)
        self._dt = 1.0 / max(1e-3, float(hz))
        self._fs = float(fs)
        # ATENCAO: o nome NAO pode ser `self._stop`. `threading.Thread` tem um
        # metodo INTERNO `_stop()`, chamado pelo `join()`; um Event com esse
        # nome sombreia o metodo e o join morre com "TypeError: 'Event' object
        # is not callable". Era o que quebrava o stop() das TRES threads de
        # bancada (gravador de movimento, vigia de link, painel de impedancia)
        # -- justamente no caminho de cancelar/abortar a sessao.
        self._stop_event = threading.Event()
        self._rows = 0
        self._t0_mono = None
        self._t0_wall = None
        self.error = None

    @property
    def rows(self):
        """Linhas efetivamente gravadas (0 se nada foi escrito)."""
        return self._rows

    @property
    def path(self):
        return self._path

    def run(self):
        # Um `open()` novo comeca com 4 kB de buffer: `header.write` + `flush`
        # garante o cabecalho no DISCO antes da 1a linha (senao ele so' sai no
        # `stop()` normal; num `os._exit` o arquivo ficaria sem cabecalho).
        handle = None
        erros = 0
        try:
            with open(self._path, "w", encoding="utf-8", newline="") as handle:
                handle.write("t_mono_s,t_epoch_s," + ",".join(MOTION_COLUMNS)
                             + "\n")
                handle.flush()
                # Tempos ABSOLUTOS, no mesmo relogio do JSON de eventos (que
                # grava monotonic_s em cada evento): e' isso que permite
                # alinhar o movimento de 30 Hz com a EEG de 500 Hz depois.
                print(f"[movimento] gravando {os.path.basename(self._path)} a "
                      f"{1.0 / self._dt:.0f} Hz ({N_MOTION_COLS} colunas)",
                      flush=True)
                next_t = time.monotonic()
                while not self._stop_event.is_set():
                    now = time.monotonic()
                    if now < next_t:
                        # Espera curta + FLUSH PERIODICO: com o buffer cheio o
                        # `os._exit` (abort do CancelamentoGarantido) descarta
                        # ate' 8 kB de usuario-space -- era o que engolia as
                        # trials no meio da sessao.
                        self._flush_quieta(handle)
                        time.sleep(min(0.005, next_t - now))
                        continue
                    next_t += self._dt
                    if next_t < now - 1.0:      # atraso grande: realinha
                        next_t = now + self._dt
                    try:
                        # Origem lida com `origin_ready` (mesma regra do
                        # RecordingMuxer :3420-3421): `origin_snapshot()` devolve
                        # o par SEM o flag e, se a calibracao estiver no meio,
                        # x/y/z saem absolutos e o KT vira relativo a uma origem
                        # que nao vale para a linha -- coluna quebrada. O guard
                        # tambem cobre a corrida em que `origin_xyz` vira array
                        # entre a checagem e a leitura.
                        motion, _phase, _cue, _msg = self._state.snapshot()
                        if getattr(self._state, "origin_ready", False):
                            origin, orpy = self._state.origin_snapshot()
                        else:
                            origin = orpy = None
                        row = build_motion_row(motion, origin, orpy)
                        handle.write(f"{now:.6f},{time.time():.6f},")
                        handle.write(",".join(_fmt_num(v) for v in row) + "\n")
                        self._rows += 1
                        erros = 0
                    except Exception as exc:   # uma linha NAO mata o gravador
                        # Motivo (sessao 21/10 13:57): o `except` ENVOLVIA o laco
                        # inteiro -- uma unica `KeyError`/`ValueError` em
                        # `build_motion_row` encerrava a thread e o resto da
                        # sessao ficava sem movimento, em silencio.
                        erros += 1
                        self.error = exc
                        print(f"[movimento] ERRO na linha {self._rows + 1} "
                              f"(#{erros}): {type(exc).__name__}: {exc}",
                              flush=True)
        except Exception as exc:            # nunca derruba a sessao
            self.error = exc
            print(f"[movimento] FALHA ao gravar {self._path}: "
                  f"{type(exc).__name__}: {exc}",
                  flush=True)
        finally:
            # `flush()` no fim + `handle` guardado fora do `with`: no caminho
            # normal fecha o arquivo; num `os._exit` o `finally` roda com o
            # handle ainda aberto e o `_flush_quieta` do ultimo ciclo ja' deixou
            # o conteudo no disco.
            if handle is not None:
                self._flush_quieta(handle)

    @staticmethod
    def _flush_quieta(handle):
        """`flush()` engolido por `try`: uma falha de disco nao mata a thread."""
        if handle is None:
            return
        try:
            handle.flush()
        except Exception:                     # noqa: BLE001 - disco cheio/USB
            pass

    def stop(self):
        self._stop_event.set()
        self.join(timeout=2.0)


class RecordingCsvWriter(gp.CsvWriter):
    """CsvWriter com cabecalho EEG_ChNN + movimento + coluna "Marker".

    ATENCAO (verificado em 02/12/2026): ``_write_block`` abaixo NAO e'
    chamado -- ``gp.CsvWriter`` e' uma chain e quem escreve e' o no' interno.
    O CSV real sai como ``Time, Ch01..ChNN`` e a coluna ``Time`` e' NOMINAL
    (indice / fs): nao revela amostra perdida. O relogio real esta' no sidecar
    ``<csv>_tempo.csv`` (``tools/reconstruir_tempo_eeg.py``). Nao "ligar" o
    override sem atualizar os leitores: os nomes das colunas mudariam.
    """

    def _write_block(self, block, timestamps):
        if self._file_handle is None:
            return
        header = ""
        # Colunas = Time + EEG_ChNN + [movimento, se embutido] + Marker.
        n_motion = N_MOTION_COLS if MOTION_IN_EEG_CSV else 0
        n_eeg = block.shape[1] - n_motion - 1
        if not self._header_written:
            eeg_names = [f"EEG_Ch{i + 1:02d}" for i in range(n_eeg)]
            nomes = eeg_names + (MOTION_COLUMNS if n_motion else []) + ["Marker"]
            header = "Time," + ",".join(nomes)
            self._header_written = True
        full_block = np.column_stack((timestamps, block))
        # Formato compacto: o formato antigo (%.17g em TODAS as colunas)
        # gastava ~1.4 kB por amostra (2.5 GB/hora). Com %.6g o EEG mantem 7
        # digitos significativos (de sobra para uV) e o arquivo cai ~2.5x;
        # %.4f no tempo preserva resolucao de 0.1 ms na coluna Time.
        fmt = ["%.4f"] + ["%.6g"] * n_eeg + ["%.6g"] * n_motion + ["%d"]
        np.savetxt(
            self._file_handle,
            full_block,
            fmt=fmt,
            delimiter=",",
            header=header,
            comments="",
        )


_IMPEDANCE_LABELS = list(NAUTILUS32_LABELS)
_IMPEDANCE_ATIVOS = None     # None = todos; lista de indices 0-based


def configurar_canais_impedancia(rotulos="", ativos=""):
    """Define rotulos e canais ATIVOS do painel (--rotulos-canais/--canais-ativos).

    `ativos` aceita nomes ("C3,Cz,C4") ou numeros 1-based ("15,16,17"). Com
    montagem parcial (ex.: 3 eletrodos) so' os ativos entram no veredito
    "TODOS OK" e aparecem no topo da tabela; os outros ficam listados abaixo.
    """
    global _IMPEDANCE_LABELS, _IMPEDANCE_ATIVOS
    if rotulos:
        _IMPEDANCE_LABELS = [r.strip() for r in str(rotulos).split(",")
                             if r.strip()]
    _IMPEDANCE_ATIVOS = None
    if ativos:
        mapa = {r.upper(): i for i, r in enumerate(_IMPEDANCE_LABELS)}
        indices = []
        for item in str(ativos).split(","):
            item = item.strip()
            if not item:
                continue
            if item.isdigit():
                indices.append(int(item) - 1)
            elif item.upper() in mapa:
                indices.append(mapa[item.upper()])
            else:
                raise ValueError(f"canal ativo desconhecido: {item!r} "
                                 f"(rotulos: {','.join(_IMPEDANCE_LABELS)})")
        _IMPEDANCE_ATIVOS = sorted(set(indices))
    return _IMPEDANCE_LABELS, _IMPEDANCE_ATIVOS


def _rotulo_canal(indice):
    nome = (_IMPEDANCE_LABELS[indice] if indice < len(_IMPEDANCE_LABELS)
            else "")
    return f"Ch{indice + 1:02d} {nome}".rstrip()


def _indices_ativos(n):
    if _IMPEDANCE_ATIVOS is None:
        return list(range(n))
    return [i for i in _IMPEDANCE_ATIVOS if 0 <= i < n]


def _impedance_table(values, limite_kohm=IMPEDANCE_LIMIT_KOHM, per_line=8):
    """Tabela de impedancias (kOhm) com o NOME do eletrodo (Ch16 Cz ...).

    '*' = canal a verificar, '---' = nao medido. Com `--canais-ativos` os
    canais montados vem primeiro e so' eles contam no veredito.
    """
    if values is None:
        return "(impedancia ainda nao medida)"

    def celula(i):
        valor = values[i]
        if valor is None or valor < 0:
            return f"{_rotulo_canal(i)}:  --- "
        marca = " " if valor <= limite_kohm else "*"
        return f"{_rotulo_canal(i)}:{valor:5.1f}{marca}"

    ativos = _indices_ativos(len(values))
    linhas = []
    if _IMPEDANCE_ATIVOS is not None:
        linhas.append("MONTADOS: " + "   ".join(celula(i) for i in ativos))
        outros = [i for i in range(len(values)) if i not in ativos]
        if outros:
            linhas.append("(nao montados: " + ", ".join(
                _rotulo_canal(i) for i in outros[:6])
                + (" ..." if len(outros) > 6 else "") + ")")
    else:
        por_linha = max(1, per_line // 2)
        for inicio in range(0, len(values), por_linha):
            linhas.append("  ".join(
                celula(i) for i in range(inicio,
                                         min(len(values),
                                             inicio + por_linha))))
    bons = sum(1 for i in ativos
               if values[i] is not None and 0 <= values[i] <= limite_kohm)
    linhas.append(f"{bons}/{len(ativos)} canais OK (<= {limite_kohm:g} kOhm); "
                  "'*' = verificar eletrodo, '---' = nao medido")
    return "\n".join(linhas)


# =============================================================================
# Instrucoes + trials de pratica (#55, 14/10/2026): participante novo precisa
# saber o que cada simbolo significa ANTES da sessao real.
# =============================================================================
def build_practice_list(n, rng=None):
    """Lista de trials de PRATICA: cobre as 4 classes e repete se n > 4."""
    rng = rng or random.Random(20261014)
    condicoes = list(CONDITIONS)
    saida = []
    while len(saida) < max(0, int(n)):
        bloco = condicoes[:]
        rng.shuffle(bloco)
        saida.extend(bloco)
    return [{"objeto": obj, "mao": mao, "condicao": f"{obj}_{mao}"}
            for (obj, mao) in saida[:int(n)]]


#: Video de demonstracao (~10 s de alguem fazendo 1-2 trials) para as
#: instrucoes (02/12/2026). Nao versionado (dados/; pessoa no video). Gere
#: com tools/recorta_video_instrucao.py a partir de uma sessao raw.
VIDEO_INSTRUCAO_PADRAO = os.path.join("data", "instrucao", "demo_trial.mp4")


def slides_instrucao(video=None):
    """Slides de instrucao mostrados ANTES da pratica (ESPACO avanca).

    02/12/2026 (piloto): menos texto. O "desenho do trial" virou uma IMAGEM
    (linha do tempo com as 5 etapas, `desenhar_diagrama_trial`) e pode haver
    um VIDEO curto de alguem fazendo; a instrucao da MI passou a frisar o
    HOLD FINAL (o alvo principal do pipeline e' a pose final da mao).
    Itens: str = tela de texto; {"tipo": "diagrama"}; {"tipo": "video",
    "arquivo": caminho}.
    """
    slides = [
        "BEM-VINDO(A)!\n\n"
        "Você vai PEGAR e SEGURAR objetos com uma das mãos\n"
        "e depois IMAGINAR esse mesmo movimento.\n\n"
        "ESPAÇO para continuar",
        "OS SÍMBOLOS\n\n"
        "O desenho da MÃO diz QUAL MÃO usar (esquerda ou direita).\n"
        "O desenho do OBJETO diz o que pegar: GARRAFA ou BOLA.\n\n"
        "(os desenhos aparecem a seguir)\n\nESPAÇO",
        {"tipo": "diagrama"},
    ]
    if video:
        slides.append({"tipo": "video", "arquivo": str(video)})
    slides.append(
        "NA IMAGINAÇÃO (depois do BIPE)\n\n"
        "Imagine que você está SEGURANDO o objeto,\n"
        "como no fim da execução: a posição da mão, o peso, o toque.\n\n"
        "Mantenha essa imagem e essa sensação até o BIPE final.\n"
        "Não imagine soltar nem voltar. Não mova a mão.\n\nESPAÇO")
    return slides


def desenhar_diagrama_trial(home_sec, me_sec, pausa_sec, mi_sec, pos_mi_sec,
                            largura=1600, altura=900):
    """QImage com a linha do tempo de UMA trial (pouco texto, 5 blocos).

    Cada etapa e' um bloco proporcional a' duracao, com uma palavra-chave e o
    tempo; os BIPES aparecem como marcas sobre a linha. Feito com QPainter
    (sem arquivo de imagem externo) para acompanhar --me-sec/--mi-sec.
    """
    img = QImage(int(largura), int(altura), QImage.Format_RGB32)
    img.fill(QColor(0, 0, 0))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing, True)
    etapas = [
        ("REPOUSO", "mão no início", home_sec, QColor(90, 90, 90)),
        ("EXECUTE", "pegue e SEGURE", me_sec, QColor(30, 140, 60)),
        ("PAUSA", "solte e descanse", pausa_sec, QColor(70, 70, 110)),
        ("IMAGINE", "SEGURANDO\n(hold final)", mi_sec, QColor(170, 110, 20)),
        ("PAUSA", "relaxe", pos_mi_sec, QColor(70, 70, 110)),
    ]
    etapas = [e for e in etapas if float(e[2]) > 0]
    total = sum(float(e[2]) for e in etapas) or 1.0
    margem = largura * 0.05
    util = largura - 2 * margem
    y0, h = altura * 0.38, altura * 0.26
    p.setPen(QColor(255, 255, 255))
    p.setFont(QFont("Arial", int(altura * 0.05), QFont.Bold))
    p.drawText(QRectF(0, altura * 0.06, largura, altura * 0.12),
               Qt.AlignCenter, f"CADA TRIAL ({total:g} s)")
    x = margem
    bipes = []
    for nome, dica, dur, cor in etapas:
        w = util * float(dur) / total
        p.fillRect(QRectF(x + 3, y0, w - 6, h), cor)
        p.setPen(QColor(255, 255, 255))
        fonte = QFont("Arial", int(altura * 0.038), QFont.Bold)
        while (QFontMetricsF(fonte).horizontalAdvance(nome) > w * 0.9
               and fonte.pointSize() > 8):
            fonte.setPointSize(fonte.pointSize() - 1)
        p.setFont(fonte)
        p.drawText(QRectF(x, y0 + h * 0.10, w, h * 0.45), Qt.AlignCenter, nome)
        p.setFont(QFont("Arial", int(altura * 0.028)))
        p.drawText(QRectF(x, y0 + h * 0.55, w, h * 0.40), Qt.AlignCenter,
                   f"{float(dur):g} s")
        p.setFont(QFont("Arial", int(altura * 0.026)))
        p.drawText(QRectF(x, y0 + h + altura * 0.03, w, altura * 0.14),
                   Qt.AlignHCenter | Qt.AlignTop, dica)
        if nome == "IMAGINE":
            bipes.append(x)                  # bipe no inicio da MI
        if nome in ("EXECUTE", "IMAGINE"):
            bipes.append(x + w)              # bipe grave no fim da etapa
        x += w
    p.setFont(QFont("Arial", int(altura * 0.03), QFont.Bold))
    for xb in bipes:
        p.setPen(QPen(QColor(255, 220, 0), 5))
        p.drawLine(QPointF(xb, y0 - altura * 0.07), QPointF(xb, y0))
        p.drawText(QRectF(xb - 60, y0 - altura * 0.13, 120, altura * 0.06),
                   Qt.AlignCenter, "BIPE")
    p.setPen(QColor(200, 200, 200))
    p.setFont(QFont("Arial", int(altura * 0.03)))
    p.drawText(QRectF(0, altura * 0.86, largura, altura * 0.1),
               Qt.AlignCenter, "ESPAÇO para continuar")
    p.end()
    return img

class LinkWatchdog(threading.Thread):
    """Vigia do link EEG <-> PC durante a gravacao (#15).

    Se o amplificador parar de entregar amostras (USB, link sem fio, bateria),
    o paradigma continuaria rodando com a EEG congelada e o problema so'
    apareceria no fim da sessao. Este vigia acompanha o contador de amostras do
    muxer: sem amostras novas por LINK_TIMEOUT_SEC ele avisa no console, marca
    o estado (a janela de tracking mostra "LINK EEG PERDIDO") e registra
    CODE_LINK_LOST / CODE_LINK_OK no JSON -- assim o trecho pode ser cortado na
    analise.

    Decisao consciente: NAO pausamos o paradigma automaticamente. Pausar no
    meio de uma trial quebraria o timing do protocolo (a trial ja se perdeu) e
    deixaria a tela em um estado que o participante nao sabe retomar; o
    experimentador e' quem decide abortar ou seguir.
    """

    def __init__(self, muxer, state, marker_queue, timeout=LINK_TIMEOUT_SEC,
                 period=0.2, rate_monitor=None):
        super().__init__(daemon=True)
        self._rate = rate_monitor
        self._muxer = muxer
        self._state = state
        self._queue = marker_queue
        self._timeout = float(timeout)
        self._period = float(period)
        self._stop_event = threading.Event()   # nao usar `_stop` (ver MotionRecorder)
        self.perdas = 0                # numero de vezes que o link caiu

    def stop(self):
        self._stop_event.set()
        self.join(timeout=1.5)

    def _event(self, code):
        return {"code": int(code), "nome": CODE_NAMES.get(code, "?"),
                "hora": time.strftime("%H:%M:%S"),
                "monotonic_s": round(time.monotonic(), 6),
                "origem": "vigia"}

    def _vigiar_taxa(self, agora):
        """Transforma as transicoes do monitor em alarme + marcador."""
        if self._rate is None:
            return
        estado = self._rate.avaliar(agora)
        transicoes = self._rate.consumir_transicoes()
        for t in transicoes:
            code = (CODE_RATE_OK if t["para"] == taxa_eeg.OK
                    else CODE_RATE_LOW)
            evento = self._event(code)
            evento.update(estado=t["para"],
                          taxa_na_transicao_hz=t["taxa_janela_hz"],
                          atraso_na_transicao_s=t["atraso_s"],
                          monotonic_transicao_s=t["monotonic_s"])
            self._queue.put(evento)
            print(f"[taxa] {t['de']} -> {t['para']}: "
                  f"{t['taxa_janela_hz']:.0f} Hz de "
                  f"{self._rate.fs_nominal:g} | atraso {t['atraso_s']:+.1f} s "
                  f"(marcador {code})", flush=True)
        if estado == taxa_eeg.OK:
            if transicoes:
                self._state.set_rate_status(estado, "")
            return
        _estado, taxa, atraso = self._rate.instantaneo()
        self._state.set_rate_status(
            estado, f"TAXA EEG BAIXA: {taxa or 0:.0f} Hz de "
                    f"{self._rate.fs_nominal:g} (faltam {atraso:.0f} s)")

    def run(self):
        ultimo = self._muxer.samples_written
        visto = time.monotonic()
        perdido = False
        while not self._stop_event.is_set():
            time.sleep(self._period)
            atual = self._muxer.samples_written
            agora = time.monotonic()
            self._vigiar_taxa(agora)
            if atual != ultimo:
                ultimo, visto = atual, agora
            if agora - visto > self._timeout:
                if not perdido:
                    perdido = True
                    self.perdas += 1
                    self._state.set_link_status(
                        0, f"sem amostras de EEG ha {agora - visto:.1f} s")
                    self._queue.put(self._event(CODE_LINK_LOST))
                    print(f"[vigia] LINK EEG PERDIDO: nenhuma amostra nova ha "
                          f"{agora - visto:.1f} s. Verifique o cabo/USB do "
                          f"amplificador, a bateria e o console do g.tec. A "
                          f"trial em curso esta perdida.", flush=True)
            elif perdido:
                perdido = False
                self._state.set_link_status(1, "")
                self._queue.put(self._event(CODE_LINK_OK))
                print("[vigia] link EEG recuperado (marcador 898 gravado)",
                      flush=True)


class ImpedanceMonitor(threading.Thread):
    """Painel de impedancias durante a PREPARACAO (#23/#24, itens 58/59).

    Mede a impedancia de todos os canais a cada IMPEDANCE_PERIOD_S e publica uma
    tabela pronta para a TELA do paradigma (SharedState.impedance_text) e no
    console. O objetivo e' decidir eletrodo a eletrodo ANTES de comecar: o
    experimentador so' inicia a sessao (ESPACO) quando todos estiverem dentro do
    limite. No console a tabela so' e' impressa quando a LISTA de canais ruins
    muda, para nao inundar o terminal.

    O aparelho e' resolvido ATRAVES do chain do g.Pype (`resolve_device`, item
    58): no gpype 4.x o `_device` com `get_impedance` mora no `_GNautilusCore`,
    e o chain nao expoe __getattr__. E os erros NAO sao engolidos (item 59): o
    `_medir` propaga o erro REAL (tipo+mensagem) quando os caminhos existem mas
    falharam (ex.: CRC transitrio do link sem fio), e o `run` RE-TENTA
    mostrando "(falha na medicao: <erro real>)"; so' a AUSENCIA dos dois
    caminhos (aparelho direto + API do g.Pype) e' permanente (a thread sai).

    E' parado quando a sessao comeca (callback `on_session_start`), para nao
    ficar conversando com o aparelho durante a gravacao.
    """

    def __init__(self, device, state, limite_kohm=IMPEDANCE_LIMIT_KOHM,
                 period=IMPEDANCE_PERIOD_S, source=None):
        super().__init__(daemon=True)
        self._device = device
        self._source = source      # fallback: API do g.Pype (start/get/stop)
        self._state = state
        self._limite = float(limite_kohm)
        self._period = float(period)
        self._stop_event = threading.Event()   # nao usar `_stop` (ver MotionRecorder)
        self._primeiro = True
        self._ultimo_ruins = None

    def stop(self):
        self._stop_event.set()
        # `join()` de uma thread NUNCA INICIADA levanta RuntimeError
        # ("cannot join thread before it is started"). Desde o item 70 o
        # fluxo normal NAO inicia esta thread (medida SINCRONA pelo
        # `medir_agora` antes do pipeline.start), mas o `on_session_start`
        # (ESPACO do experimentador) e o `finally` do `main` ainda chamam
        # stop() -- sem este guard o PRIMEIRO ESPACO da sessao quebrava
        # (medido: join() em monitor recem-criado levanta RuntimeError).
        if self.is_alive():
            self.join(timeout=2.5)

    def medir_agora(self, tentativas=4, pausa_s=0.6):
        """Mede e publica a impedancia UMA vez, de forma SINCRONA.

        Usado no `main` ANTES do `pipeline.start()`: o get_impedance do
        g.Nautilus so' funciona com o stream parado (o probe mediu
        "GDSError: Data acquisition is running." com o stream ligado). Aqui o
        aparelho ja' esta' aberto e o stream ainda nao comecou -- a janela
        certa. Tenta algumas vezes (o link sem fio pode dar CRC) e publica o
        snapshot para a tela de preparacao; se nada der certo, publica o erro
        real em vez de deixar o painel em "(medindo impedancias...)".
        """
        ultimo_erro = None
        for _ in range(max(1, int(tentativas))):
            if self._stop_event.is_set():
                return False
            try:
                valores = self._medir()
                self._state.set_impedance(valores,
                                          _impedance_table(valores,
                                                           self._limite))
                return True
            except Exception as exc:          # noqa: BLE001 - diagnostico
                ultimo_erro = exc
                self._primeiro = True
                time.sleep(pausa_s)
        self._state.set_impedance(
            None, f"(falha na medicao: {ultimo_erro})")
        return False

    def _medir(self):
        """Uma medida de impedancia, com caminho redundante.

        Primario: aparelho direto (`get_impedance`); o link sem fio do
        g.Nautilus pode falhar com CRC, e apos QUALQUER falha o comando
        'first' tem de ser reenviado (o aparelho nao entendeu o anterior).
        Fallback: API do g.Pype (start_impedance_check/get_impedance/stop),
        que' a mesma que o relatorio `--impedancia` usa.

        O erro do aparelho direto e' PROPAGADO (com o tipo e a mensagem
        reais) quando o aparelho EXISTE mas a leitura falhou -- o except
        antigo ENGOLIA a excecao e re-caia no raise "sem aparelho direto
        nem API do g.Pype", que o `run` trata como PERMANENTE: uma unica
        falha transitria de CRC no link matava o painel inteiro (medido
        no trial de 16/10: tela em "(indisponivel: sem aparelho direto nem
        API do g.Pype)" com o aparelho ligado e aberto). So' a ausencia
        dos DOIS caminhos e' permanente.
        """
        erros = []
        if self._device is not None:
            try:
                # As primeiras leituras do g.Nautilus voltam -10 (nao medido):
                # le em loop por ate' IMPEDANCE_READ_SEC ate' chegar valor
                # valido -- o mesmo que o relatorio `--impedancia` faz. Uma
                # leitura so' (como era) deixava o painel todo em "---"
                # (relato de 01/12/2026: Cz/C3/C4 nao apareciam).
                limite_t = time.monotonic() + IMPEDANCE_READ_SEC
                while True:
                    valores = np.asarray(
                        self._device.get_impedance(self._primeiro),
                        dtype=float)
                    self._primeiro = False
                    if np.any(valores > 0) or time.monotonic() >= limite_t:
                        break
                    time.sleep(0.2)
                return valores
            except Exception as exc:
                self._primeiro = True      # proxima tentativa reenvia 'first'
                erros.append(f"aparelho direto: {type(exc).__name__}: {exc}")
        if self._source is not None and hasattr(self._source,
                                                "get_impedance"):
            try:
                self._source.start_impedance_check()
                try:
                    time.sleep(0.5)
                    valores, _fresh = self._source.get_impedance()
                finally:
                    self._source.stop_impedance_check()
                return np.asarray(valores, dtype=float)
            except Exception as exc:
                erros.append(f"API g.Pype: {type(exc).__name__}: {exc}")
        if not erros:
            # Nenhum dos dois caminhos existe -- permanente de verdade.
            raise RuntimeError("sem aparelho direto nem API do g.Pype")
        # Os caminhos EXISTEM mas falharam: propaga o erro real (transitorio).
        raise RuntimeError(" | ".join(erros))

    def run(self):
        while not self._stop_event.is_set():
            try:
                valores = self._medir()
            except Exception as exc:
                if "sem aparelho" in str(exc):
                    #: Falha PERMANENTE (nem aparelho direto nem API do g.Pype):
                    #: nao ha o que medir -- publica "indisponivel" e a thread
                    #: SAI SOZINHA (contrato de test_parada_threads; sem isto o
                    #: loop virava retry infinito e a tela de preparacao mostrava
                    #: "falha na medicao" pra sempre). Falhas TRANSITORIAS
                    #: (link CRC do g.Nautilus) continuam re-tentando abaixo.
                    self._state.set_impedance(None, f"(indisponivel: {exc})")
                    break
                self._state.set_impedance(None, f"(falha na medicao: {exc})")
                time.sleep(self._period)
                continue
            texto = _impedance_table(valores, self._limite)
            self._state.set_impedance(valores, texto)
            ruins = tuple(_rotulo_canal(i) for i in _indices_ativos(len(valores))
                          if valores[i] < 0 or valores[i] > self._limite)
            if ruins != self._ultimo_ruins:      # so' fala quando MUDA
                self._ultimo_ruins = ruins
                print(texto, flush=True)
                if not ruins:
                    print("[impedancia] TODOS os canais OK -> pode iniciar a "
                          "sessao (ESPACO)", flush=True)
                else:
                    print(f"[impedancia] canais a verificar: {list(ruins)}",
                          flush=True)
            time.sleep(self._period)


def _rotulo_sessao(valor):
    """Rotulo legivel da sessao: 1 -> 'S1'; 'S2' permanece 'S2'."""
    texto = str(valor).strip()
    if texto.upper().startswith("S"):
        return texto.upper()
    return f"S{texto}"


def _ask_participant(args):
    """Questionario do participante no FIM da gravacao (#2).

    Perguntado ao final (e nao no inicio) para nao atrasar a montagem com o
    participante ja' sentado e com o EEG colocado. ENTER mantem o valor padrao;
    Ctrl+C/EOF encerra o questionario sem perder o que ja' foi respondido.
    """
    perguntas = [
        ("participante", "Codigo do participante", args.participante),
        ("sessao", "Sessao (1 ou 2)", _rotulo_sessao(args.sessao)),
        ("idade", "Idade", ""),
        ("sexo", "Sexo (F/M/outro)", ""),
        ("mao_dominante", "Mao dominante (direita/esquerda)",
         args.mao_dominante),
        ("horas_sono", "Horas de sono na ultima noite", ""),
        ("cafeina", "Cafeina/nicotina nas ultimas 2 h (sim/nao)", ""),
        ("medicamentos", "Medicamentos relevantes", ""),
        ("experiencia_eeg", "Ja' participou de experimento com EEG? (sim/nao)",
         ""),
        ("observacoes", "Observacoes do experimentador", ""),
    ]
    respostas = {}
    print("\n--- Questionario do participante (ENTER mantem o padrao) ---",
          flush=True)
    for chave, texto, padrao in perguntas:
        sufixo = f" [{padrao}]" if padrao else ""
        try:
            resposta = input(f"{texto}{sufixo}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("(questionario interrompido pelo experimentador)", flush=True)
            break
        respostas[chave] = resposta or padrao
    respostas["respondido_em"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return respostas


def _write_participant_file(csv_name, meta, respostas):
    """Grava `<prefixo>_participante.json` (dados do participante + meta)."""
    caminho = os.path.splitext(str(csv_name))[0] + "_participante.json"
    try:
        with open(caminho, "w", encoding="utf-8") as handle:
            json.dump({"participante": respostas, "sessao_meta": meta},
                      handle, ensure_ascii=False, indent=2)
        print(f"  Participante -> {os.path.abspath(caminho)}", flush=True)
    except OSError as exc:
        print(f"[participante] falha ao salvar o questionario: {exc}",
              flush=True)


def _motion_file_name(csv_name):
    """Nome do CSV de movimento derivado do CSV de EEG."""
    return f"{os.path.splitext(str(csv_name))[0]}_movimento.csv"


def _file_sha1(path, chunk=1 << 20):
    """SHA1 curto (16 hex) de um arquivo, ou None se nao existir."""
    try:
        digest = hashlib.sha1()
        with open(path, "rb") as handle:
            while True:
                data = handle.read(chunk)
                if not data:
                    break
                digest.update(data)
        return digest.hexdigest()[:16]
    except OSError:
        return None


def _package_versions():
    """Versoes dos pacotes relevantes (reprodutibilidade da sessao)."""
    import importlib.metadata as metadata
    nomes = ["gpype", "gtec-gds", "mediapipe", "opencv-python", "numpy",
             "scipy", "torch", "PySide6", "pykinect2", "comtypes"]
    versoes = {}
    for nome in nomes:
        try:
            versoes[nome] = metadata.version(nome)
        except Exception:
            versoes[nome] = None
    return versoes


def _build_session_meta(args, trials, source, csv_name, events_name,
                        motion_name, priming_dir=None):
    """Metadados da sessao gravados no JSON de eventos (#2).

    Sem isto, juntar as ~25 sessoes do estudo vira arqueologia: nao se sabe a
    qual participante pertence, em que unidade o EEG esta, com que protocolo
    foi gravado nem quais calibracoes valiam naquele dia (o hash resolve isso).
    """
    import platform
    contagem = {}
    for trial in trials:
        chave = f"{trial['objeto']}_{trial['mao']}"
        contagem[chave] = contagem.get(chave, 0) + 1
    raiz = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))), "configs", "calibracao")
    calibracoes = {}
    for base in ("camera_alignment.npz", "stereo_calibration.npz",
                 "hand_landmark_calibration.npz", "overlay_trim.json",
                 "arm_model.json"):
        caminho = os.path.join(raiz, base)
        if os.path.exists(caminho):
            calibracoes[base] = _file_sha1(caminho)
    return {
        "protocolo_versao": PROTOCOL_VERSION,
        "participante": args.participante,
        "sessao": args.sessao,
        "sessao_rotulo": _rotulo_sessao(args.sessao),
        "sessoes_por_participante": SESSIONS,
        "montagem": args.montagem,
        "mao_declarada": args.mao_dominante,
        "inicio_data_hora": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inicio_epoch_s": time.time(),
        "inicio_monotonic_s": time.monotonic(),
        "host": platform.node(),
        "fonte": str(source),
        "fs_eeg_hz": args.fs,
        "fs_movimento_hz": args.mov_hz,
        "movimento_no_csv_de_eeg": bool(MOTION_IN_EEG_CSV),
        "tracking_athena": not bool(getattr(args, "sem_athena", False)),
        "groundtruth_multicam": {
            "fonte_primaria": "par aux0/aux1 triangulado",
            "fallback": ["Kinect+auxiliar", "depth/esqueleto do Kinect"],
            "gate_lateralidade_pose": not bool(getattr(args, "sem_athena", False)),
        },
        "classes": [{"objeto": obj, "mao": mao,
                     "condicao": f"{obj}_{mao}",
                     "codigo": CODE_CONDITION[(obj, mao)]}
                    for obj, mao in CONDITIONS],
        "objetos": list(OBJECTS),
        "posicao_objetos": dict(OBJECT_SIDE),
        "trials_por_classe_planejados": TRIALS_PER_CLASS,
        "trials_por_sessao": len(trials),
        "trials_por_participante": TRIALS_PER_PARTICIPANT,
        "planejamento_protocolo": planejamento_protocolo(),
        "tempos_fase_s": {
            "home": args.home_sec, "me": args.me_sec,
            "pausa_me": args.video_sec, "mi": args.mi_sec,
            "pausa_pos_mi": args.pos_mi_sec,
        },
        "pausa_me": {"tipo": "neutra",
                     "duracao_s": args.video_sec,
                     "animacao": bool(getattr(args, "animacao_me", False)),
                     "video_real": bool(getattr(args, "video_real", False))},
        "sync_palma": {
            "enabled": not bool(getattr(args, "sem_sync_palma", False)),
            "count": int(SYNC_PALMA_COUNT),
            "intervalo_s": float(SYNC_PALMA_DELAY_SEC + SYNC_PALMA_INTERVAL_SEC + 0.6),
            "marcador": int(CODE_SYNC_CLAP),
            "uso": "alinhar EEG + video + IMU pelo BIPE/palma",
        },
        "unidades": {
            "EEG_ChNN": "uV (counts do ADC convertidos; sinal CRU, sem filtro)",
            "Time": "s (relogio do pipeline g.Pype)",
            "t_mono_s (movimento)": "s (time.monotonic; alinhar pelo JSON)",
            "KT_*": "m (relativo a origem)",
            "IMU_roll/pitch/yaw": "graus (relativo a origem)",
            "ARM_* posicoes": "m (relativo a origem)",
            "ARM_* angulos": "graus (absolutos)",
            "PALM_n*/dir*": "versor unitario (absoluto)",
            "Marker": "codigo inteiro",
        },
        "pacotes": _package_versions(),
        "calibracoes_sha1": calibracoes,
        "imu_calibracao": getattr(args, "imu_calibracao", None),
        "arquivos": {"eeg_csv": str(csv_name), "movimento_csv": str(motion_name),
                     "eventos_json": str(events_name),
                     "priming_dir": (str(priming_dir) if priming_dir
                                     else None)},
        "videos": {
            "enabled": bool(getattr(args, "gravar_videos", False)),
            "dir": (
                str(Path(str(args.videos_dir)))
                if getattr(args, "videos_dir", "")
                else (str(Path(str(csv_name)).with_suffix(""))
                      + "_videos")
            ) if getattr(args, "gravar_videos", False) else None,
            "fps_nominal": float(getattr(args, "video_fps", 10.0)),
            "views": ["kinect_rgb", "aux0", "aux1"],
        },
        "tempos_fase_s": {"home": args.home_sec, "me": args.me_sec,
                          "pausa_me": args.video_sec,
                          "video": args.video_sec,   # chave legada
                          "mi": args.mi_sec,
                          "pausa_pos_mi": args.pos_mi_sec},
        "trial_sec": (args.home_sec + args.me_sec + args.video_sec
                      + args.mi_sec + args.pos_mi_sec),
        "trials_por_bloco": args.trials_por_bloco,
        "blocos": args.blocos,
        "pausa_bloco_sec": args.pausa_bloco_sec,
        "instrucoes": (not getattr(args, "sem_instrucoes", False)),
        "trials_teste_pratica": int(getattr(args, "trials_teste", 0)),
        "mi_desenho": bool(getattr(args, "mi_desenho", False)),
        "mi_auto_onset": bool(getattr(args, "mi_auto_onset", False)),
        "condicoes_contagem": contagem,
        "ordem_dos_trials": [t["condicao"] for t in trials],
    }


def _resolve_aux_cameras(valor):
    """Indices das webcams auxiliares a partir de `--aux-cameras`.

    Motivo: o indice do OpenCV e' a POSICAO da camera na enumeracao do
    DirectShow, entao ele MUDA quando uma camera entra/sai do USB. Foi assim que
    "a webcam auxiliar" passou a ser a webcam do LAPTOP (a janela de tracking
    mostrava o rosto de quem esta' no laptop). Vazio/'auto' resolve pelo NOME do
    Windows, deixando a webcam do laptop de fora (ver
    `gt.indices_auxiliares_automaticos`); uma lista explicita ("2,0") continua
    valendo como sempre.

    Imprime o mapa (nome por indice) porque e' isso que o usuario precisa ver
    quando a camera escolhida nao e' a que ele imagina.
    """
    texto = str(valor).strip()
    if texto not in ("", "auto"):
        return tuple(int(index) for index in texto.split(",")
                     if index.strip().lstrip("-").isdigit())
    try:
        import kinect_imu_groundtruth as gt
        indices = gt.indices_auxiliares_automaticos()
        linhas = gt.mapa_de_cameras_resumo()
    except Exception as exc:              # noqa: BLE001 - sem SDK/comtypes
        indices = ()
        linhas = ["nao deu para ler os nomes de camera (%s: %s)"
                  % (type(exc).__name__, exc)]
    print("[cameras] --aux-cameras auto -> %s" % (
        list(indices) if indices else "nenhuma (so' Kinect)"), flush=True)
    for linha in linhas:
        print("[cameras]   " + linha, flush=True)
    if not indices:
        print("[cameras] nenhuma webcam EXTERNA enumerada: a do laptop nao "
              "entra no par estereo (fica no lugar do Kinect). Confira o hub "
              "USB das externas e rode tools\\diagnostico_cameras.py --salvar",
              flush=True)
    return indices



def _hotspot_ligado():
    """True/False se o servico do Ponto de Acesso Movel roda; None = ?"""
    try:
        import subprocess
        saida = subprocess.run(["sc", "query", "icssvc"], capture_output=True,
                               text=True, timeout=3).stdout
        return "RUNNING" in saida.upper()
    except Exception:                                # noqa: BLE001
        return None


def _texto_status_imu(imu):
    """Uma linha por lado para a tela de preparacao + dica do hotspot."""
    partes, faltando = [], False
    for nome, est in imu.estatisticas().items():
        idade = est.get("idade_s")
        if idade is None or idade > 1.0:
            faltando = True
            partes.append(f"IMU {nome.upper()}: SEM DADOS")
        else:
            partes.append(f"IMU {nome}: OK ({est.get('amostras', 0)} amostras)")
    texto = "SENSORES: " + " | ".join(partes)
    if faltando:
        hotspot = _hotspot_ligado()
        texto += ("\n>>> CONFIRA o Ponto de Acesso Movel do Windows "
                  + ("(esta' DESLIGADO) " if hotspot is False else "")
                  + "e se o ESP32 esta' ligado <<<")
    return texto


def _salvar_resumo_aquisicao(csv_name, raw, imu, imu_watchdog, motivo=""):
    """Grava `<csv>_aquisicao.json`: IMUs (taxa, lacunas, quedas) + videos raw.

    Arquivo pequeno e independente do JSON de eventos (que e' do muxer): e' o
    que o QC pos-sessao le primeiro para saber se os sensores ficaram vivos.
    Idempotente: a segunda chamada so' reescreve com o estado final.
    """
    caminho = os.path.splitext(str(csv_name))[0] + "_aquisicao.json"
    dados = {"motivo_fim": motivo,
             "gravado_em": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "imu": {}, "imu_vigia": {}, "videos_raw": None}
    try:
        dados["imu"] = imu.estatisticas()
    except Exception as exc:                         # noqa: BLE001
        dados["imu"] = {"erro": str(exc)}
    try:
        dados["imu_vigia"] = imu_watchdog.resumo()
    except Exception as exc:                         # noqa: BLE001
        dados["imu_vigia"] = {"erro": str(exc)}
    if raw is not None:
        try:
            dados["videos_raw"] = {"pasta": str(raw.pasta),
                                   "meta": str(raw.pasta / "meta.json"),
                                   "status": raw.status(),
                                   "alertas": list(raw.alertas)}
        except Exception as exc:                     # noqa: BLE001
            dados["videos_raw"] = {"erro": str(exc)}
    try:
        with open(caminho, "w", encoding="utf-8") as handle:
            json.dump(dados, handle, ensure_ascii=False, indent=2,
                      default=str)
    except OSError as exc:
        print(f"[aquisicao] AVISO: {caminho} nao gravado ({exc})", flush=True)
    return caminho


class CancelamentoGarantido:
    """Cancela a sessao e GARANTE a saida do processo (ESC/Ctrl+C/botao).

    Por que nao usar so' o `finally` do main(): com a thread de tracking presa
    dentro de codigo NATIVO (cv2.waitKey, pykinect2, gds) aquele `finally` nunca
    termina e o processo ficava VIVO depois do "cancelar" -- foi exatamente o que
    aconteceu na bancada de 25/09/2026 ("travou e nao saiu nem matando o
    processo"). Aqui as paradas rodam numa thread propria com tempo LIMITE e,
    passado o limite, o processo sai de qualquer forma (depois do flush).

    E' chamavel: `cancelamento("ESC do experimentador")`.

    Atributos:
      paradas   -- [(rotulo, callable)] na ordem; a lista pode ser preenchida
                   DEPOIS da criacao (o `main` faz isso), por isso e' mutavel;
      vigias    -- threads de vigia (hotkeys) paradas ANTES do resto (nao deve
                   haver tecla nova chegando no meio do teardown);
      grace_s   -- tempo MAXIMO (s) das paradas "graciosas";
      ao_salvar -- callable() para fechar/alinhar os arquivos e imprimir o
                   resumo depois das paradas e antes de sair;
      saida     -- callable(codigo) que encerra o processo (injetavel: os testes
                   usam um espiao em vez de os._exit).
    """

    def __init__(self, paradas=None, vigias=None, grace_s=ABORT_TEARDOWN_SEC,
                 ao_salvar=None, saida=None, ao_log=None):
        self.paradas = paradas if paradas is not None else []
        self.vigias = vigias if vigias is not None else []
        self.grace_s = float(grace_s)
        self.ao_salvar = ao_salvar
        self.saida = saida if saida is not None else hotkeys.hard_exit
        self.ao_log = ao_log if ao_log is not None else self._log_padrao
        self.motivo = None               # None = ainda nao cancelou

    @staticmethod
    def _log_padrao(texto):
        print(texto, flush=True)

    def __call__(self, motivo="ESC/Ctrl+C", codigo=0):
        if self.motivo is not None:
            # Segundo cancelamento: o experimentador quer sair JA'. Nao espera
            # nada (nem as paradas do primeiro, que podem estar presas).
            self.ao_log("[paradigma] SEGUNDO cancelamento: saindo imediatamente")
            self.saida(1)
            return
        self.motivo = motivo
        self.ao_log(f"[paradigma] CANCELANDO a sessao ({motivo}): "
                    "salvando e saindo")
        for vigia in self.vigias:
            try:
                vigia.stop()
            except Exception:                # noqa: BLE001 - nao impede a saida
                pass
        operador = threading.Thread(target=self._parar, daemon=True,
                                    name="cancelamento")
        operador.start()
        operador.join(self.grace_s)
        if operador.is_alive():
            self.ao_log(f"[paradigma] o encerramento nao terminou em "
                        f"{self.grace_s:g} s (hardware/thread presa): saindo "
                        "mesmo assim")
        self.saida(codigo)

    def _parar(self):
        """Roda as paradas na ordem, sem deixar uma falha impedir as outras."""
        for rotulo, acao in self.paradas:
            try:
                acao()
            except Exception as exc:         # noqa: BLE001 - para o resto
                self.ao_log(f"[paradigma] aviso: {rotulo} nao parou limpo ({exc})")
        if self.ao_salvar is not None:
            try:
                self.ao_salvar()
            except Exception as exc:         # noqa: BLE001 - resumo e' opcional
                self.ao_log(f"[paradigma] aviso: resumo/JSON falhou ({exc})")


def _resumo_cancelado(writer, events_name, csv_name, motion_name):
    """Fecha o JSON e imprime onde ficaram os arquivos de uma sessao cancelada."""
    try:
        events_name = _align_event_json(writer, events_name, csv_name)
    except Exception as exc:                 # noqa: BLE001 - resumo e' opcional
        print(f"[paradigma] aviso: alinhamento do JSON falhou ({exc})",
              flush=True)
    atual = _caminho_real_csv(writer)
    print("[paradigma] gravacao INTERROMPIDA (sessao cancelada):\n"
          f"  EEG        -> {os.path.abspath(atual or csv_name)}\n"
          f"  Movimento  -> {os.path.abspath(motion_name)}\n"
          f"  Eventos    -> {os.path.abspath(events_name)}", flush=True)


def _fechar_janelas_kinect(tracking, sem_janela):
    """Fecha a janela do Kinect pela thread PRINCIPAL (rede de seguranca).

    A `TrackingThread._shutdown` ja' destroi a janela que ela mesma criou, mas
    se aquela thread ficou presa dentro do Kinect/OpenCV ela nunca chega la' e a
    janela sobrevive ao programa (era o "video travado na frente" da bancada de
    25/09/2026). O destroyWindow daqui roda na thread principal, que e' a dona
    da janela no HighGUI.
    """
    if sem_janela or tracking is None or tracking.cv2 is None:
        return
    try:
        tracking.cv2.destroyWindow(tracking.WINDOW_NAME)
    except Exception:                        # noqa: BLE001 - janela pode nao existir
        pass


def _parse_sessao(valor):
    """`--sessao {1,2}`: aceita 1/2 e tambem S1/S2 (compatibilidade)."""
    texto = str(valor).strip().upper()
    if texto.startswith("S"):
        texto = texto[1:]
    try:
        numero = int(texto)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            "sessao invalida: use 1 ou 2 (ou S1/S2)") from None
    if numero not in (1, 2):
        raise argparse.ArgumentTypeError(
            "sessao invalida: use 1 ou 2 (ou S1/S2)")
    return numero


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--source", choices=["generator", "gnautilus"],
                        default="gnautilus")
    parser.add_argument("--mov-hz", type=float, default=MOTION_HZ,
                        help="Taxa do CSV de movimento (arquivo separado).")
    parser.add_argument("--mov-no-eeg-csv", action="store_true",
                        help="Formato antigo: movimento embutido no CSV de EEG.")
    parser.add_argument("--participante", default="P01",
                        help="Identificador do participante (vai no JSON).")
    parser.add_argument("--sessao", type=_parse_sessao, choices=(1, 2),
                        default=1,
                        help="Sessao do participante (1 ou 2; vai no JSON e "
                             "no nome dos arquivos)")
    parser.add_argument("--montagem", default="",
                        help="Montagem de eletrodos (ex.: 'C3,Cz,C4,P3,P4').")
    parser.add_argument("--mao-dominante", default="",
                        help="Mao dominante declarada pelo participante.")
    parser.add_argument("--pasta-sessoes", default="gravacoes",
                        help="Onde gravar as sessoes (CSV de EEG, movimento "
                             "e clipes). Aponte para OUTRO DISCO se quiser "
                             "tirar os dados do OneDrive, ex.: "
                             "'D:\\Mestrado_Dados\\gravacoes'.")
    parser.add_argument("--sem-questionario", action="store_true",
                        help="Nao pergunta os dados do participante no fim.")
    parser.add_argument("--sem-onset", action="store_true",
                        help="Desativa a deteccao do INICIO DO MOVIMENTO "
                             "(marcador 795 + clipe ancorado no onset).")
    parser.add_argument("--sem-painel-impedancia", action="store_true",
                        help="Nao mede/mostra o painel de impedancias na "
                             "preparacao.")
    parser.add_argument("--sem-instrucoes", action="store_true",
                        help="Pula os slides de instrucao antes da pratica.")
    parser.add_argument("--trials-teste", type=int, default=8,
                        help="Trials de PRATICA antes da sessao real "
                             "(0 = nenhuma; cada uma das 4 condicoes aparece "
                             "ao menos uma vez; marcadores com pratica=1 + "
                             "codigo 789)")
    parser.add_argument("--mi-desenho", action="store_true",
                        help="Durante a MI, pulsa o simbolo da mao (ajuda a "
                             "mentalizacao; padrao desligado para manter a "
                             "MI 'limpa' visualmente)")
    parser.add_argument("--mi-auto-onset", action="store_true",
                        help="MI auto-iniciada: a janela da imaginacao so' "
                             "comeca quando o Kinect VE o movimento (795); "
                             "espera limitada por --mi-auto-timeout")
    parser.add_argument("--mi-auto-timeout", type=float, default=4.0,
                        help="Segundos de espera pelo onset na MI antes de "
                             "seguir adiante (--mi-auto-onset)")
    parser.add_argument("--mi-animacao", action="store_true", default=True,
                        help="MI: anima a trajetoria REAL da ME (caminho + marcador "
                             "movel + home/alvo). Padrao LIGADO (o usuario pediu). "
                             "Use --sem-mi-animacao para desligar (cai no esquema "
                             "generico de 4 fases).")
    parser.add_argument("--sem-mi-animacao", action="store_false",
                        dest="mi_animacao",
                        help="Desliga a animacao da trajetoria REAL na MI.")
    parser.add_argument("--sem-priming-arquivo", action="store_true",
                        help="LEGADO (--video-real): nao grava os clipes do "
                             "priming em disco. Sem efeito na animacao.")
    parser.add_argument("--fs", type=float, default=FS)
    parser.add_argument("--channel-count", type=int, default=CHANNEL_COUNT)
    parser.add_argument("--frame-size", type=int, default=FRAME_SIZE,
                        help=("Amostras por bloco (padrao 1: marcador exato). "
                              ">1 alivia a CPU/GIL; no g.Nautilus so' vale o "
                              "NumberOfScans recomendado para a taxa e o "
                              "marcador perde resolucao"))
    parser.add_argument("--switchinterval", type=float, default=0.0,
                        help=("sys.setswitchinterval em s (0 = padrao do "
                              "Python, 0.005). O 0.0005 fixo de 01/12 derrubava "
                              "a taxa de EEG: medido 387 de 500 Hz na "
                              "configuracao completa"))
    parser.add_argument("--blocos", type=int, default=BLOCKS,
                        help="Blocos por sessao (protocolo: 4)")
    parser.add_argument("--trials-por-bloco", type=int,
                        default=TRIALS_PER_BLOCK,
                        help="Trials por bloco (protocolo: 25; o total da "
                             "sessao e' blocos x trials-por-bloco = 100)")
    parser.add_argument("--home-sec", type=float, default=HOME_SEC,
                        help="Repouso com a mao no home (s; padrao 0 no "
                             "protocolo 2.2-pose)")
    parser.add_argument("--me-sec", type=float, default=CUE_ME_SEC,
                        help="Cue + execucao motora (ME) (s; padrao 4)")
    parser.add_argument("--video-sec", type=float, default=PAUSE_VIDEO_SEC,
                        help="Pausa pos-ME (s; nome legado 'video'; "
                             "padrao 4)")
    parser.add_argument("--mi-sec", type=float, default=MI_SEC,
                        help="Imaginacao motora (MI) (s; padrao 4)")
    parser.add_argument("--pos-mi-sec", type=float,
                        default=POST_MI_PAUSE_SEC,
                        help="Pausa depois da MI, antes do proximo trial "
                             "(s; padrao 2)")
    parser.add_argument("--animacao-me", action="store_true",
                        help="LEGADO: mostra a animacao esquematica na pausa "
                             "pos-ME em vez da pausa neutra")
    parser.add_argument("--pausa-bloco-sec", type=float,
                        default=BLOCK_PAUSE_SEC,
                        help="Pausa entre blocos (s). 0 = INDETERMINADA: a "
                             "tela pede ESPACO para iniciar o proximo bloco, "
                             "sem contagem. >0 = contagem configuravel; ESPACO "
                             "a encurta e depois pede confirmacao")
    parser.add_argument("--olhos-abertos", type=float,
                        default=BASELINE_EYES_OPEN_SEC,
                        help="Baseline olhos abertos (s; 0 desativa)")
    parser.add_argument("--olhos-fechados", type=float,
                        default=BASELINE_EYES_CLOSED_SEC,
                        help="Baseline olhos fechados (s; 0 desativa)")
    parser.add_argument("--repouso-ativo", type=float, default=BASELINE_REST_SEC,
                        help="Baseline repouso ativo (s; 0 desativa)")
    parser.add_argument("--sem-sync-palma", action="store_true",
                        help="Desliga a fase de 3 palmas de sincronizacao "
                             "(marcador 785 + video + IMU) apos os baselines")
    parser.add_argument("--contagem", type=int, default=COUNTDOWN)
    parser.add_argument("--contagem-retomada", type=int,
                        default=RETOMADA_CONTAGEM_SEC,
                        help="Contagem (s) antes de retomar os trials depois "
                             "da pausa entre blocos e depois de cancelar um "
                             "trial (0 desliga)")
    parser.add_argument("--sem-bipe-fim", action="store_true",
                        help="Sem o bipe de FIM do hold da ME e do fim da MI")
    parser.add_argument("--sem-bipe-inicio-me", action="store_true",
                        help="Sem o bipe agudo no INICIO da execucao motora")
    parser.add_argument("--canais-ativos", default="",
                        help="Eletrodos montados (nomes 'C3,Cz,C4' ou numeros "
                             "'15,16,17'): so' eles entram no veredito do "
                             "painel de impedancia")
    parser.add_argument("--rotulos-canais", default="",
                        help="Rotulos dos 32 canais em ordem (padrao: touca "
                             "g.Nautilus 32; C3=Ch15, C4=Ch16, Cz=Ch17)")
    parser.add_argument("--hold-sec", type=float, default=HOLD_SEC)
    parser.add_argument("--sem-video", action="store_true",
                        help="Desativa a animacao esquematica pos-ME "
                             "(vai direto da ME para a MI)")
    parser.add_argument("--video-real", action="store_true",
                        help="LEGADO: usa o video real da mao em camera lenta "
                             "(0,5x) em vez da animacao esquematica 2.0-pose")
    parser.add_argument("--sem-preparacao", action="store_true",
                        help="Pula a espera da fase de preparacao "
                             "(usado em testes automatizados)")
    parser.add_argument("--tela-cheia", action="store_true")
    parser.add_argument("--sem-kinect", action="store_true",
                        help="Roda sem Kinect (apenas ESP32; KT_* = NaN)")
    parser.add_argument("--sem-athena", action="store_true",
                        help=("Desliga o gate ATHENA de lateralidade no "
                              "tracking ao vivo (Kinect + auxiliares). "
                              "O ground truth cai no pareamento geometrico "
                              "antigo; use apenas para comparar/diagnosticar"))
    parser.add_argument("--gravar-videos", action="store_true",
                        help="Grava Kinect RGB + aux0/aux1 em MP4 durante a "
                             "sessao (para reprocessar o groundtruth offline)")
    parser.add_argument("--videos-dir", type=str, default="",
                        help="Pasta dos videos (default: <CSV>_videos)")
    parser.add_argument("--video-fps", type=float, default=10.0,
                        help="FPS nominal dos videos (timestamps reais por "
                             "frame ficam no CSV; default 10)")
    parser.add_argument("--video-instrucao", default="",
                        help=("Video curto (~10 s) de alguem fazendo 1-2 "
                              "trials, mostrado em loop nas instrucoes "
                              "(padrao: data\\instrucao\\demo_trial.mp4 se "
                              "existir). Gere com "
                              "tools\\recorta_video_instrucao.py"))
    parser.add_argument("--aquisicao-raw", action="store_true",
                        help=("AQUISICAO RAW (01/12/2026, recomendada): as "
                              "webcams auxiliares e o RGB do Kinect sao "
                              "gravados em threads proprias a ~30 fps com "
                              "timestamp por quadro, SEM MediaPipe/ATHENA nas "
                              "auxiliares. Online fica so' o hibrido minimo do "
                              "Kinect (depth/esqueleto ~15 Hz) para origem "
                              "(500/501) e onset (795). A pose 3D e' calculada "
                              "OFFLINE. Substitui --gravar-videos"))
    parser.add_argument("--raw-dir", default="",
                        help=("Pasta dos videos raw (padrao: "
                              "F:\\mestradopy_videos\\<sessao> quando o F: "
                              "existe; senao <CSV>_videos)"))
    parser.add_argument("--raw-largura", type=int, default=1280)
    parser.add_argument("--raw-altura", type=int, default=720)
    parser.add_argument("--raw-fps", type=float, default=30.0)
    parser.add_argument("--tracking-hz", type=float, default=15.0,
                        help=("Teto do laco do hibrido online do Kinect no "
                              "modo raw (origem/onset). 0 = sem teto"))
    parser.add_argument("--sem-janela-tracking", action="store_true",
                        help=("NAO abre a janela de video do Kinect (OpenCV). "
                              "A medicao e a gravacao continuam identicas; "
                              "serve para a bancada: essa janela e' NATIVA do "
                              "Win32 e rouba o foco do Qt, fazendo ESPACO/ESC "
                              "do paradigma pararem de funcionar"))
    parser.add_argument("--sem-hotkeys", action="store_true",
                        help=("Desliga os hotkeys GLOBAIS (ESPACO/ESC/C em "
                              "qualquer janela). Use se outro programa da "
                              "bancada usar essas teclas"))
    parser.add_argument("--sem-painel-controle", action="store_true",
                        help=("Nao abre o painel do experimentador (janela "
                              "pequena com os botoes de pular/cancelar/"
                              "abortar). Ele ja' nao aparece com --tela-cheia"))
    parser.add_argument("--sem-ik", action="store_true",
                        help=("Desliga a cinematica inversa de elos rigidos: "
                              "ARM_* vem do esqueleto cru do SDK (sem "
                              "arm_model.json)"))
    parser.add_argument("--corpo", action="store_true",
                        help=("Liga o logging dos nos 3D do esqueleto do Kinect "
                              "(corpo inteiro) em camera space bruto. Arquivo: "
                              "corpo_<sessao>_<timestamp>.csv a ~30 Hz."))
    parser.add_argument("--sem-corpo", action="store_true",
                        help="Desliga o logging do corpo (default: ligado se Kinect ativo).")
    parser.add_argument("--aux-cameras", default="",
                        help=("Indices (OpenCV) das webcams auxiliares usadas "
                              "com o Kinect, separados por virgula. O indice do "
                              "OpenCV NAO e' estavel (muda quando uma camera "
                              "entra/sai do USB), entao o padrao e' 'auto': "
                              "todas as webcams MENOS a do laptop, pelo NOME "
                              "do Windows. Confira quem e' quem com "
                              "`tools\\diagnostico_cameras.py --salvar` e fixe "
                              "ex.: --aux-cameras 2,0"))
    parser.add_argument("--sem-zeroing", action="store_true",
                        help=("Desativa a zeragem do IMU pelas cameras "
                              "(colunas IMU_*_pos_* ficam NaN e ZERO_lock_*=0)"))
    parser.add_argument("--imu-lado", type=int, default=1,
                        choices=(1, 2),
                        help=("Lado do UNICO IMU quando a sessao tem so' um "
                              "(1 = direita, 2 = esquerda). Com dois IMUs "
                              "(um por mao) este valor e' ignorado: cada lado "
                              "vai para o seu bloco IMU_L_*/IMU_R_*"))
    parser.add_argument("--imu-portas", default="4210,4211",
                        help=("Portas UDP dos IMUs (ESP32), separadas por "
                              "virgula: '4210,4211' = um por mao (direita, "
                              "esquerda; PADRAO desde 01/12/2026 -- a sessao "
                              "151734 perdeu o IMU esquerdo por rodar so' com "
                              "4210); '4210' = so' a direita. Aceita o formato "
                              "explicito '1:4210,2:4211'"))
    parser.add_argument("--sem-log-imu", action="store_true",
                        help=("Nao grava o log dos IMUs na taxa nativa "
                              "(<csv>_imu_R.csv / _imu_L.csv, todas as "
                              "amostras do ESP32 com o relogio do PC)"))
    parser.add_argument("--sem-calibra-imu", action="store_true",
                        help=("pula o ritual de CALIBRACAO dos IMUs no inicio "
                              "da sessao (aviso por participante + reset do "
                              "ESP32 pela serial + conferencia do bias parado). "
                              "Por padrao ele roda em sessoes com g.Nautilus."))
    parser.add_argument("--porta-imu-serial", default="",
                        help=("porta serial do ESP32 das luvas para o reset de "
                              "calibracao (padrao: detecta o CP210x). Ex.: COM4"))
    parser.add_argument("--impedancia", action="store_true",
                        help="Relatorio de impedancias antes da sessao")
    parser.add_argument("--impedancia-tentativas", type=int, default=3,
                        help="Tentativas da medida de impedancia (o link sem "
                             "fio pode falhar com CRC)")
    parser.add_argument("--impedancia-sec", type=float, default=6.0,
                        help="Duracao de cada medida de impedancia (s)")
    parser.add_argument("--sem-escala-uv", action="store_true",
                        help="Mantem os counts crus do ADC (sem converter "
                             "para uV)")
    parser.add_argument("--sensibilidade", type=float, default=None,
                        help="Sensibilidade do ADC em nV (padrao: a do "
                             "aparelho; g.Nautilus 500 Hz = 2250000)")
    parser.add_argument("--csv", default=None,
                        help="Nome do CSV (padrao: "
                             "gravacao_MEMI_<participante>_s<sessao>_<data>.csv)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


#: Pastas padrao do runtime do GDS (g.tec Suite) no Windows. Medido em
#: 29/09/2026 nesta maquina, depois de instalar o g.tec Suite 2024: o instalador
#: registra APENAS "C:\Program Files\gtec\gNEEDaccess" no PATH de MAQUINA, e e'
#: dessa pasta que saem GDSClientAPI.dll/GDSServer.dll -- que o gtec_gds 1.7.1
#: procura PELO NOME (nao ha caminho embutido). Dai' a armadilha desta bancada:
#: um terminal/IDE aberto ANTES da instalacao herda o PATH antigo e o
#: `--source gnautilus` falha com "GDS library not found" -- a MESMA mensagem do
#: Suite ausente -- com o Suite perfeitamente instalado.
GDS_DLL_DIRS = (
    r"C:\Program Files\gtec\gNEEDaccess",
    r"C:\Program Files (x86)\gtec\gNEEDaccess",
)
GDS_DLL_NOMES = ("GDSClientAPI.dll", "GDSServer.dll")


def _gds_dll_instalada():
    """(pasta, dll) do runtime do GDS presente no DISCO, ou (None, None).

    Ordem: `GDS_LIBRARY` (se o usuario ja' apontou), `GNEEDACCESS_DIR` e as
    pastas padrao do Suite (`GDS_DLL_DIRS`). E' o que separa as duas causas de
    "GDS library not found": Suite AUSENTE ("instale o g.tec Suite") x Suite
    instalado nesta maquina e invisivel para ESTA sessao ("abra o terminal de
    novo") -- consertos e mensagens diferentes. Vive fora de
    `_check_gtec_environment` de proposito: os testes fingem maquinas com e sem
    o Suite.
    """
    pastas = []
    apontada = os.environ.get("GDS_LIBRARY")
    if apontada and os.path.dirname(apontada):
        pastas.append(os.path.dirname(apontada))
    if os.environ.get("GNEEDACCESS_DIR"):
        pastas.append(os.environ["GNEEDACCESS_DIR"])
    pastas.extend(GDS_DLL_DIRS)
    for pasta in pastas:
        for nome in GDS_DLL_NOMES:
            caminho = os.path.join(pasta, nome)
            if os.path.isfile(caminho):
                return pasta, caminho
    return None, None


def _gds_apontar_para(pasta, dll):
    """Faz ESTA sessao achar o runtime do GDS -- sem instalar nada.

    Duas coisas, e as duas foram medidas em 29/09/2026 (PATH velho de proposito,
    com o `_gtec_check.py`): `GDS_LIBRARY` com o CAMINHO COMPLETO da DLL e a
    pasta do Suite prependada no `PATH`. O `os.environ` atualiza o PATH do
    processo e o loader do Windows resolve o nome por ele -- isso vale tambem
    para as DLLs irmas de que o GDSServer depende (o que um GDS_LIBRARY apontando
    para fora da pasta nao garante). Idempotente: nao repete a pasta no PATH nem
    sobrescreve um `GDS_LIBRARY` que o usuario tenha definido.
    """
    os.environ.setdefault("GDS_LIBRARY", dll)
    caminho = os.environ.get("PATH", "")
    partes = [parte.strip().lower() for parte in caminho.split(os.pathsep)]
    if pasta.lower() not in partes:
        os.environ["PATH"] = pasta + os.pathsep + caminho


def _gds_no_path():
    """True quando o runtime do GDS ja' e' resolvido PELO PATH desta sessao.

    Nada de `shutil.which` aqui: no Windows ele so' casa nomes por PATHEXT
    (`.COM;.EXE;.BAT;...`, que NAO tem `.DLL`), entao `which("GDSClientAPI.dll")`
    devolve None COM a DLL no PATH -- medido em 29/09/2026, e a resposta seria
    sempre "precisa reparar". A conta abaixo e' a mesma que o loader faz: para
    cada pasta do PATH, o arquivo existe?
    """
    pastas = os.environ.get("PATH", "").split(os.pathsep)
    return any(os.path.isfile(os.path.join(pasta, nome))
               for pasta in pastas for nome in GDS_DLL_NOMES)


def _erro_pede_gds(erro):
    """True quando a falha e' "nao achei as DLLs" (ver `_gds_dll_instalada`)."""
    texto = str(erro)
    return "GDS library not found" in texto or "Install GDS" in texto


def _erro_pede_headers(erro):
    """True quando o wrapper passou a EXIGIR headers C (culpa do GNEEDACCESS_DIR)."""
    texto = str(erro)
    return ("GDS header not found" in texto
            or "load either header or DLL" in texto
            or "gds_headers" in texto)


def _mensagem_gds(erro, version, venv_python, pasta, dll, notas):
    """Mensagem da falha do GDS com a CAUSA SEPARADA (ver `_check_gtec_environment`).

    `pasta`/`dll` = o que existe no DISCO (`_gds_dll_instalada`), nao o que o
    wrapper conseguiu carregar: e' essa diferenca que decide entre "instale o
    g.tec Suite" e "o Suite esta' aqui e esta sessao nao o ve". `notas` = os
    reparos ja' tentados (entram na mensagem para o usuario nao refazer o que o
    programa tentou).
    """
    cabeca = (f"gtec_gds {version} ({sys.executable}) nao inicializou o GDS "
              f"({type(erro).__name__}: {erro})")
    rodape = "".join(f"\n  {nota}" for nota in notas)
    sem_amplificador = ("  Enquanto isso a bancada inteira roda sem "
                        "amplificador:\n"
                        f"      {venv_python} eeg_motor_paradigm.py "
                        "--source generator")
    if _erro_pede_headers(erro):
        return (
            f"{cabeca}{rodape}\n"
            "  Causa: GNEEDACCESS_DIR aponta para uma pasta SEM os headers C do "
            "g.tec -- e o gtec_gds deste .venv NAO precisa deles (traz as "
            "declaracoes do GDS dentro do pacote): com a variavel definida ele "
            "passa a exigir o GDSClientAPI.h e falha.\n"
            "  Solucao: remova GNEEDACCESS_DIR (nao precisa definir nada) e "
            "rode de novo.\n" + sem_amplificador)
    if _erro_pede_gds(erro):
        if pasta is None:
            return (
                f"{cabeca}{rodape}\n"
                "  Causa: o RUNTIME do g.tec Suite/GDS NAO esta' nesta maquina "
                "(nenhum GDSClientAPI.dll/GDSServer.dll em Program Files\\gtec) "
                "-- trocar de Python NAO resolve: o pacote Python esta' certo e "
                "o que falta e' o driver.\n"
                "  Solucao: instale o g.tec Suite (GDS) e FECHE/ABRA o terminal "
                "depois (o instalador poe C:\\Program Files\\gtec\\gNEEDaccess "
                "no PATH de maquina); se a DLL ficar em outra pasta, aponte "
                "GDS_LIBRARY com o caminho COMPLETO dela.\n" + sem_amplificador)
        return (
            f"{cabeca}{rodape}\n"
            f"  Causa: o g.tec Suite ESTA' instalado ({pasta}) e a DLL existe "
            f"({dll}), mas o gtec_gds nao carregou a DLL NESTA sessao -- o "
            "programa ja' tentou GDS_LIBRARY + PATH aqui e ainda falhou. O caso "
            "tipico e' o PATH: o instalador acrescenta a pasta ao PATH de "
            "MAQUINA e um terminal/IDE aberto ANTES da instalacao continua com "
            "o PATH antigo.\n"
            "  Solucao: feche e abra o terminal (ou o VS Code) e rode de novo "
            "(trocar de Python NAO resolve); se persistir, defina GDS_LIBRARY "
            "com o caminho completo do GDSClientAPI.dll.\n"
            + sem_amplificador)
    return (
        f"{cabeca}{rodape}\n"
        "  Causa mais comum: o GDS nao esta' rodando (servico do g.tec Suite) "
        "ou esta' ocupado por outro programa.\n"
        "  Solucao: confira o servico (`Get-Service GDS`) e rode com o .venv do "
        "projeto:\n"
        f"      {venv_python} eeg_motor_paradigm.py ...")


def _check_gtec_environment():
    """Confere se o gtec_gds desta Python consegue falar com o GDS/g.Nautilus.

    TRES causas de falha distintas, e a mensagem abaixo separa as tres:

      1. PACOTE gtec_gds ausente / Python errada. A segunda instalacao tipica
         desta maquina (C:\\Program Files\\Python, gtec_gds 1.4.0) exige os
         headers C do g.tec em Documentos\\gtec\\gNEEDaccessClientAPI\\C e
         morre com "Initialize failed to load either header or DLL" seguido de
         "NameError: name '_ffi' is not defined". O .venv do projeto tem o
         gtec_gds com as cdefs compiladas dentro do pacote (medido em
         28/09/2026: 1.7.1) -> nesse caso use o .venv;

      2. RUNTIME do GDS ausente: "GDS library not found; tried GDSServer.dll,
         GDSClientAPI.dll". Aqui NAO e' problema do Python (trocar de
         interpretador nao resolve): falta instalar o g.tec Suite/GDS;

      3. SUITE INSTALADO, INVISIVEL PARA ESTA SESSAO (medido em 29/09/2026,
         depois de o usuario instalar o g.tec Suite 2024): as DLLs estao em
         C:\\Program Files\\gtec\\gNEEDaccess -- pasta que o instalador poe no
         PATH de MAQUINA --, mas um terminal/IDE aberto ANTES da instalacao
         carrega o PATH antigo e o gtec_gds (que procura a DLL PELO NOME) falha
         com a mensagem do caso 2, mandando instalar o que ja' esta' instalado.
         Este caso e' REPARADO aqui, em memoria, por `_gds_apontar_para`
         (`GDS_LIBRARY` + PATH), com nota no console; `_gds_dll_instalada` diz
         qual dos dois casos e' (o DISCO responde).

    E a variavel a NAO definir: a mensagem antiga mandava "apontar o diretorio
    em GNEEDACCESS_DIR" quando a DLL estivesse fora do PATH -- medido em
    29/09/2026 que neste gtec_gds (cdefs dentro do pacote) ela Piora tudo: o
    wrapper passa a exigir os headers C e falha com "GDS header not found ...
    unset GNEEDACCESS_DIR". O reparo 1 remove a variavel da sessao e diz isso.

    Todos os tres casos sao NAO-fatais para a bancada: sem amplificador a
    mensagem termina com o comando `--source generator`.
    """
    try:
        import gtec_gds
    except ImportError as exc:
        raise RuntimeError(
            "gtec_gds nao esta instalado nesta Python. Instale o pacote "
            "g.tec (pip install gtec_gds) ou rode com o .venv do projeto."
        ) from exc
    version = getattr(gtec_gds, "__version__", "?")
    venv_python = os.path.join(os.getcwd(), ".venv", "Scripts", "python.exe")

    def _conectados():
        # Atributo resolvido A CADA CHAMADA (e nao com um `from ... import` no
        # topo): os testes trocam `gtec_gds_wrapper.ConnectedDevices` por um
        # duble para fingir GDS ausente/sem headers.
        from gtec_gds.lib.gtec_gds_wrapper import ConnectedDevices
        return [(nome, tipo, uso) for nome, tipo, uso in ConnectedDevices()]

    # REPAROS PREEMPTIVOS -- obrigatoriamente ANTES da primeira chamada ao
    # wrapper: medido em 29/09/2026 (`_gtec_order.py`, casos A/B/C) que o
    # `import gtec_gds` NAO cacheia nada (definir GDS_LIBRARY/PATH depois do
    # import e antes da 1a chamada FUNCIONA), mas uma ConnectedDevices() que
    # FALHOU cacheia a falha (`_initialize_failed`): repetir a chamada depois de
    # corrigir as variaveis falha IGUAL. Ou seja: reparo depois do erro nao
    # serve; tem de ser antes.
    notas = []

    # REPARO 1: GNEEDACCESS_DIR sem os headers C. A mensagem ANTIGA mandava
    # definir essa variavel ("se a DLL ficar fora do PATH") e neste gtec_gds ela
    # ATRAPALHA: o wrapper passa a exigir GDSClientAPI.h. Medido apontando-a
    # para a pasta do Suite, que nao tem os .h. Se a pasta TIVER os headers, a
    # variavel e' respeitada (nao mexemos no que o usuario configurou de proposito).
    dir_gneed = os.environ.get("GNEEDACCESS_DIR")
    if dir_gneed and not os.path.isfile(os.path.join(dir_gneed, "GDSClientAPI.h")):
        os.environ.pop("GNEEDACCESS_DIR", None)
        notas.append(
            f"[gtec] GNEEDACCESS_DIR={dir_gneed} ignorada nesta sessao: o "
            "gtec_gds do .venv traz as declaracoes do GDS dentro do pacote e "
            "com a variavel definida passa a exigir os headers C "
            "(GDSClientAPI.h), que nao existem nessa pasta")

    # REPARO 2: Suite instalado no disco e invisivel para ESTA sessao (PATH
    # velho: o instalador so' mexe no PATH de MAQUINA).
    if not os.environ.get("GDS_LIBRARY") and not _gds_no_path():
        pasta, dll = _gds_dll_instalada()
        if pasta is not None:
            _gds_apontar_para(pasta, dll)
            notas.append(
                f"[gtec] o runtime do GDS esta' em {pasta} e nao no PATH desta "
                "sessao (terminal/IDE aberto ANTES do g.tec Suite): apontei "
                f"GDS_LIBRARY={dll} e prependi a pasta no PATH")

    erro = None
    try:
        dispositivos = _conectados()
    except Exception as exc:
        # Nao so' RuntimeError: o wrapper compilado levanta GDSError e afins.
        erro, dispositivos = exc, None

    if dispositivos is None:
        pasta, dll = _gds_dll_instalada()
        raise RuntimeError(
            _mensagem_gds(erro, version, venv_python, pasta, dll, notas)) from erro
    for nota in notas:
        print(nota, flush=True)
    if not dispositivos:
        print(f"[gtec] gtec_gds {version} OK, mas nenhum dispositivo "
              "conectado encontrado (ligue o g.Nautilus)", flush=True)
    else:
        print(f"[gtec] gtec_gds {version} OK | dispositivos: {dispositivos}",
              flush=True)


def resolve_device(source, _prof=0):
    """Acha o aparelho g.tec ATRAVES do chain do g.Pype (gpype 4.x).

    No gpype 4.0.0 `gp.GNautilus` e' um OChain (Chain -> ProcessingElement,
    SEM `__getattr__`): o `_device` (gtec_gds.GNautilus, que tem
    `get_impedance(first)` e `get_scaling()`) mora no `_GNautilusCore`,
    um dos `internal_nodes` do chain. `getattr(source, "_device", None)`
    devolvia None e o painel de impedancias NUNCA era criado (o gate via
    `hasattr(source, "get_impedance")` tambem falha: o chain nao expoe
    nada) -- a tela de preparacao ficava em "(medindo impedancias...)"
    para sempre (reclamacao do primeiro trial, 14/10). O mesmo resolvedor
    alimenta o relatorio `--impedancia` e a escala counts->uV.
    """
    if source is None or _prof > 4:
        return None
    device = getattr(source, "_device", None)
    if device is not None and (hasattr(device, "get_impedance")
                               or hasattr(device, "get_scaling")):
        return device
    for filho in (getattr(source, "internal_nodes", None) or []):
        achado = resolve_device(filho, _prof + 1)
        if achado is not None:
            return achado
    return None


def build_source(args):
    if args.source == "gnautilus":
        _check_gtec_environment()
        print(f"g.Nautilus: {args.channel_count} canais, "
              f"frame_size={args.frame_size}")
        try:
            return gp.GNautilus(sampling_rate=args.fs,
                                channel_count=args.channel_count,
                                frame_size=args.frame_size)
        except Exception as exc:
            if "No g.Nautilus devices found" not in str(exc):
                raise
            # Medido em 29/09/2026 (g.tec Suite 2024 instalado, GDS rodando e o
            # amplificador desligado): a construcao do node morre AQUI DENTRO,
            # com um traceback de quatro camadas so' do ioiocore/gpype e sem
            # dizer o que fazer -- a pre-checagem acima ja' avisou "nenhum
            # dispositivo", mas quem le' a ultima linha ve' "No g.Nautilus
            # devices found" e nenhum proximo passo. Esta mensagem fecha o caso.
            venv_python = os.path.join(os.getcwd(), ".venv", "Scripts",
                                       "python.exe")
            raise RuntimeError(
                "g.Nautilus: o GDS esta' funcionando, mas NENHUM amplificador "
                "foi encontrado.\n"
                "  Causa: o gtec_gds e o GDS estao OK (a pre-checagem acima "
                "passou) -- o que falta e' o APARELHO: desligado, sem bateria, "
                "sem o dongle/pareamento (Wi-Fi) ou nao registrado na "
                "configuracao do g.Recorder/g.HIsys.\n"
                "  Solucao: ligue o g.Nautilus, confirme a configuracao dele no "
                "g.Recorder e rode de novo. Sem EEG real a bancada inteira "
                "roda com:\n"
                f"      {venv_python} eeg_motor_paradigm.py --source generator"
            ) from exc
    print(f"Generator sintetico: {args.channel_count} canais (teste)")
    # O `frame_size` TEM de ser repassado aqui tambem: o `gp.Generator` tem
    # `frame_size=None` como padrao (o gpype escolhe o dele) e o
    # `RecordingMuxer.setup()` exige 1 amostra por frame. Sem esta linha o modo
    # de BANCADA (`--source generator`, o unico que roda sem o g.Nautilus)
    # morria com "RecordingMuxer exige frame_size=1 na fonte" -- e nem o
    # `--frame-size 1` do terminal resolvia, porque o valor nao chegava ao no
    # (medido em 28/09/2026; era o que impedia testar o cancelamento de trial
    # sem o amplificador conectado).
    return gp.Generator(sampling_rate=args.fs,
                        channel_count=args.channel_count,
                        frame_size=args.frame_size,
                        signal_frequency=10.0, signal_amplitude=10.0,
                        noise_amplitude=5.0)


def _make_counts_to_uv(source_node, args):
    """Cria o no counts -> uV lendo sensibilidade e calibracao do aparelho."""
    device = resolve_device(source_node)
    sensitivity = args.sensibilidade
    if sensitivity is None:
        sensitivity = getattr(device, "sensitivity", None)
    if sensitivity is None:
        sensitivity = 2250000.0
        print("[escala] aviso: o aparelho nao informou a sensibilidade; "
              "usando 2250000 nV (g.Nautilus, 500 Hz, 32 canais)", flush=True)
    factor, offset = 1.0, 0.0
    if device is not None:
        try:
            scaling = device.get_scaling()
            if isinstance(scaling, (tuple, list)) and len(scaling) == 2:
                factor = float(np.mean(np.asarray(scaling[0], dtype=float)))
                offset = float(np.mean(np.asarray(scaling[1], dtype=float)))
        except Exception as exc:
            print(f"[escala] aviso: get_scaling() falhou "
                  f"({type(exc).__name__}: {exc}); usando Factor=1, Offset=0",
                  flush=True)
    return CountsToMicrovolts(sensitivity_nv=sensitivity, factor=factor,
                              offset=offset)


def maior_repeticao_consecutiva(trials, chave="condicao"):
    """Maior sequencia de trials com a MESMA condicao (protocolo: <= 2)."""
    maior = atual = 0
    anterior = None
    for trial in trials:
        valor = trial.get(chave) if isinstance(trial, dict) else trial
        atual = atual + 1 if valor == anterior else 1
        anterior = valor
        maior = max(maior, atual)
    return maior


def _slug_arquivo(texto, padrao="P00"):
    """Trecho seguro para nome de arquivo (participante/sessao)."""
    limpo = "".join(ch if (ch.isalnum() or ch in "-_") else "_"
                    for ch in str(texto).strip())
    return limpo.strip("_") or padrao


def main():
    # Console/pipe do Windows pode usar cp1252: o ioiocore imprime uma tabela
    # com caracteres Unicode no monitor da pipeline e morre se nao couber no
    # codec. Reconfigura para UTF-8 (sem efeito no console interativo).
    import sys

    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass

    args = parse_args()
    # GIL (02/12/2026): o setswitchinterval(0.0005) fixo (01/12, para a fila
    # UDP dos IMUs) fazia as threads disputarem o GIL e a aquisicao de EEG nao
    # chegava a 500 Hz. Com o laco dos hotkeys corrigido, o padrao do Python
    # entrega 500 Hz e os 2 x 68 pacotes/s dos IMUs sem lacuna (teste local).
    if args.switchinterval > 0:
        sys.setswitchinterval(args.switchinterval)
    # Autoteste das somas do protocolo (25x4=100/sessao; 2 sessoes=200).
    validar_planejamento()
    if args.sem_video:
        args.video_sec = 0.0
    # Protocolo 2.0-pose: animacao esquematica por padrao; --video-real liga o
    # caminho LEGADO do clipe do Kinect (camera lenta).
    args.video_real = bool(getattr(args, "video_real", False))
    if args.mov_no_eeg_csv:
        # Formato antigo (movimento embutido no CSV de EEG): util apenas para
        # comparar/compatibilidade. O padrao e' o movimento em arquivo proprio.
        global MOTION_IN_EEG_CSV
        MOTION_IN_EEG_CSV = True
    args.impedancia_painel = not args.sem_painel_impedancia
    # Rotulos 10-20 e canais montados do painel de impedancia (01/12/2026).
    configurar_canais_impedancia(args.rotulos_canais, args.canais_ativos)
    rng = random.Random(args.seed)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    # Sessoes vao para gravacoes/ (a mesma pasta que o treino le com
    # `--data gravacoes/`); essa pasta esta' no .gitignore.
    if args.csv:
        pasta_sessoes = os.path.dirname(str(args.csv))
        csv_name = args.csv
        if pasta_sessoes:
            os.makedirs(pasta_sessoes, exist_ok=True)
    else:
        pasta_sessoes = args.pasta_sessoes
        os.makedirs(pasta_sessoes, exist_ok=True)
        # Nome com PARTICIPANTE e SESSAO: o protocolo 2.0-pose tem 2 sessoes
        # por participante e o arquivo precisa dizer qual delas foi gravada.
        participante = _slug_arquivo(args.participante, "P00")
        csv_name = os.path.join(
            pasta_sessoes,
            f"gravacao_MEMI_{participante}_s{args.sessao}_{stamp}.csv")
    events_name = os.path.splitext(csv_name)[0] + "_eventos.json"

    trials = _ParadigmController.build_trial_list(args.trials_por_bloco,
                                                  args.blocos, rng)
    trial_sec = (args.home_sec + args.me_sec + args.video_sec + args.mi_sec
                 + args.pos_mi_sec)
    n_pausas = max(0, args.blocos - 1)
    estimated = (args.olhos_abertos + args.olhos_fechados + args.repouso_ativo
                 + ORIGIN_CAL_SEC + args.contagem
                 + len(trials) * trial_sec + n_pausas * args.pausa_bloco_sec)
    print(f"Arquivo CSV : {csv_name}\nEventos JSON: {events_name}")
    print(f"Protocolo   : {PROTOCOL_VERSION} | {SESSIONS} sessoes por "
          f"participante | esta: sessao {args.sessao}/{SESSIONS}")
    print(f"Sessao      : {len(trials)} trials em {args.blocos} blocos de "
          f"{args.trials_por_bloco} | trial {trial_sec:g} s "
          f"(ME {args.me_sec:g} + pausa {args.video_sec:g} + "
          f"MI {args.mi_sec:g} + pausa {args.pos_mi_sec:g})")
    contagem = {cond: 0 for cond in CONDITIONS}
    for trial in trials:
        contagem[(trial["objeto"], trial["mao"])] += 1
    detalhe = ", ".join(f"{obj}/{mao}={n}"
                        for (obj, mao), n in sorted(contagem.items()))
    print(f"Condicoes   : {detalhe}")
    esperado = TRIALS_PER_CLASS * len(CONDITIONS)
    if len(trials) == esperado:
        print(f"Planejamento: {TRIALS_PER_CLASS}/classe x {len(CONDITIONS)} "
              f"classes = {TRIALS_PER_SESSION}/sessao | {SESSIONS} sessoes = "
              f"{TRIALS_PER_PARTICIPANT}/participante")
    else:
        print(f"[protocolo] AVISO: modo reduzido/teste: {len(trials)} trials "
              f"nesta sessao (protocolo completo = {esperado}/sessao; "
              f"{TRIALS_PER_PARTICIPANT}/participante em {SESSIONS} sessoes)")
    repeticao = maior_repeticao_consecutiva(trials)
    if repeticao > 2:
        print(f"[protocolo] AVISO: {repeticao} trials seguidos da mesma "
              "classe (limite do protocolo = 2)")
    print(f"Pausa ME    : {args.video_sec:g} s | "
          f"{'ANIMACAO (legado)' if args.animacao_me else 'neutra'}")
    print(f"Pausa pos-MI: {args.pos_mi_sec:g} s")
    print(f"Duracao estimada ~{estimated / 60:.1f} min "
          f"(+ preparacao e pausas; cada pausa so' termina com ESPACO)")

    # --- CALIBRACAO DOS IMUs NO INICIO DE CADA SESSAO (item 101) ------------
    # Aviso por PARTICIPANTE/SESSAO + reset do ESP32 pela serial (as luvas tem
    # de estar PARADAS) + conferencia do bias parado pelo UDP. Historia: um boot
    # com a luva em movimento deixou -12,5 dps de bias na direita = 434
    # graus/min de deriva de yaw; reiniciando parado caiu para -0,20 graus/min.
    # So' roda em aquisicao REAL (gnautilus): generator/simulacao nao tem luvas.
    # Falha aqui nao derruba a sessao (avisa e segue para o operador decidir).
    if getattr(args, "source", "") == "gnautilus" and not getattr(
            args, "sem_calibra_imu", False):
        try:
            portas_imu = tuple(porta for _lado, porta
                               in parse_portas_imu(args.imu_portas))
            args.imu_calibracao = imu_reset.calibra_imu(
                participante=args.participante, sessao=args.sessao,
                portas=portas_imu,
                porta_serial=(args.porta_imu_serial or None),
                confirmar=True)
        except Exception as exc:                    # noqa: BLE001 - nao derrubar
            print(f"AVISO: calibracao dos IMUs falhou ({type(exc).__name__}: "
                  f"{exc}); confira o bias manualmente antes de comecar")
            args.imu_calibracao = None
    else:
        args.imu_calibracao = None

    marker_queue = queue.Queue()
    state = SharedState()
    #: Lado do UNICO IMU (com dois IMUs cada bloco ja' e' rotulado; este valor
    #: resolve so' as amostras em que a mao ativa e' desconhecida, como as
    #: linhas de base do inicio da sessao).
    state.motion["imu_lado"] = int(getattr(args, "imu_lado", 1) or 1)
    #: ImuBank: '4210' = um IMU (comportamento antigo); '4210,4211' = um por mao
    #: (cada lado com o SEU receptor e a SUA fusao/zeragem).
    imu = ImuBank(getattr(args, "imu_portas", "4210,4211"))
    imu.start()
    print(f"[imu] {imu.resumo()}", flush=True)
    # LOG NA TAXA NATIVA + VIGIA (01/12/2026): o CSV de movimento so' ve o IMU
    # no ritmo do laco de tracking; o log guarda TODAS as amostras do ESP32
    # (relogio do PC = o dos marcadores) e o vigia alarma lado sem pacote.
    imu_logs = {}
    if not getattr(args, "sem_log_imu", False):
        try:
            imu_logs = imu.iniciar_log(os.path.splitext(str(csv_name))[0])
            print("[imu] log na taxa nativa: " + " | ".join(
                os.path.basename(c) for c in imu_logs.values()), flush=True)
        except Exception as exc:                     # noqa: BLE001
            print(f"[imu] AVISO: log nativo desligado ({exc})", flush=True)
    marcar_imu = {"on": False}       # so' marca no EEG depois do pipeline.start

    def _evento_imu(code, lado, **extra):
        if not marcar_imu["on"]:
            return
        marker_queue.put({"code": int(code),
                          "nome": CODE_NAMES.get(code, "?"),
                          "hora": time.strftime("%H:%M:%S"),
                          "monotonic_s": round(time.monotonic(), 6),
                          "origem": "vigia_imu",
                          "lado": "direita" if int(lado) == 1 else "esquerda",
                          **extra})

    imu_watchdog = ImuWatchdog(
        imu,
        on_perdido=lambda lado, idade: _evento_imu(
            CODE_IMU_LOST, lado, idade_s=round(float(idade), 3)),
        on_recuperado=lambda lado, dur: _evento_imu(
            CODE_IMU_OK, lado, duracao_s=round(float(dur), 3)),
        avisar=lambda msg: print(
            msg + ("\n[imu] >>> o Ponto de Acesso Movel do Windows esta' "
                   "DESLIGADO: ligue-o (o ESP32 so' conecta nele) <<<"
                   if "ALARME" in msg and _hotspot_ligado() is False
                   else ""), flush=True))
    imu_watchdog.start()

    app = gp.MainApp(caption="Gravacao ME/MI - Execucao e Imaginacao Motora")
    pipeline = gp.Pipeline()
    source = build_source(args)
    # Counts do ADC do g.Nautilus -> uV (o no GNautilus do g.Pype e' pass-through).
    converter = None
    if args.source == "gnautilus" and not args.sem_escala_uv:
        converter = _make_counts_to_uv(source, args)
    bandpass = gp.Bandpass(f_lo=1, f_hi=30)
    notch50 = gp.Bandstop(f_lo=48, f_hi=52)
    notch60 = gp.Bandstop(f_lo=58, f_hi=62)
    # ---- movimento em arquivo proprio (#1) + metadados da sessao (#2) ----
    motion_name = _motion_file_name(csv_name)
    # Pasta dos clipes do priming (#7, LEGADO): so' faz sentido com --video-real;
    # na animacao esquematica nao ha' clipe nenhum para gravar.
    priming_dir = (None if (args.sem_priming_arquivo or not args.video_real)
                   else os.path.splitext(str(csv_name))[0] + "_priming")
    session_meta = _build_session_meta(args, trials, args.source, csv_name,
                                       events_name, motion_name,
                                       priming_dir=priming_dir)
    # ---- AQUISICAO RAW (01/12/2026): videos a ~30 fps, pose OFFLINE ----
    raw = None
    if getattr(args, "aquisicao_raw", False):
        from aquisicao_raw import ProcessoRaw, pasta_padrao_videos
        nome_sessao = Path(str(csv_name)).stem
        raw_dir = (Path(args.raw_dir) if getattr(args, "raw_dir", "")
                   else pasta_padrao_videos(nome_sessao, csv_name))
        # O gravador roda em SUBPROCESSO (ver aquisicao_raw.ProcessoRaw): no
        # mesmo processo o GIL derrubava o Kinect RGB para 13 fps.
        raw = ProcessoRaw(
            raw_dir, aux_indices=_resolve_aux_cameras(args.aux_cameras),
            largura=args.raw_largura, altura=args.raw_altura,
            fps=args.raw_fps, kinect=not args.sem_kinect,
            notas=["gravado pelo eeg_motor_paradigm --aquisicao-raw"],
            extra_meta={"eeg_csv_pedido": str(csv_name),
                        "eventos_json_pedido": str(events_name),
                        "participante": args.participante,
                        "sessao": args.sessao,
                        "imu_logs": imu_logs},
            avisar=lambda msg: print(msg, flush=True))
        print(f"[raw] videos -> {raw_dir}", flush=True)
        # Webcams + RGB do Kinect abertos pelo FILHO antes do tracking abrir o
        # Kinect aqui (nota de 01/12/2026: Kinect primeiro saturava o USB).
        raw.iniciar()
    session_meta["aquisicao"] = {
        "modo": "raw" if raw is not None else "tracking_online_legado",
        "pose_offline": raw is not None,
        "videos_dir": None if raw is None else str(raw.pasta),
        "imu_portas": getattr(args, "imu_portas", ""),
        "imu_logs": imu_logs,
        "nota": ("KT_*/PALM_*/ARM_* do CSV de movimento vem do hibrido "
                 "online do Kinect (depth/esqueleto): auxiliares de UI/"
                 "origem/onset, NAO ground truth. A pose 3D sai do "
                 "processamento offline dos videos raw."
                 if raw is not None else
                 "modo legado: tracking online com MediaPipe nas auxiliares"),
    }
    monitor_taxa = taxa_eeg.EegRateMonitor(
        args.fs, sidecar_path=taxa_eeg.caminho_sidecar(csv_name))
    muxer = RecordingMuxer(marker_queue, state, hold_s=args.hold_sec,
                           fs=args.fs, events_path=events_name,
                           write_motion=MOTION_IN_EEG_CSV,
                           meta=session_meta, rate_monitor=monitor_taxa)
    writer = RecordingCsvWriter(file_name=csv_name)
    # O escopo mostra a EEG FILTRADA (monitoramento) com as linhas de evento;
    # o CSV guarda o sinal cru. O MarkerFanout copia o codigo vigente do muxer.
    fanout = MarkerFanout(muxer)
    marker_channel = args.channel_count  # 0-based: EEG + Marker (fanout)
    # ---- vigilancia da aquisicao (#15) e painel de impedancias (#23/#24) ----
    watchdog = LinkWatchdog(muxer, state, marker_queue,
                            rate_monitor=monitor_taxa)
    state.set_mi_auto(bool(args.mi_auto_onset))
    impedance_device = resolve_device(source)
    impedance_monitor = None
    if args.impedancia_painel and (impedance_device is not None
                                   or hasattr(source, "get_impedance")):
        impedance_monitor = ImpedanceMonitor(impedance_device, state,
                                             source=source)
    elif args.impedancia_painel:
        print("[impedancia] painel desativado: a fonte atual nao expoe o "
              "aparelho (use --source gnautilus)", flush=True)
    mk = gp.TimeSeriesScope.Markers
    scope = gp.TimeSeriesScope(
        amplitude_limit=50, time_window=10,
        markers=[mk(color="r", label="mao esq", channel=marker_channel, value=769),
                 mk(color="b", label="mao dir", channel=marker_channel,
                    value=770),
                 mk(color="g", label="trial", channel=marker_channel,
                    value=768),
                 mk(color="k", label="ME", channel=marker_channel, value=778),
                 mk(color="c", label="MI", channel=marker_channel, value=780),
                 mk(color="y", label="bloco", channel=marker_channel,
                    value=790),
                 mk(color="m", label="pausa", channel=marker_channel,
                    value=792)])

    # O CSV guarda o sinal CRU (apenas counts -> uV). Os filtros (1-30 Hz +
    # notches) vao SO para o escopo de monitoramento: gravar filtrado impedia
    # refazer a analise com outra banda, forcava dupla filtragem no treino
    # (que aplica sosfiltfilt) e criava mismatch de fase entre treino
    # (zero-phase) e tempo real (causal).
    upstream = converter if converter is not None else source
    if converter is not None:
        pipeline.connect(source, converter)
    pipeline.connect(upstream, bandpass)
    pipeline.connect(upstream, muxer)
    pipeline.connect(bandpass, notch50)
    pipeline.connect(notch50, notch60)
    pipeline.connect(notch60, fanout)
    pipeline.connect(fanout, scope)
    pipeline.connect(muxer, writer)

    # ---- videos opcionais das tres vistas (reprocessamento offline) ----
    videos_dir = None
    if getattr(args, "gravar_videos", False) and raw is None:
        if getattr(args, "videos_dir", ""):
            videos_dir = Path(args.videos_dir)
        else:
            videos_dir = Path(str(csv_name)).with_suffix("")
            videos_dir = videos_dir.parent / (videos_dir.name + "_videos")
        print(f"[video] destino: {videos_dir}", flush=True)
    elif getattr(args, "gravar_videos", False):
        print("[video] --gravar-videos ignorado: --aquisicao-raw ja' grava as "
              "3 vistas a ~30 fps", flush=True)
    if raw is not None:
        # HIBRIDO MINIMO: o tracking online fica so' com o Kinect (MediaPipe
        # no RGB do Kinect + depth/esqueleto) para origem/onset; as auxiliares
        # sao da AquisicaoRaw (nenhum MediaPipe/ATHENA nelas).
        aux_tracking = ()
        print("[raw] tracking online = hibrido minimo do Kinect (origem/"
              f"onset, teto {args.tracking_hz:g} Hz); MediaPipe/ATHENA nas "
              "auxiliares DESLIGADOS (pose offline)", flush=True)
    else:
        aux_tracking = _resolve_aux_cameras(args.aux_cameras)
    tracking = TrackingThread(state, imu, with_kinect=not args.sem_kinect,
                              use_ik=not args.sem_ik,
                              aux_indices=aux_tracking,
                              use_zeroing=not args.sem_zeroing,
                              marker_queue=marker_queue,
                              use_onset=not args.sem_onset,
                              show_window=not args.sem_janela_tracking,
                              use_athena=(not args.sem_athena
                                          and raw is None),
                              video_dir=videos_dir,
                              video_fps=getattr(args, "video_fps", 10.0),
                              raw=raw,
                              tracking_hz=(args.tracking_hz
                                           if raw is not None else 0.0))

    # ------------------------------------------------- controle da sessao
    # Cancelamento de emergencia (ESC/Ctrl+C/botao): as listas sao preenchidas
    # ao longo do main, mas o objeto e' criado JA' para funcionar mesmo se
    # disparado no primeiro instante da sessao.
    paradas = []                     # [(rotulo, callable)] na ordem de parada
    vigias = []                      # [hotkeys.GlobalHotkeyWatcher]
    cancelamento = CancelamentoGarantido(
        paradas=paradas, vigias=vigias,
        ao_salvar=lambda: _resumo_cancelado(writer, events_name, csv_name,
                                            motion_name))

    def _por_sinal(signum, _frame):
        """Ctrl+C/Ctrl+Break: cancela como o ESC (antes o Ctrl+C nao saia)."""
        cancelamento(f"sinal {signum} (Ctrl+C/Ctrl+Break)")

    for _nome in ("SIGINT", "SIGBREAK"):
        _numero = getattr(signal, _nome, None)
        if _numero is None:
            continue
        try:
            signal.signal(_numero, _por_sinal)
        except (ValueError, OSError):        # fora da thread principal / SO sem
            pass

    # HOTKEYS GLOBAIS: ESPACO pular, C cancelar trial, ESC abortar. O vigia roda
    # em thread propria e SO' ENFILEIRA (nunca toca em Qt): quem executa e' o
    # tick `_poll_hotkeys` do controlador, na thread principal.
    fila_hotkeys = queue.Queue()
    vigia_hotkeys = hotkeys.GlobalHotkeyWatcher(
        [("space", hotkeys.VK_SPACE, lambda: fila_hotkeys.put("pular")),
         ("c", hotkeys.VK_C, lambda: fila_hotkeys.put("cancelar")),
         ("esc", hotkeys.VK_ESCAPE, lambda: fila_hotkeys.put("abortar")),
         # Pausa do experimentador + TECLADO NUMERICO separado (02/12/2026,
         # NumLock ligado): Num1 = ESPACO, Num2 = C, Num0 = P. ESC (abortar)
         # fica so' no teclado principal de proposito.
         ("p", hotkeys.VK_P, lambda: fila_hotkeys.put("pausar")),
         ("num0", hotkeys.VK_NUMPAD0, lambda: fila_hotkeys.put("pausar")),
         ("num1", hotkeys.VK_NUMPAD1, lambda: fila_hotkeys.put("pular")),
         ("num2", hotkeys.VK_NUMPAD2, lambda: fila_hotkeys.put("cancelar"))],
        enabled=not args.sem_hotkeys,
        on_error=lambda exc: print(f"[hotkeys] vigia parou ({exc})", flush=True))
    vigias.append(vigia_hotkeys)
    print("[hotkeys] teclas GLOBAIS: ESPACO/Num1 pular | C/Num2 cancelar "
          "trial | P/Num0 pausar-retomar | ESC abortar"
          + ("   (DESLIGADAS por --sem-hotkeys)"
             if args.sem_hotkeys else ""), flush=True)

    window = StimulusWindow(
        full_screen=args.tela_cheia,
        on_close=lambda: controller.stop(),
        on_skip=lambda: controller.skip(),
        on_cancel_trial=lambda: controller.cancel_trial(),
        on_abort=lambda: controller.abort(),
        on_pause=lambda: controller.pause_trial())
    controller = _ParadigmController(
        window=window, marker_queue=marker_queue, state=state,
        config={
            "trials": trials,
            "home_sec": args.home_sec,
            "me_sec": args.me_sec,
            "video_sec": args.video_sec,
            "mi_sec": args.mi_sec,
            "pos_mi_sec": args.pos_mi_sec,
            "animacao_me": args.animacao_me,
            # Protocolo 2.0-pose: animacao esquematica (False). `video_real`
            # so' vira True com --video-real (caminho legado do clipe).
            "video_real": args.video_real,
            "sessao": args.sessao,
            "sessoes": SESSIONS,
            "trials_por_bloco": args.trials_por_bloco,
            "blocos": args.blocos,
            "pausa_bloco_sec": args.pausa_bloco_sec,
            "contagem": args.contagem,
            "contagem_retomada": args.contagem_retomada,
            "bipe_fim": not args.sem_bipe_fim,
            "bipe_inicio_me": not args.sem_bipe_inicio_me,
            "olhos_abertos": args.olhos_abertos,
            "olhos_fechados": args.olhos_fechados,
            "repouso_ativo": args.repouso_ativo,
            "sync_palma": not args.sem_sync_palma,
            "preparacao": not args.sem_preparacao,
            "instrucoes": not args.sem_instrucoes,
            "trials_teste": args.trials_teste,
            "status_sensores": lambda: _texto_status_imu(imu),
            "video_instrucao": (getattr(args, "video_instrucao", "")
                                or VIDEO_INSTRUCAO_PADRAO),
            "mi_desenho": args.mi_desenho,
            "mi_auto_onset": args.mi_auto_onset,
            "mi_auto_timeout": args.mi_auto_timeout,
            "mi_animacao": args.mi_animacao,
            # Clipes do priming (#7, LEGADO): so' com --video-real.
            "priming_dir": priming_dir,
            "salvar_priming": (args.video_real
                               and not args.sem_priming_arquivo),
            # Para o painel de impedancias quando a sessao comeca (nao fica
            # conversando com o aparelho durante a gravacao).
            "on_session_start": (None if impedance_monitor is None
                                 else impedance_monitor.stop),
            # Cancelamento (ESC/Ctrl+C/botao ABORTAR): teardown curto + saida
            # garantida, e a fila dos hotkeys globais consumida pelo Qt.
            "on_abort": cancelamento,
            "hotkeys": fila_hotkeys,
        })
    # ESPACO (experimentador) pula a espera/pausa atual; C cancela o trial;
    # ESC aborta a sessao. (Os callbacks ja' foram passados ao StimulusWindow
    # para os atalhos de APLICACAO; aqui fica o caminho do keyPressEvent.)
    window.canvas.on_skip = controller.skip
    window.canvas.on_cancel_trial = controller.cancel_trial
    window.canvas.on_pause = controller.pause_trial
    window.canvas.on_abort = controller.abort
    # PAINEL DO EXPERIMENTADOR: botoes de pular/cancelar/abortar numa janela
    # pequena SEMPRE NO TOPO. Nao aparece em tela cheia (taparia a tela do
    # participante) nem com --sem-painel-controle; nesses casos valem os hotkeys.
    panel = None
    if not args.tela_cheia and not args.sem_painel_controle:
        panel = ExperimenterPanel(controller.skip, controller.cancel_trial,
                                  controller.abort,
                                  on_pause=controller.pause_trial)
        controller.set_panel(panel)
    app.add_widget(scope)

    vigia_hotkeys.start()
    tracking.start()
    window.show()
    window.monitorar_alarmes(state)
    if panel is not None:
        panel.show()
    # IMPEDANCIA ANTES do pipeline.start(): o get_impedance do g.Nautilus so'
    # le com o stream PARADO (medido: "GDSError: Data acquisition is running."
    # quando o device ja' esta' transmitindo -- tools/probe_impedancia.py).
    # Antes o monitor era ligado DEPOIS do start() e cada medida caia nesse
    # erro virando "(falha na medicao...)" para sempre: era isso que fazia o
    # painel nunca aparecer. AQUI o aparelho ja' esta' aberto (build_source) e
    # o stream ainda nao comecou -- a janela certa para medir.
    if impedance_monitor is not None:
        impedance_monitor.medir_agora(tentativas=4)
    pipeline.start()
    watchdog.start()
    marcar_imu["on"] = True          # quedas de IMU viram marcadores 897/896
    if raw is not None:
        raw.iniciar_monitor(periodo_s=60.0,
                            avisar=lambda msg: print(msg, flush=True))
    motion_recorder = MotionRecorder(state, motion_name, hz=args.mov_hz,
                                     fs=args.fs)
    motion_recorder.start()
    
    # Body joints recorder (corpo inteiro em camera space bruto)
    body_recorder = None
    enable_body = (not args.sem_kinect and not args.sem_corpo) or args.corpo
    if enable_body:
        participante = _slug_arquivo(args.participante, "P00")
        body_name = os.path.join(
            pasta_sessoes,
            f"corpo_{participante}_s{args.sessao}_{stamp}.csv")
        body_recorder = BodyJointsRecorder(state, body_name, hz=args.mov_hz,
                                           tracker_ref=tracking)
        body_recorder.start()
        print(f"[corpo] logging ativado: {os.path.basename(body_name)}", flush=True)
    
    # Ordem da parada de EMERGENCIA (ver `CancelamentoGarantido`). Fica AQUI
    # (depois de tudo existir) porque as funcoes de parada sao resolvidas na hora
    # do `extend`: referenciar `motion_recorder` antes da criacao daria NameError.
    resumo_aquisicao = lambda motivo: _salvar_resumo_aquisicao(  # noqa: E731
        csv_name, raw, imu, imu_watchdog, motivo)
    paradas.append(("pipeline de EEG", pipeline.stop))
    if raw is not None:
        # Logo depois do EEG: os escritores precisam esvaziar a fila e fechar
        # o container (um MP4 sem release() fica ilegivel).
        paradas.append(("videos raw", lambda: raw.encerrar("cancelado")))
        cancelamento.grace_s = max(cancelamento.grace_s, 15.0)
    paradas.extend([
        ("gravador de movimento", motion_recorder.stop),
        ("vigia de link", watchdog.stop),
        ("vigia dos IMUs", imu_watchdog.stop),
        ("resumo da aquisicao", lambda: resumo_aquisicao("cancelado")),
        ("imu (UDP)", imu.stop),
    ])
    if body_recorder is not None:
        paradas.append(("gravador de corpo", body_recorder.stop))
    if args.source == "gnautilus" and args.impedancia:
        _impedance_report(source, args.impedancia_tentativas,
                          args.impedancia_sec)
        print("Impedancia medida. Corrija os eletrodos marcados e use ESPACO "
              "na tela de PREPARACAO para iniciar a sessao.", flush=True)
    controller.start(300)
    print("Gravando... ESPACO pula esperas | C cancela o trial | ESC aborta | "
          "Ctrl+C tambem aborta (sai na hora).")
    try:
        app.run()
    finally:
        pipeline.stop()
        if raw is not None:
            raw.encerrar("fim")
        controller.stop()
        motion_recorder.stop()
        watchdog.stop()
        imu_watchdog.stop()
        resumo_aquisicao("fim")
        if impedance_monitor is not None:
            impedance_monitor.stop()
        if body_recorder is not None:
            body_recorder.stop()
        vigia_hotkeys.stop()
        tracking.running = False
        tracking.join(timeout=3.0)
        imu.stop()
        _fechar_janelas_kinect(tracking, args.sem_janela_tracking)
        # O g.Pype anexa timestamp ao CSV: o JSON e' renomeado para o mesmo
        # prefixo e os metadados passam a apontar para os arquivos que existem
        # em disco (antes o resumo anunciava o nome PEDIDO, inexistente).
        events_name = _align_event_json(writer, events_name, csv_name)
        actual_csv = _caminho_real_csv(writer)
        taxa = monitor_taxa.resumo()
        body_info = ""
        if body_recorder is not None:
            body_info = (f"  Corpo      -> {os.path.abspath(body_recorder.path)} "
                         f"({body_recorder.rows} linhas)\n")
        print(f"\nGravacao finalizada:\n"
              f"  EEG        -> {os.path.abspath(actual_csv or csv_name)}\n"
              f"  Movimento  -> {os.path.abspath(motion_name)} "
              f"({motion_recorder.rows} linhas)\n"
              f"{body_info}"
              f"  Eventos    -> {os.path.abspath(events_name)}\n"
              f"  Priming    -> {priming_dir or '(nao salvo)'} "
              f"({tracking.clips_saved} clipes, "
              f"{tracking.clips_bytes / (1024.0 * 1024.0):.1f} MB)\n"
              f"  Vigia EEG  -> {watchdog.perdas} queda(s) de link detectada(s)\n"
              f"  TAXA EEG   -> {taxa['veredito']}: "
              f"{taxa['fs_efetivo_medio']} Hz de {taxa['fs_nominal']:g}, "
              f"atraso {taxa['atraso_final_s']:+.1f} s\n"
              f"  IMUs       -> {imu.resumo()} | quedas "
              f"{imu_watchdog.resumo()['quedas']}\n"
              f"  Videos raw -> {raw.pasta if raw is not None else '(nao)'}")
        if not args.sem_questionario:
            respostas = _ask_participant(args)
            _write_participant_file(actual_csv or csv_name, session_meta,
                                    respostas)


def _read_impedance(device, seconds):
    """Le a impedancia direto do aparelho por `seconds` ('first' no 1o read)."""
    values = None
    first = True
    deadline = time.monotonic() + float(seconds)
    while time.monotonic() < deadline:
        values = np.asarray(device.get_impedance(first), dtype=float)
        first = False
        time.sleep(0.1)
    return values


def _print_impedance(values, limite_kohm=50.0):
    print("[impedancia] valores (kOhm; -10 = desconhecido/nao medido):",
          flush=True)
    bons = 0
    for indice, valor in enumerate(values, 1):
        ruim = valor < 0 or valor > limite_kohm
        bons += 0 if ruim else 1
        aviso = "  <-- verificar eletrodo" if ruim else ""
        print(f"  {_rotulo_canal(indice - 1):9s}: {valor:7.1f}{aviso}")
    print(f"[impedancia] {bons}/{len(values)} canais com contato bom "
          f"(<= {limite_kohm:g} kOhm)", flush=True)


def _impedance_report(source_node, attempts=3, seconds=6.0):
    """Mede e imprime as impedancias do g.Nautilus com retentativas.

    O g.Nautilus mede a impedancia ENQUANTO ESTA TRANSMITINDO e no link sem
    fio o comando pode falhar com 'Invalid CRC checksum'. Em vez de usar a
    thread do g.Pype (que morre em silencio no primeiro erro, deixando todos
    os canais em -10), lemos o aparelho direto em um loop com retentativas.
    """
    device = resolve_device(source_node)
    values = None
    if device is None or not hasattr(device, "get_impedance"):
        print("[impedancia] aparelho sem get_impedance; tentando a API do "
              "g.Pype (start_impedance_check)", flush=True)
        try:
            source_node.start_impedance_check()
            time.sleep(seconds)
            values, _fresh = source_node.get_impedance()
            source_node.stop_impedance_check()
        except Exception as exc:
            print(f"[impedancia] falhou ({type(exc).__name__}: {exc})",
                  flush=True)
            return None
    else:
        for tentativa in range(1, int(attempts) + 1):
            try:
                values = _read_impedance(device, seconds)
                if values is not None and np.any(values > 0):
                    break
                print(f"[impedancia] tentativa {tentativa}/{int(attempts)} "
                      "sem valores validos; repetindo", flush=True)
            except Exception as exc:
                print(f"[impedancia] tentativa {tentativa}/{int(attempts)} "
                      f"falhou ({type(exc).__name__}: {exc}); repetindo",
                      flush=True)
            time.sleep(0.5)
    if values is None:
        print("[impedancia] NAO foi possivel medir (link do g.Nautilus). "
              "Sem eletrodos no escalpo e' normal todos ficarem em -10.",
              flush=True)
        return None
    _print_impedance(values)
    return values


def _caminho_real_csv(writer):
    """Caminho REAL do CSV de EEG, depois que o g.Pype abriu o arquivo.

    `writer` e' o `RecordingCsvWriter`, uma CHAIN do ioiocore: quem guarda o
    caminho final em `_file_path` e' o NO' INTERNO (`_CsvWriterCore`, subclasse
    de `FileWriter`), criado em `create_internal_nodes()`. A chain em si NAO
    tem `_file_path` -- por isso o `getattr(writer, "_file_path", None)` que
    existia nos dois resumos voltava SEMPRE None, e o programa anunciava (e
    gravava nos metadados) o nome PEDIDO em vez do nome em disco.
    Medido em 28/09/2026: a sessao gerou
    `..._20260928_121041_20260928_121043_779.csv` enquanto o JSON apontava
    para `..._20260928_121041.csv` (inexistente). Como o `FileWriter` insere
    timestamp + sufixo de colisao, o nome so' e' conhecido DEPOIS do start();
    ler o no' interno e' o que torna isso possivel.
    """
    caminho = getattr(writer, "_file_path", None)
    if caminho:
        return caminho
    for no in getattr(writer, "_internal_nodes", None) or []:
        caminho = getattr(no, "_file_path", None)
        if caminho:
            return caminho
    return None


def _align_event_json(writer, events_name, csv_name):
    """Alinha o JSON ao nome real do CSV (gp.FileWriter anexa timestamp).

    Devolve o caminho (talvez renomeado) do JSON de eventos, para que quem
    chamou possa imprimir/anunciar o arquivo que EXISTE.
    """
    actual_csv = _caminho_real_csv(writer)
    if not actual_csv:
        return events_name
    new_json = os.path.splitext(actual_csv)[0] + "_eventos.json"
    if os.path.exists(events_name) and new_json != events_name:
        os.replace(events_name, new_json)
        events_name = new_json
    # O sidecar de tempo tambem acompanha o nome real do CSV.
    sidecar = taxa_eeg.caminho_sidecar(csv_name)
    novo_sidecar = taxa_eeg.caminho_sidecar(actual_csv)
    if os.path.exists(sidecar) and novo_sidecar != sidecar:
        try:
            os.replace(sidecar, novo_sidecar)
        except OSError:
            novo_sidecar = sidecar
    try:
        with open(events_name, "r+", encoding="utf-8") as handle:
            payload = json.load(handle)
            payload["arquivo_csv"] = os.path.basename(actual_csv)
            if (isinstance(payload.get("taxa_efetiva"), dict)
                    and os.path.exists(novo_sidecar)):
                payload["taxa_efetiva"]["sidecar_tempo"] = novo_sidecar
            # Os metadados guardam os caminhos PEDIDOS (montados antes de o
            # g.Pype escolher o nome real): sem esta correcao o JSON apontava
            # para um CSV e para um JSON inexistentes. `arquivos.eeg_csv` e'
            # justamente a chave que os scripts de analise usam para achar a
            # gravacao, entao tem de bater com o disco.
            arquivos = payload.get("meta", {}).get("arquivos")
            if isinstance(arquivos, dict):
                arquivos["eeg_csv"] = actual_csv
                arquivos["eventos_json"] = events_name
            handle.seek(0)
            handle.truncate()
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    except (OSError, json.JSONDecodeError):
        pass
    return events_name


if __name__ == "__main__":
    main()
