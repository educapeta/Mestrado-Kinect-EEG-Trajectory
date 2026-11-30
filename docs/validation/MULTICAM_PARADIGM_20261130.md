# Multicam no paradigma EEG — revisão e integração

**Data:** 30/11/2026  
**Arquivo:** `src/mestradopy/core/eeg_motor_paradigm.py`  
**Base conceitual:** [athena](https://github.com/neural-control-and-computation-lab/athena)

## 1. O que já existia

O `eeg_motor_paradigm.py` já tinha a thread de tracking com:

- Kinect RGB + profundidade;
- aux0/aux1 via MediaPipe;
- calibração estéreo;
- `KT_*`, `ARM_*`, `PALM_*`, `KT_src`, `KT_onset` no CSV.

Mas a ordem de escolha era:

1. Kinect + uma auxiliar (menor erro de reprojeção);
2. par aux0↔aux1, apenas como fallback;
3. profundidade do Kinect / esqueleto.

Ou seja, na prática o par auxiliar quase nunca era a fonte primária.

## 2. Resultados do protocolo de 0,5 m

Do protocolo `docs/validation/PROTOCOLO_0P5M_20261126.md`:

| medida | par aux0/aux1 | Kinect |
|---|---:|---:|
| deslocamento estimado | 0,4821 m | 0,4901 m |
| erro absoluto vs 0,5 m | 1,79 cm | 0,99 cm |
| CV robusto de rigidez | **2,20%** | 12,13% |
| mediana par × Kinect | — | 42,0 mm |

Leitura honesta:

- o Kinect teve erro **absoluto** um pouco menor no deslocamento final neste teste;
- o par auxiliar teve trajetória/rigidez **muito mais estável** (CV 2,20% vs 12,13%);
- portanto o par é preferível para **forma da trajetória e velocidade**, mas não se
  deve afirmar que ele vence o Kinect em toda métrica.

## 3. Mudança feita

`TrackingThread._resolve_wrist3d` agora tenta **primeiro o par das auxiliares**:

1. se as duas auxiliares veem a mão e o erro mediano de reprojeção é
   `<= TRI_PAIR_MAX_ERRO_PX` (20 px), o par é a fonte primária;
2. senão, tenta Kinect + auxiliar (menor erro);
3. senão, profundidade do Kinect/esqueleto.

A fonte fica registrada como:

```text
triangulado_aux_pair_0+1
```

e `KT_src=1` (triangulado) continua valendo.

## 4. Preflight de bancada

Medido em 30/11/2026:

- aux0 RMS = 1,699 px — utilizável;
- aux1 RMS = 1,315 px — utilizável;
- Kinect RGB: 1920×1080, 209 frames/5 s ≈ 41,6 fps;
- `PREFLIGHT_AQUISICAO_OK`.

## 5. Como validar ao vivo

Durante a prática/aquisição:

- conferir no CSV que `KT_src=1` predomina na ME;
- se aparecer `KT_src=2` com frequência, o par não está sendo aceito;
- checar no console a primeira linha:

```text
[groundtruth] par aux 0+1 (reproj X.X px)
```

- fazer um deslocamento conhecido de 0,5 m na bancada e comparar
  `KT_x/y/z` com a fita métrica;
- se o par falhar, o Kinect+auxiliar continua funcionando como fallback.

## 6. Limitações

- O par depende de as duas auxiliares verem a mão; oclusão de uma delas cai
  para o Kinect+auxiliar.
- O gate de 20 px é conservador; se a bancada tiver reprojeção pior, ajustar.
- Ainda não foi feita aquisição real com o paradigma novo; a validação
  quantitativa final é no CSV da sessão.
