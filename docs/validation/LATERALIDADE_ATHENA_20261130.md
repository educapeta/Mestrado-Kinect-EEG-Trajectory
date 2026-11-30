# Correção de lateralidade ATHENA no processamento offline

**Data:** 30/11/2026  
**Arquivos:** `vision/lateralidade_pose.py`,
`tools/handmvnet_video_process.py`, `core/kinect_imu_groundtruth.py`

## 1. O que o agente deixou

O módulo `lateralidade_pose.py` tinha a ideia do ATHENA (Pose + triangulação de
punhos), mas a integração **não funcionava**:

- o processamento chamava `kinect_gt.ensure_pose_model()` e
  `kinect_gt.criar_pose_landmarker()`, que **não existiam**;
- `lateralidade_pose.py` chamava `gt.triangulate_hand_points()` no módulo, mas
  essa função só existe como método de `CameraAlignment`;
- `reproject_wrist_to_cameras` chamava `gt.project_camera_points()`, também
  inexistente no módulo;
- `cv2` era usado no wrapper sem `import cv2`;
- o `PoseLandmarkerWrapper` era criado mas **nunca chamado** no loop; a
  integração estava só no encanamento.

## 2. Correções

- `kinect_imu_groundtruth.py`:
  - `ensure_pose_model()` (modelo `pose_landmarker_lite.task` em `assets/models/`);
  - `criar_pose_landmarker()` com fallback GPU→CPU.
- `lateralidade_pose.py`:
  - `import cv2`;
  - `CameraView.effective_matrix`;
  - triangulação de punhos via `gt.triangulate_pair_points`;
  - reprojeção direta `X_cam = R X_kin + T`, `uv = K X_cam / z`.
- `handmvnet_video_process.py`:
  - um `PoseLandmarkerWrapper` por câmera (evita tracker de vídeo pular de
    uma câmera para outra);
  - conversão contrato local ↔ ATHENA;
  - aplicação de `correct_lateralidade_full` antes do pareamento;
  - fallback para o pareamento antigo se Pose faltar/ falhar;
  - contadores `lateralidade_swaps`/`lateralidade_rejections`.

## 3. Smoke test

Sessão `F:\handmvnet_videos\teste_sync3`, modo par, 8 s, `every=2`:

| item | antes | depois |
|---|---:|---:|
| pares escritos | 29/124 (23,4%) | **95/124 (76,6%)** |
| mãos aux0 | 30 | 98 |
| mãos aux1 | 51 | 119 |
| triangulações | 29/29 | 95/95 |
| reprojeção aux0/aux1 (mediana) | 1,856 / 1,910 px | 2,007 / 1,741 px |
| cobertura de junções (mediana) | 82,8% | 93,7% |
| `lateralidade_rejections` | — | **3** |
| `lateralidade_swaps` | — | **0** |
| tempo | 4,5 s | 7,9 s |

O teste offline oficial continua passando:

```text
HANDMVNET_VIDEO_OFFLINE_OK: 73/73 checks (13.0s)
```

## 4. Refinamento: dois punhos + gate

A primeira versão do ATHENA escolhia apenas o punho **direito** do Pose, então a
mão esquerda era rejeitada por estar longe dele (201 rejeições num smoke de
5 s). O refinamento:

1. extrai **os dois punhos** (esquerdo e direito) por câmera;
2. cada detecção é aceita se estiver perto de **algum** punho;
3. o Pose só desempata o lado quando o MediaPipe Hands retorna desconhecido;
4. as detecções filtradas voltam para o pareamento geométrico normal, em vez
   de serem pareadas por índice.

Resultado: rejeições caíram de 201 para **3**, sem trocas de lado, e a
cobertura subiu para 76,6%.

## 5. Limitações

- O ATHENA continua sendo um gate/desempate, não a versão completa do artigo.
- O pareamento geométrico antigo ainda é o fallback quando o Pose falha.
- Ainda falta validar o conjunto contra uma referência 3D independente; a
  validação de 0,5 m existente é do par geométrico, anterior a este
  refinamento.
