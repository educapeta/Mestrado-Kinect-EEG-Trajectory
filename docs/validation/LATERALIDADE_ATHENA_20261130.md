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

Sessão `F:\handmvnet_videos\teste_sync3`, modo par, 5 s, `every=2`:

| item | antes | depois |
|---|---:|---:|
| pares escritos | 29/124 (23,4%) | **89/124 (71,8%)** |
| mãos aux0 | 30 | 90 |
| mãos aux1 | 51 | 111 |
| triangulações | 29/29 | 89/89 |
| reprojeção aux0/aux1 (mediana) | 1,856 / 1,910 px | 2,016 / 1,751 px |
| cobertura de junções (mediana) | 82,8% | 94,4% |
| tempo | 4,5 s | 5,4 s |

O teste offline oficial continua passando:

```text
HANDMVNET_VIDEO_OFFLINE_OK: 73/73 checks (13.3s)
```

## 4. Limitações

- `lateralidade_rejections` ficou alto (201 no smoke) porque o ATHENA
  simplificado usa **um** punho de Pose por câmera (prefere o direito); a
  versão completa deveria considerar os dois punhos e o pareamento por
  identidade.
- O módulo é experimental; o pareamento geométrico antigo continua como
  fallback e foi o que sustentou os 89 pares.
- Ainda não há ground truth independente para medir se a lateralidade corrigida
  melhora a precisão 3D.
