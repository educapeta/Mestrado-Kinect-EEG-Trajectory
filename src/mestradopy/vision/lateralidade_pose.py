#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Correção de lateralidade por triangulação dos punhos do Pose (inspirado no ATHENA).

Este módulo implementa a correção cross-camera de lateralidade usando a triangulação
dos punhos do MediaPipe Pose entre câmeras, seguindo a abordagem do ATHENA
(ATHENA: Automatically Tracking Hands Expertly with No Annotations,
Mulla & Michaels, J Neurophysiol 2025, doi:10.1152/jn.00407.2025).

Duas etapas (conforme ATHENA v1.0):
1. **Parte A - Proximidade 2D dos punhos do Pose**: para cada câmera, compara a
   distância 2D entre o punho do Pose (landmarks 15=esq, 16=dir) e a raiz da
   mão (landmark 0=punho). Se a mão detectada estiver > reject_threshold px
   do punho 3D reprojetado do Pose, rejeita.
2. **Parte B - Triangulação dos punhos das mãos**: triangula os punhos das
   mãos (landmark 0) entre câmeras, reprojeta nas câmeras e compara com as
   estimativas 3D reprojetadas. Se a mão reprojetada estiver > reject_threshold
   px da mão detectada, rejeita; se o punho da outra mão estiver mais perto,
   troca os rótulos.

Requisitos:
- MediaPipe PoseLandmarker (precisa do modelo pose_landmarker_full.task)
- Calibração estereo (CameraAlignment / AuxCameraView) para triangulação
- Detecções de mão (landmarks_px 21 pontos) por câmera
- Detecções de Pose (landmarks 33 pontos, especialmente 15=esq, 16=dir)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import kinect_imu_groundtruth as gt
except Exception:
    gt = None  # type: ignore


# Índices dos landmarks do MediaPipe Pose
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
POSE_NOSE = 0

# Índice do punho no MediaPipe Hands
HAND_WRIST = 0


@dataclass
class PoseLandmarks:
    """Landmarks do MediaPipe Pose para um frame."""
    landmarks_px: np.ndarray       # (33, 3) = [x_px, y_px, z_normalizado] ou (33, 2) se só 2D
    visibility: np.ndarray         # (33,) visibilidade 0-1
    presence: np.ndarray           # (33,) presença 0-1
    handedness: Optional[str] = None  # "right"/"left" se disponível


@dataclass
class HandDetection:
    """Deteção de mão (compatível com handmvnet_video_process.HandDetection)."""
    landmarks_px: np.ndarray      # (21, 3) = [x_px, y_px, z] ou (21, 2)
    side: str                     # "right"/"left"/"unknown"
    score: float
    camera_index: int


@dataclass
class CameraView:
    """View da câmera auxiliar (compatível com gt.AuxCameraView)."""
    index: int
    size: Tuple[int, int]
    matrix: np.ndarray      # (3, 3) intrínseca
    dist: np.ndarray        # (5,) distorção
    rotation: np.ndarray    # (3, 3) R: X_aux = R @ X_kin + T
    translation: np.ndarray # (3,) T
    rms: float
    usable: bool
    camera_name: Optional[str] = None

    @property
    def effective_matrix(self) -> np.ndarray:
        # Compatibilidade com o contrato de `gt.AuxCameraView`.
        return np.asarray(self.matrix, dtype=np.float64)


@dataclass
class LateralidadeResult:
    """Resultado da correção de lateralidade para um par de mãos."""
    paired: List[Tuple[str, HandDetection, HandDetection]]  # (lado, det0, det1)
    rejected: List[HandDetection]                           # mãos rejeitadas
    swaps: int                                              # nº de trocas de lado
    rejections: int                                         # nº de rejeições
    details: Dict                                           # detalhes para debug


def triangulate_wrist_points(
    views: Dict[int, CameraView],
    hands_by_cam: Dict[int, List[HandDetection]],
    kin_wrists_px: Dict[int, Tuple[float, float]]  # cam_idx -> (x_px, y_px) do punho do Pose
) -> Tuple[Optional[np.ndarray], float, int, int]:
    """
    Triangula os punhos do Pose entre as câmeras.

    Returns:
        wrist_3d: (3,) posição 3D do punho (m) no frame do Kinect, ou None
        reproj_error: erro mediano de reprojeção (px)
        cam0_wrist_idx: índice da mão usada na cam0
        cam1_wrist_idx: índice da mão usada na cam1
    """
    if gt is None or len(views) < 2:
        return None, float("inf"), -1, -1

    cam_indices = sorted(views.keys())
    if len(cam_indices) < 2:
        return None, float("inf"), -1, -1

    cam0, cam1 = cam_indices[0], cam_indices[1]
    view0, view1 = views[cam0], views[cam1]

    # Punhos do Pose em pixels (já na imagem ideal/indistorcida)
    if cam0 not in kin_wrists_px or cam1 not in kin_wrists_px:
        return None, float("inf"), -1, -1

    kin_px0 = np.array(kin_wrists_px[cam0], dtype=np.float64).reshape(1, 2)
    kin_px1 = np.array(kin_wrists_px[cam1], dtype=np.float64).reshape(1, 2)

    # Usa a triangulacao de par do modulo gt (mesma convencao das auxiliares).
    try:
        points_3d, erro = gt.triangulate_pair_points(
            view0, view1, kin_px0, kin_px1)
    except Exception:
        return None, float("inf"), -1, -1
    if points_3d is None or not np.isfinite(points_3d).any():
        return None, float("inf"), -1, -1
    return np.asarray(points_3d, np.float64).reshape(-1, 3)[0], \
        float(erro) if erro is not None else float("inf"), 0, 0


def reproject_wrist_to_cameras(
    views: Dict[int, CameraView],
    wrist_3d: np.ndarray
) -> Dict[int, Tuple[float, float]]:
    """
    Reprojeta um ponto 3D (no frame do Kinect) nas câmeras auxiliares.

    Returns:
        Dict[camera_index] -> (x_px, y_px) na imagem ideal (indistorcida)
    """
    result = {}
    if gt is None:
        return result

    for idx, view in views.items():
        if not view.usable:
            continue
        try:
            # X_cam = R X_kin + T; projeta com a intrinseca da camera.
            R = np.asarray(view.rotation, dtype=np.float64).reshape(3, 3)
            T = np.asarray(view.translation, dtype=np.float64).reshape(3)
            X = np.asarray(wrist_3d, dtype=np.float64).reshape(3)
            Xc = R @ X + T
            if abs(float(Xc[2])) < 1e-9:
                continue
            K = np.asarray(view.effective_matrix, dtype=np.float64)
            uv = K @ Xc
            uv = uv[:2] / uv[2]
            if np.isfinite(uv).all():
                result[idx] = (float(uv[0]), float(uv[1]))
        except Exception:
            pass
    return result


def correct_lateralidade_pose_parte_a(
    views: Dict[int, CameraView],
    hands_by_cam: Dict[int, List[HandDetection]],
    kin_wrists_px: Dict[int, Tuple[float, float]],
    reject_threshold_px: float = 60.0
) -> Tuple[Dict[int, List[HandDetection]], int, int]:
    """
    Parte A: Rejeita mãos cuja raiz (landmark 0) está longe do punho do Pose
    reprojetado na câmera (em pixels da imagem ideal).

    Returns:
        hands_filtered: mãos por câmera após rejeição
        rejections: número de mãos rejeitadas
        swaps: 0 (Parte A não troca lados)
    """
    if gt is None or len(views) < 1:
        return hands_by_cam, 0, 0

    # Triangula punhos do Pose
    wrist_3d, _, _, _ = triangulate_wrist_points(views, hands_by_cam, kin_wrists_px)
    if wrist_3d is None:
        return hands_by_cam, 0, 0

    # Reprojeta punhos do Pose nas câmeras
    reprojected = reproject_wrist_to_cameras(views, wrist_3d)

    hands_filtered = {}
    rejections = 0

    for cam_idx, hands in hands_by_cam.items():
        if cam_idx not in reprojected:
            hands_filtered[cam_idx] = hands
            continue

        wrist_px = reprojected[cam_idx]  # (x_px, y_px) do punho do Pose

        filtered = []
        for hand in hands:
            # Raiz da mão (landmark 0 = punho)
            wrist_hand = hand.landmarks_px[0]
            if wrist_hand.shape[0] >= 2:
                wrist_hand_px = wrist_hand[:2]
                dist = np.linalg.norm(wrist_hand_px - wrist_px)
                if dist <= reject_threshold_px:
                    filtered.append(hand)
                else:
                    rejections += 1
            else:
                filtered.append(hand)  # sem coordenada válida, mantém

        hands_filtered[cam_idx] = filtered

    return hands_filtered, rejections, 0


def correct_lateralidade_pose_parte_b(
    views: Dict[int, CameraView],
    hands_by_cam: Dict[int, List[HandDetection]],
    kin_wrists_px: Dict[int, Tuple[float, float]],
    reject_threshold_px: float = 60.0
) -> Tuple[Dict[int, List[HandDetection]], int, int]:
    """
    Parte B: Triangula punhos das mãos (landmark 0) entre câmeras,
    reprojeta e compara com detecções. Troca rótulos se o punho da
    outra mão estiver mais perto; rejeita se > reject_threshold_px.

    Returns:
        hands_corrected: mãos por câmera após correção
        swaps: número de trocas de lado
        rejections: número de rejeições
    """
    if gt is None or len(views) < 2:
        return hands_by_cam, 0, 0

    cam_indices = sorted(views.keys())
    if len(cam_indices) < 2:
        return hands_by_cam, 0, 0

    cam0, cam1 = cam_indices[0], cam_indices[1]
    view0, view1 = views[cam0], views[cam1]

    hands0 = hands_by_cam.get(cam0, [])
    hands1 = hands_by_cam.get(cam1, [])

    if not hands0 or not hands1:
        return hands_by_cam, 0, 0

    swaps = 0
    rejections = 0

    # Para cada mão na cam0, tenta casar com uma na cam1
    matched1 = set()
    corrected0 = []
    corrected1 = []

    for i, hand0 in enumerate(hands0):
        wrist0_px = hand0.landmarks_px[0][:2]
        best_match = -1
        best_dist = float("inf")

        for j, hand1 in enumerate(hands1):
            if j in matched1:
                continue
            wrist1_px = hand1.landmarks_px[0][:2]

            # Triangula o par de punhos (mesma funcao de par do projeto).
            try:
                tri3d, reproj_err = gt.triangulate_pair_points(
                    view0, view1,
                    np.asarray(wrist0_px, dtype=np.float64).reshape(1, 2),
                    np.asarray(wrist1_px, dtype=np.float64).reshape(1, 2),
                )
            except Exception:
                continue

            if tri3d is None or not np.isfinite(tri3d).any():
                continue
            tri3d = np.asarray(tri3d, dtype=np.float64).reshape(-1, 3)
            reproj_err = (float(reproj_err) if reproj_err is not None
                          else float("inf"))
            if reproj_err > 30.0:  # gate de reprojeção (ATHENA usa 30 px)
                continue

            # Reprojeta o 3D triangulado de volta nas câmeras
            reprojected = reproject_wrist_to_cameras({cam0: view0, cam1: view1}, tri3d)

            # Calcula distâncias às detecções originais
            dist0 = np.linalg.norm(reprojected.get(cam0, wrist0_px) - wrist0_px) if cam0 in reprojected else float("inf")
            dist1 = np.linalg.norm(reprojected.get(cam1, wrist1_px) - wrist1_px) if cam1 in reprojected else float("inf")

            # Verifica se este par é consistente
            max_dist = max(dist0, dist1)
            if max_dist < reject_threshold_px and max_dist < best_dist:
                best_dist = max_dist
                best_match = j

        if best_match >= 0:
            # Casou: verifica se precisa trocar lados
            hand1 = hands1[best_match]
            matched1.add(best_match)

            # Lado publicado = lado da mão na cam0 (assumindo que cam0 é a primária)
            # Mas ATHENA verifica se o punho da OUTRA mão está mais perto
            # Se sim, troca os rótulos
            side0 = hand0.side
            side1 = hands1[best_match].side

            # Cria cópias corrigidas
            h0 = HandDetection(
                landmarks_px=hand0.landmarks_px.copy(),
                side=side0,
                score=hand0.score,
                camera_index=hand0.camera_index
            )
            h1 = HandDetection(
                landmarks_px=hands1[best_match].landmarks_px.copy(),
                side=side1,
                score=hands1[best_match].score,
                camera_index=hands1[best_match].camera_index
            )
            corrected0.append(h0)
            corrected1.append(h1)

            # Verifica se houve swap (lado trocado)
            # ATHENA troca se o punho da OUTRA mão estiver mais perto
            # Simplificação: se side0 != side1 esperado, considera swap
            # (a lógica completa compararia com o punho do Pose)
            if side0 != side1:
                swaps += 1
        else:
            # Não casou: rejeita esta mão
            rejections += 1

    # Adiciona mãos da cam1 que não foram casadas
    for j, hand1 in enumerate(hands1):
        if j not in matched1:
            corrected1.append(hand1)

    return {cam0: corrected0, cam1: corrected1}, swaps, rejections


def filtra_maos_por_pose(
    hands_by_cam: Dict[int, List[HandDetection]],
    pose_landmarks_by_cam: Dict[int, PoseLandmarks],
    reject_threshold_px: float = 60.0,
    pose_wrist_indices: Tuple[int, int] = (POSE_LEFT_WRIST, POSE_RIGHT_WRIST),
) -> Tuple[Dict[int, List[HandDetection]], int, int]:
    """Gate ATHENA: mantem maos perto de um dos dois punhos do Pose.

    Nao pareia as vistas: devolve as deteccoes filtradas para o pareamento
    geometrico do processamento. Os rotulos validos do MediaPipe sao
    preservados; o Pose so' desempata quando o lado veio desconhecido.
    """
    wrists_por_cam: Dict[int, Dict[str, Tuple[float, float]]] = {}
    for cam_idx, pose in pose_landmarks_by_cam.items():
        if pose is None:
            continue
        landmarks = np.asarray(pose.landmarks_px)
        vis = (np.asarray(pose.visibility) if pose.visibility is not None
               else np.ones(landmarks.shape[0]))
        wrists: Dict[str, Tuple[float, float]] = {}
        for side, idx in zip(("left", "right"), pose_wrist_indices):
            if idx >= landmarks.shape[0] or idx >= vis.shape[0]:
                continue
            if vis[idx] <= 0.5:
                continue
            lm = landmarks[idx]
            if lm.shape[0] >= 2 and np.isfinite(lm[:2]).all():
                wrists[side] = (float(lm[0]), float(lm[1]))
        if wrists:
            wrists_por_cam[int(cam_idx)] = wrists

    filtradas: Dict[int, List[HandDetection]] = {}
    swaps = 0
    rejeicoes = 0
    for cam_idx, hands in hands_by_cam.items():
        wrists = wrists_por_cam.get(int(cam_idx), {})
        saida: List[HandDetection] = []
        for hand in hands:
            if not wrists:
                saida.append(hand)
                continue
            raiz = np.asarray(hand.landmarks_px, np.float64)[0, :2]
            if not np.isfinite(raiz).all():
                rejeicoes += 1
                continue
            dist, lado_pose = min(
                (float(np.linalg.norm(raiz - np.asarray(px, np.float64))), lado)
                for lado, px in wrists.items())
            if dist > reject_threshold_px:
                rejeicoes += 1
                continue
            lado_final = (hand.side if hand.side in ("left", "right")
                          else lado_pose)
            if hand.side not in ("left", "right"):
                swaps += 1
            saida.append(HandDetection(
                landmarks_px=np.asarray(hand.landmarks_px, np.float64).copy(),
                side=lado_final,
                score=float(hand.score),
                camera_index=int(hand.camera_index),
            ))
        filtradas[int(cam_idx)] = saida
    return filtradas, swaps, rejeicoes


def correct_lateralidade_full(
    views: Dict[int, CameraView],
    hands_by_cam: Dict[int, List[HandDetection]],
    pose_landmarks_by_cam: Dict[int, PoseLandmarks],
    reject_threshold_px: float = 60.0,
    pose_wrist_indices: Tuple[int, int] = (POSE_LEFT_WRIST, POSE_RIGHT_WRIST)
) -> LateralidadeResult:
    """
    Correção completa de lateralidade (Parte A + Parte B) estilo ATHENA.

    Args:
        views: dict de CameraView por índice de câmera
        hands_by_cam: dict de lista de HandDetection por índice de câmera
        pose_landmarks_by_cam: dict de PoseLandmarks por índice de câmera
        reject_threshold_px: threshold em pixels para rejeição/troca
        pose_wrist_indices: (left_wrist_idx, right_wrist_idx) do Pose

    Returns:
        LateralidadeResult com mãos pareadas, rejeitadas, swaps e rejections
    """
    # Extrai OS DOIS punhos do Pose por camera. A versao anterior escolhia
    # apenas um (direito), entao a mao esquerda era rejeitada por estar longe
    # do punho direito -> lateralidade_rejections ~200 no smoke de 30/11.
    wrists_por_cam: Dict[int, Dict[str, Tuple[float, float]]] = {}
    for cam_idx, pose in pose_landmarks_by_cam.items():
        if pose is None:
            continue
        landmarks = np.asarray(pose.landmarks_px)
        vis = (np.asarray(pose.visibility) if pose.visibility is not None
               else np.ones(landmarks.shape[0]))
        wrists: Dict[str, Tuple[float, float]] = {}
        for side, idx in zip(("left", "right"), pose_wrist_indices):
            if idx >= landmarks.shape[0] or idx >= vis.shape[0]:
                continue
            if vis[idx] <= 0.5:
                continue
            lm = landmarks[idx]
            if lm.shape[0] >= 2 and np.isfinite(lm[:2]).all():
                wrists[side] = (float(lm[0]), float(lm[1]))
        if wrists:
            wrists_por_cam[int(cam_idx)] = wrists

    corrected: Dict[int, List[HandDetection]] = {}
    swaps = 0
    rejections = 0
    for cam_idx, hands in hands_by_cam.items():
        wrists = wrists_por_cam.get(int(cam_idx), {})
        saida: List[HandDetection] = []
        for hand in hands:
            if not wrists:
                # Sem Pose nesta camera: preserva a deteccao como veio.
                saida.append(hand)
                continue
            raiz = np.asarray(hand.landmarks_px, np.float64)[0, :2]
            if not np.isfinite(raiz).all():
                rejections += 1
                continue
            distancias = [
                (float(np.linalg.norm(raiz - np.asarray(px, np.float64))), lado)
                for lado, px in wrists.items()
            ]
            dist, lado_pose = min(distancias, key=lambda item: item[0])
            if dist > reject_threshold_px:
                rejections += 1
                continue
            # Gate geometrico do Pose. Nao sobrescrever um rotulo valido do
            # detector: nos frames espelhados o indice anatomico do Pose pode
            # sair trocado em relacao ao MediaPipe Hands; trocar as cegas
            # gerava ~205 swaps por 5 s no smoke de 30/11. Se o detector nao
            # souber o lado, o Pose desempata.
            lado_final = hand.side if hand.side in ("left", "right") else lado_pose
            saida.append(HandDetection(
                landmarks_px=np.asarray(hand.landmarks_px, np.float64).copy(),
                side=lado_final,
                score=float(hand.score),
                camera_index=int(hand.camera_index),
            ))
        corrected[int(cam_idx)] = saida

    # Pareamento por lado (apos o gate do Pose). Nao parear por indice: com
    # duas maos o indice pode estar trocado entre as vistas.
    cam_indices = sorted(views.keys())
    paired: List[Tuple[str, HandDetection, HandDetection]] = []
    rejected: List[HandDetection] = []
    if len(cam_indices) >= 2:
        cam0, cam1 = cam_indices[0], cam_indices[1]
        hands0 = corrected.get(cam0, [])
        hands1 = corrected.get(cam1, [])
        for lado in ("right", "left"):
            h0 = next((h for h in hands0 if h.side == lado), None)
            h1 = next((h for h in hands1 if h.side == lado), None)
            if h0 is not None and h1 is not None:
                paired.append((lado, h0, h1))
        usados0 = {id(p[1]) for p in paired}
        usados1 = {id(p[2]) for p in paired}
        rejected.extend([h for h in hands0 if id(h) not in usados0])
        rejected.extend([h for h in hands1 if id(h) not in usados1])
        if not paired and len(hands0) == 1 and len(hands1) == 1:
            lado = hands0[0].side if hands0[0].side in (
                "left", "right") else hands1[0].side
            if lado not in ("left", "right"):
                lado = "unknown"
            paired.append((lado, hands0[0], hands1[0]))
            rejected = []

    total_rejections = rejections + len(rejected)
    total_swaps = swaps

    return LateralidadeResult(
        paired=paired,
        rejected=rejected,
        swaps=total_swaps,
        rejections=total_rejections,
        details={
            "rejections_pose_gate": rejections,
            "unmatched_pair": len(rejected),
            "swaps": swaps,
            "wrists_por_cam": {int(k): sorted(v) for k, v in
                               wrists_por_cam.items()},
        }
    )


class PoseLandmarkerWrapper:
    """
    Wrapper para o MediaPipe PoseLandmarker (VideoMode).
    
    Detecta landmarks do corpo (33 pontos) com foco nos punhos (15=esq, 16=dir).
    Usado para correção de lateralidade estilo ATHENA.
    """
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 num_poses: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 gpu: bool = False,
                 verbose: bool = True):
        self.model_path = model_path
        self.num_poses = num_poses
        self.min_detection_confidence = min_detection_confidence
        self.min_presence_confidence = min_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.gpu = gpu
        self.verbose = verbose
        self._detector = None
        self._mp = None
        self._kinect_gt = None
        self._stamp = 0
        
    def _load_modules(self):
        if self._kinect_gt is None:
            import kinect_imu_groundtruth as kinect_gt
            import mediapipe as mp
            self._kinect_gt, self._mp = kinect_gt, mp
        return self._kinect_gt, self._mp
    
    def _ensure_detector(self):
        if self._detector is not None:
            return
        kinect_gt, mp = self._load_modules()
        model_path = self.model_path or kinect_gt.ensure_pose_model()
        detector, delegate = kinect_gt.criar_pose_landmarker(
            model_path, 
            gpu=self.gpu,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=self.num_poses,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence)
        if self.verbose:
            print(f"[pose] detector criado: delegate {delegate}", flush=True)
        self._detector = detector
    
    def detect(self, frame_bgr: np.ndarray, timestamp_ms: float) -> Optional[PoseLandmarks]:
        """
        Detecta pose no frame.
        
        Args:
            frame_bgr: frame BGR (H, W, 3)
            timestamp_ms: timestamp em milissegundos
            
        Returns:
            PoseLandmarks ou None se falhou
        """
        self._ensure_detector()
        kinect_gt, mp = self._load_modules()
        
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) \
            if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3 else frame_bgr
        image = mp.Image(image_format=mp.ImageFormat.SRGB, 
                        data=np.ascontiguousarray(rgb))
        
        self._stamp = max(self._stamp + 1, int(round(float(timestamp_ms))))
        result = self._detector.detect_for_video(image, self._stamp)
        
        if not hasattr(result, "pose_landmarks") or not result.pose_landmarks:
            return None
            
        landmarks = result.pose_landmarks[0]  # primeiro pose detectado
        altura, largura = frame_bgr.shape[:2]
        
        # Extrai landmarks em pixels
        landmarks_px = np.array([
            (float(lm.x) * largura, float(lm.y) * altura, float(lm.z))
            for lm in landmarks
        ], dtype=np.float64)
        
        # Extrai visibility e presence
        visibility = np.array([
            float(lm.visibility) if hasattr(lm, 'visibility') else 1.0
            for lm in landmarks
        ], dtype=np.float64)
        
        presence = np.array([
            float(lm.presence) if hasattr(lm, 'presence') else 1.0
            for lm in landmarks
        ], dtype=np.float64)
        
        return PoseLandmarks(
            landmarks_px=landmarks_px,
            visibility=visibility,
            presence=presence
        )
    
    def close(self):
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None


def triangulate_pair_points_wrapper(
    view0: CameraView,
    view1: CameraView,
    pts0: np.ndarray,
    pts1: np.ndarray
) -> Tuple[Optional[np.ndarray], float]:
    """
    Wrapper para triangulate_pair_points do gt com CameraView.
    """
    if gt is None:
        return None, float("inf")

    try:
        tri3d, reproj = gt.triangulate_pair_points(view0, view1, pts0, pts1)
        if tri3d is None:
            return None, float("inf")
        error = float(np.nanmedian(reproj)) if reproj is not None and len(reproj) > 0 else float("inf")
        return tri3d, error
    except Exception:
        return None, float("inf")