"""Re-estima a geometria aux0<->aux1 com as maos da propria sessao.

Se a calibracao salva (19/11) ainda valesse, o erro epipolar das maos casadas
seria ~ruido do MediaPipe (2-5 px). Aqui medimos esse erro e re-estimamos a
matriz essencial com RANSAC nos landmarks da palma (0,5,9,13,17): se a pose
re-estimada fecha em poucos px e difere da salva, as cameras se moveram.
"""
import json
from pathlib import Path
import cv2, numpy as np
RAIZ = Path(__file__).resolve().parents[2]
OUT = RAIZ / "outputs/visao/avaliacao_151734_claude"
CAL = RAIZ / "configs/calibracao"
W = 1280
PALMA = [0, 5, 9, 13, 17]
def cal(f):
    d = np.load(CAL / f); return d["auxiliary_matrix"].reshape(3, 3), d["auxiliary_dist"].ravel(), d["rotation"].reshape(3, 3), d["translation"].ravel()
K0, D0, R0, T0 = cal("stereo_calibration.npz"); K1, D1, R1, T1 = cal("stereo_calibration_aux1.npz")
Rab = R1 @ R0.T; Tab = T1 - Rab @ T0
def skew(t): return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
def epi_px(E, r0, r1, f=(K0[0, 0] + K1[0, 0]) / 2):
    h0 = np.c_[r0, np.ones(len(r0))]; h1 = np.c_[r1, np.ones(len(r1))]
    l1 = h0 @ E.T; l0 = h1 @ E
    a = np.abs((l1 * h1).sum(1)) / np.hypot(l1[:, 0], l1[:, 1]); b = np.abs((l0 * h0).sum(1)) / np.hypot(l0[:, 0], l0[:, 1])
    return 0.5 * (a + b) * f
d0 = dict(np.load(OUT / "maos_aux0.npz")); d1 = dict(np.load(OUT / "maos_aux1.npz"))
E_cal = skew(Tab / np.linalg.norm(Tab)) @ Rab
q = np.where((d0["nmaos"] > 0) & (d1["nmaos"] > 0))[0]
und = lambda K, D, p: cv2.undistortPoints(p.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
# casa as maos pelo menor erro epipolar com a calibracao salva (mais permissivo possivel)
pares, erros = [], []
for k in q:
    best = (np.inf, None)
    for a in range(d0["nmaos"][k]):
        r0 = und(K0, D0, d0["lm"][k, a][PALMA])
        for c in range(d1["nmaos"][k]):
            r1 = und(K1, D1, d1["lm"][k, c][PALMA])
            e = np.median(epi_px(E_cal, r0, r1))
            if e < best[0]: best = (e, (r0, r1))
    erros.append(best[0]); pares.append(best[1])
erros = np.array(erros)
res = {"quadros_com_mao_nas_2": int(len(q)),
       "epipolar_calib_salva_px_p25_50_75_90": np.percentile(erros, [25, 50, 75, 90]).round(1).tolist(),
       "frac_epipolar_<5px": float(np.mean(erros < 5)), "frac_<10px": float(np.mean(erros < 10)),
       "frac_<20px": float(np.mean(erros < 20))}
# re-estimacao: usa os casamentos com erro < 60 px (evita mao trocada grosseira)
sel = [p for p, e in zip(pares, erros) if e < 60]
r0 = np.vstack([p[0] for p in sel]); r1 = np.vstack([p[1] for p in sel])
E, mask = cv2.findEssentialMat(r0, r1, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=3.0 / K0[0, 0])
_, Rn, tn, _ = cv2.recoverPose(E, r0, r1, np.eye(3), mask=mask)
en = epi_px(skew(tn.ravel()) @ Rn, r0, r1); ec = epi_px(E_cal, r0, r1)
ang = np.degrees(np.arccos(np.clip((np.trace(Rn @ Rab.T) - 1) / 2, -1, 1)))
angt = np.degrees(np.arccos(np.clip(abs(np.dot(tn.ravel(), Tab / np.linalg.norm(Tab))), -1, 1)))
res.update({"n_pontos": int(len(r0)), "inliers_ransac": float(mask.mean()),
            "epipolar_pose_reestimada_px_mediana": float(np.median(en)),
            "epipolar_pose_salva_px_mediana_mesmos_pontos": float(np.median(ec)),
            "diferenca_rotacao_graus": float(ang), "diferenca_direcao_baseline_graus": float(angt)})
(OUT / "autocalibracao_par.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
