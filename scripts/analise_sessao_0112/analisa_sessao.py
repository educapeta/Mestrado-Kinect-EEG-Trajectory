"""Avaliacao independente da sessao teste de 01/12/2026 (Claude).

Le apenas arquivos gravados (movimento, corpo, eventos, timestamps de video,
calibracoes e as deteccoes offline de `detecta_maos_videos.py`) e responde:

1. taxa real do ground truth (loop de tracking vs. camera vs. CSV);
2. cobertura por camera auxiliar e por par vs. posicao da mao no quadro;
3. geometria das cameras (elevacao, angulo de triangulacao);
4. qualidade da calibracao estereo medida NA SESSAO (erro epipolar, rigidez);
5. IMUs: lados gravados, validade, taxa e deriva.

Nao altera o paradigma. Saidas em outputs/visao/avaliacao_151734_claude/.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
SESSAO = "gravacao_MEMI_S01_s1_20261201_151734"
G = RAIZ / "gravacoes"
VID = G / f"{SESSAO}_videos"
CAL = RAIZ / "configs" / "calibracao"
OUT = RAIZ / "outputs" / "visao" / "avaliacao_151734_claude"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1280, 720
MARGEM = 0.10           # fracao da borda considerada "zona de risco"
RAIO_ASSOC_PX = 150.0   # deteccao associada ao punho projetado do Kinect
TRI_PAIR_MAX_ERRO_PX = 20.0   # mesmo gate do paradigma
LIGACOES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
            (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13),
            (13, 17)]

R = {}   # resultados numericos para o relatorio


# ----------------------------------------------------------------- utilidades
def carrega_cal(idx):
    f = CAL / ("stereo_calibration.npz" if idx == 0
               else f"stereo_calibration_aux{idx}.npz")
    d = np.load(f)
    return {"K": d["auxiliary_matrix"].reshape(3, 3),
            "dist": d["auxiliary_dist"].reshape(-1),
            "R": d["rotation"].reshape(3, 3), "T": d["translation"].reshape(3),
            "rms": float(d["rms"].ravel()[0]),
            "per_pose": d["per_pose_rms"].ravel(),
            "aux_rms": float(d["auxiliary_rms"].ravel()[0]),
            "kin_rms": float(d["kinect_rms"].ravel()[0]),
            "nome": str(d["camera_name"].ravel()[0])}


def projeta(cal, X_kin):
    X = np.asarray(X_kin, np.float64).reshape(-1, 3)
    ok = np.isfinite(X).all(1)
    out = np.full((len(X), 2), np.nan)
    if ok.any():
        rvec, _ = cv2.Rodrigues(cal["R"])
        p, _ = cv2.projectPoints(X[ok].reshape(-1, 1, 3), rvec, cal["T"],
                                 cal["K"], cal["dist"])
        out[ok] = p.reshape(-1, 2)
        z = (cal["R"] @ X[ok].T).T + cal["T"]
        out[np.where(ok)[0][z[:, 2] <= 0]] = np.nan
    return out


def raios(cal, px):
    px = np.asarray(px, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(px, cal["K"], cal["dist"]).reshape(-1, 2)


def fases(eventos):
    """Tabela de trials (ME) com condicao, lado e janela."""
    linhas, cond = [], None
    for e in eventos:
        c = e["code"]
        if c in (811, 812, 813, 814):
            cond = e
        elif c == 778 and cond is not None:
            ini = e["monotonic_s"]
            linhas.append({"ini": ini, "cond": cond.get("condicao"),
                           "mao": cond.get("mao"), "objeto": cond.get("objeto"),
                           "bloco": cond.get("bloco"), "trial": cond.get("trial"),
                           "pratica": int(cond.get("pratica", 0) or 0)})
        elif c == 779 and linhas and "fim" not in linhas[-1]:
            linhas[-1]["fim"] = e["monotonic_s"]
        elif c == 796 and linhas:
            linhas[-1]["cancelado"] = 1
    df = pd.DataFrame(linhas)
    df["cancelado"] = df.get("cancelado", 0)
    df["cancelado"] = df["cancelado"].fillna(0).astype(int)
    df = df[df.pratica == 0].reset_index(drop=True)
    df["n"] = np.arange(1, len(df) + 1)
    return df


# ------------------------------------------------------------------- carga
ev = json.load(open(next(G.glob(f"{SESSAO}_*_eventos.json")), encoding="utf-8"))
eventos = sorted(ev["eventos"], key=lambda e: e["monotonic_s"])
mov = pd.read_csv(G / f"{SESSAO}_movimento.csv")
corpo = pd.read_csv(next(G.glob("corpo_S01_s1_20261201_151734.csv")))
ts = {v: pd.read_csv(VID / f"timestamps_{v}.csv") for v in
      ("aux0", "aux1", "kinect_rgb")}
trials = fases(eventos)
t_inicio = mov.t_mono_s.iloc[0]

# =================================================================== 1. TAXAS
tv = ts["aux0"].monotonic_s.values
dtv = np.diff(tv)
R["video_frames"] = len(tv)
R["video_fps"] = (len(tv) - 1) / (tv[-1] - tv[0])
R["video_dt_p5_p50_p95_max_ms"] = np.percentile(dtv, [5, 50, 95, 100]) * 1e3
R["video_lockstep"] = bool(np.allclose(ts["aux0"].monotonic_s,
                                        ts["aux1"].monotonic_s)
                           and np.allclose(ts["aux0"].monotonic_s,
                                           ts["kinect_rgb"].monotonic_s))
tm = mov.t_mono_s.values
R["mov_csv_hz"] = (len(tm) - 1) / (tm[-1] - tm[0])
kt = mov[["KT_x_m", "KT_y_m", "KT_z_m"]].values
mud = np.r_[False, np.any(np.diff(kt, axis=0) != 0, axis=1)] & np.isfinite(kt).all(1)
R["kt_updates_hz"] = mud.sum() / (tm[-1] - tm[0])
R["frac_linhas_repetidas_mov"] = 1 - mud.mean()
wr = corpo["WristRight_x_m"].values
tc = corpo.t_mono_s.values
R["corpo_csv_hz"] = (len(tc) - 1) / (tc[-1] - tc[0])
R["corpo_updates_hz"] = (np.r_[False, np.diff(wr) != 0] & np.isfinite(wr)).sum() / (tc[-1] - tc[0])

# ======================================================== 5. IMUs (sem video)
imu = {}
for lado in ("L", "R"):
    a = mov[[f"IMU_{lado}_acc_x_g", f"IMU_{lado}_acc_y_g", f"IMU_{lado}_acc_z_g"]].values
    fin = np.isfinite(a).all(1)
    val = mov[f"IMU_{lado}_valid"].values.astype(bool)
    ch = np.r_[False, np.any(np.diff(a, axis=0) != 0, axis=1)] & fin
    imu[lado] = {"frac_finito": fin.mean(), "frac_valid": val.mean(),
                 "frac_valid_com_dado": (val & fin).mean(),
                 "updates_hz_quando_valido": (ch & val).sum() / max(1e-9, (val.sum() / R["mov_csv_hz"]))}
    if (val & fin).any():
        iv = np.where(val & fin)[0]
        imu[lado]["primeiro_valido_s"] = tm[iv[0]] - t_inicio
        imu[lado]["ultimo_valido_s"] = tm[iv[-1]] - t_inicio
R["imu"] = imu
cod = {e["code"]: e["monotonic_s"] - t_inicio for e in eventos
       if e["code"] in (500, 501)}
R["imu_eventos_s"] = cod
R["trials_com_imu_R_valido"] = int(sum(
    (mov.IMU_R_valid.values[(tm >= r.ini) & (tm <= r.fim)].mean() > 0.5)
    for r in trials.itertuples()))
# deriva de yaw (lado R) enquanto valido: mediana por minuto nas fases sem ME
val = mov.IMU_R_valid.values.astype(bool)
yaw = mov.IMU_R_yaw_deg.values
roll = mov.IMU_R_roll_deg.values
pitch = mov.IMU_R_pitch_deg.values
# baselines (olhos abertos/fechados, repouso) = mao parada
base = [(e["monotonic_s"], e["code"]) for e in eventos if e["code"] in (276, 277, 784)]
seg = []
for t0b, c in base:
    s = (tm >= t0b + 2) & (tm <= t0b + 58) & val
    if s.sum() > 50:
        tt = tm[s] - tm[s][0]
        sl = np.polyfit(tt, np.unwrap(np.radians(yaw[s])), 1)[0]
        seg.append({"codigo": c, "ini_s": t0b - t_inicio, "n": int(s.sum()),
                    "yaw_deriva_graus_min": float(np.degrees(sl) * 60),
                    "roll_dp": float(np.nanstd(roll[s])),
                    "pitch_dp": float(np.nanstd(pitch[s])),
                    "yaw_ini": float(np.nanmedian(yaw[s][:30])),
                    "yaw_fim": float(np.nanmedian(yaw[s][-30:]))})
R["imu_deriva_baselines"] = seg

fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
ax[0].plot((tm - t_inicio) / 60, mov.IMU_R_valid, lw=.6, label="IMU_R_valid")
ax[0].plot((tm - t_inicio) / 60, np.isfinite(mov.IMU_L_acc_x_g).astype(int) * .9,
           lw=.6, label="IMU_L com dado")
ax[0].set_ylabel("valido"); ax[0].legend(loc="center right", fontsize=8)
ax[1].plot((tm - t_inicio) / 60, yaw, lw=.6, label="yaw R")
ax[1].plot((tm - t_inicio) / 60, roll, lw=.6, label="roll R")
ax[1].plot((tm - t_inicio) / 60, pitch, lw=.6, label="pitch R")
ax[1].set_ylabel("graus"); ax[1].legend(fontsize=8)
for t0b, c in base:
    for a_ in ax:
        a_.axvspan((t0b - t_inicio) / 60, (t0b - t_inicio + 60) / 60, color="0.9")
ax[2].plot((tm - t_inicio) / 60, mov.KT_src, lw=.4)
ax[2].set_ylabel("KT_src"); ax[2].set_xlabel("min desde o inicio")
for r in trials.itertuples():
    ax[2].axvspan((r.ini - t_inicio) / 60, (r.fim - t_inicio) / 60, color="C1", alpha=.15)
fig.suptitle("IMU direito (porta 4210) e fonte do KT ao longo da sessao")
fig.tight_layout(); fig.savefig(OUT / "imu_linha_do_tempo.png", dpi=110); plt.close(fig)

# ================================================== 3/4. calibracao e geometria
cal = {0: carrega_cal(0), 1: carrega_cal(1)}
C = {i: -c["R"].T @ c["T"] for i, c in cal.items()}
R["cal"] = {i: {"nome": c["nome"], "rms_stereo_px": c["rms"],
                "rms_intr_aux_px": c["aux_rms"], "rms_intr_kin_px": c["kin_rms"],
                "per_pose_max_px": float(c["per_pose"].max()),
                "per_pose_mediana_px": float(np.median(c["per_pose"])),
                "dist": c["dist"].round(3).tolist(),
                "centro_kinect_m": C[i].round(3).tolist()}
            for i, c in cal.items()}
R["baseline_aux_m"] = float(np.linalg.norm(C[0] - C[1]))

# relacao aux0 -> aux1 (mesma composicao do paradigma)
R_ab = cal[1]["R"] @ cal[0]["R"].T
T_ab = cal[1]["T"] - R_ab @ cal[0]["T"]
Tx = np.array([[0, -T_ab[2], T_ab[1]], [T_ab[2], 0, -T_ab[0]], [-T_ab[1], T_ab[0], 0]])
E = Tx @ R_ab


# ===================================================== 2/4. deteccoes offline
def carrega_det(v):
    d = np.load(OUT / f"maos_{v}.npz")
    return {k: d[k] for k in d.files}


det = {0: carrega_det("aux0"), 1: carrega_det("aux1")}
tf = det[0]["t"]
assert np.allclose(tf, det[1]["t"])
nf = len(tf)
R["mediapipe_ms_offline"] = {i: float(np.median(det[i]["ms"])) for i in det}

# posicao do Kinect (corpo) no instante de cada quadro (mesmo loop -> mesmo t)
ic = np.clip(np.searchsorted(tc, tf), 0, len(tc) - 1)
punho = {lado: corpo[[f"Wrist{lado}_x_m", f"Wrist{lado}_y_m", f"Wrist{lado}_z_m"]].values[ic]
         for lado in ("Left", "Right")}
trk = {lado: corpo[f"Wrist{lado}_tracked"].values[ic] for lado in ("Left", "Right")}
# rotulo de fase/trial por quadro
quadro_trial = np.full(nf, -1)
for k, r in trials.iterrows():
    quadro_trial[(tf >= r.ini) & (tf <= r.fim)] = k
mao_quadro = np.array([("Right" if trials.mao[k] == "direita" else "Left")
                       if k >= 0 else "" for k in quadro_trial])
# KT_src online no quadro
im = np.clip(np.searchsorted(tm, tf), 0, len(tm) - 1)
src_online = mov.KT_src.values[im]

# associa a deteccao de cada camera ao punho projetado da mao do cue
proj = {}
assoc = {}
dist_assoc = {}
for i in (0, 1):
    lm = det[i]["lm"]
    P = np.full((nf, 2), np.nan)
    for lado in ("Left", "Right"):
        s = mao_quadro == lado
        P[s] = projeta(cal[i], punho[lado][s])
    proj[i] = P
    dpx = np.linalg.norm(lm[:, :, 0, :] - P[:, None, :], axis=2)   # (nf,2)
    dpx[np.isnan(dpx)] = np.inf
    k = np.argmin(dpx, axis=1)
    dmin = dpx[np.arange(nf), k]
    assoc[i] = np.where(dmin <= RAIO_ASSOC_PX, k, -1)
    dist_assoc[i] = np.where(np.isfinite(dmin), dmin, np.nan)

# teste de convencao/validade: distancia projecao Kinect -> deteccao mais proxima
me = quadro_trial >= 0
R["proj_vs_det_mediana_px"] = {i: float(np.nanmedian(dist_assoc[i][me & (det[i]["nmaos"] > 0)]))
                               for i in (0, 1)}

# landmarks da mao do cue por camera
lm_cue = {}
for i in (0, 1):
    L = np.full((nf, 21, 2), np.nan)
    ok = assoc[i] >= 0
    L[ok] = det[i]["lm"][np.where(ok)[0], assoc[i][ok]]
    lm_cue[i] = L

# erro epipolar simetrico (px) e triangulacao do par aux0/aux1
both = me & (assoc[0] >= 0) & (assoc[1] >= 0)
epi = np.full(nf, np.nan)
reproj = np.full(nf, np.nan)
X3 = np.full((nf, 21, 3), np.nan)
P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = np.hstack([R_ab, T_ab.reshape(3, 1)])
f0 = cal[0]["K"][0, 0]; f1 = cal[1]["K"][0, 0]
for q in np.where(both)[0]:
    r0 = raios(cal[0], lm_cue[0][q]); r1 = raios(cal[1], lm_cue[1][q])
    h0 = np.c_[r0, np.ones(21)]; h1 = np.c_[r1, np.ones(21)]
    l1 = h0 @ E.T          # linhas epipolares em aux1 (normalizado)
    l0 = h1 @ E
    d1 = np.abs(np.sum(l1 * h1, 1)) / np.hypot(l1[:, 0], l1[:, 1])
    d0 = np.abs(np.sum(l0 * h0, 1)) / np.hypot(l0[:, 0], l0[:, 1])
    epi[q] = np.median(0.5 * (d0 * f0 + d1 * f1))
    X = cv2.triangulatePoints(P1, P2, r0.T.astype(np.float64), r1.T.astype(np.float64))
    Xa = (X[:3] / X[3]).T
    Xb = (R_ab @ Xa.T).T + T_ab
    rv0, _ = cv2.projectPoints(Xa.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal[0]["K"], cal[0]["dist"])
    rv1, _ = cv2.projectPoints(Xb.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal[1]["K"], cal[1]["dist"])
    e0 = np.median(np.linalg.norm(rv0.reshape(-1, 2) - lm_cue[0][q], axis=1))
    e1 = np.median(np.linalg.norm(rv1.reshape(-1, 2) - lm_cue[1][q], axis=1))
    reproj[q] = 0.5 * (e0 + e1)
    X3[q] = (cal[0]["R"].T @ (Xa - cal[0]["T"]).T).T     # referencial do Kinect

R["epipolar_px"] = np.nanpercentile(epi, [25, 50, 75, 90]).tolist()
R["reproj_par_px"] = np.nanpercentile(reproj, [25, 50, 75, 90]).tolist()
R["frac_par_passaria_gate20"] = float(np.nanmean(reproj[both] <= TRI_PAIR_MAX_ERRO_PX))

# rigidez: comprimento dos ossos da palma (5-9, 9-13, 13-17, 0-5, 0-17) entre quadros
bons = both & (reproj <= TRI_PAIR_MAX_ERRO_PX)
ossos = {}
for a, b in [(0, 5), (0, 17), (5, 9), (9, 13), (13, 17), (0, 9)]:
    Lb = np.linalg.norm(X3[bons, a] - X3[bons, b], axis=1)
    ossos[f"{a}-{b}"] = {"mediana_cm": float(np.nanmedian(Lb) * 100),
                         "cv_robusto_%": float(1.4826 * np.nanmedian(np.abs(Lb - np.nanmedian(Lb)))
                                               / np.nanmedian(Lb) * 100)}
R["ossos"] = ossos
# punho triangulado vs punho do esqueleto Kinect (cm)
pk = np.where((mao_quadro == "Right")[:, None], punho["Right"], punho["Left"])
dk = np.linalg.norm(X3[:, 0] - pk, axis=1)
R["punho_par_vs_kinect_cm"] = (np.nanpercentile(dk[bons], [25, 50, 75]) * 100).tolist()
# 0,5 m de profundidade
R["n_quadros_me"] = int(me.sum())

# ---------------------------------------------- cobertura por camera e posicao
def zona(P):
    """0 = centro; 1 = margem (<10% da borda); 2 = fora do quadro; -1 = sem proj."""
    z = np.full(len(P), -1)
    ok = np.isfinite(P).all(1)
    x = P[:, 0] / W; y = P[:, 1] / H
    fora = ok & ((x < 0) | (x > 1) | (y < 0) | (y > 1))
    marg = ok & ~fora & ((x < MARGEM) | (x > 1 - MARGEM) | (y < MARGEM) | (y > 1 - MARGEM))
    z[ok] = 0; z[marg] = 1; z[fora] = 2
    return z


zonas = {i: zona(proj[i]) for i in (0, 1)}
cob = []
for i in (0, 1):
    for zz, nome in [(0, "centro"), (1, "margem<10%"), (2, "fora"), (-1, "sem_proj")]:
        s = me & (zonas[i] == zz)
        cob.append({"camera": f"aux{i}", "zona": nome, "frac_quadros": s.sum() / me.sum(),
                    "deteccao_mao_cue": float(np.mean(assoc[i][s] >= 0)) if s.any() else np.nan})
R["cobertura_zona"] = cob
# borda mais proxima quando a projecao esta' na margem/fora
for i in (0, 1):
    s = me & (zonas[i] >= 1)
    x = proj[i][s, 0] / W; y = proj[i][s, 1] / H
    lado = np.array(["esq", "dir", "topo", "base"])[np.argmin(np.c_[x, 1 - x, y, 1 - y], axis=1)]
    R[f"borda_aux{i}"] = pd.Series(lado).value_counts(normalize=True).round(3).to_dict()

# por trial
linhas = []
for k, r in trials.iterrows():
    s = quadro_trial == k
    if not s.any():
        continue
    li = {"n": r.n, "bloco": r.bloco, "cond": r.cond, "mao": r.mao,
          "quadros": int(s.sum()), "par_online_%": 100 * np.mean(src_online[s] == 1)}
    for i in (0, 1):
        li[f"det_aux{i}_%"] = 100 * np.mean(assoc[i][s] >= 0)
        li[f"centro_aux{i}_%"] = 100 * np.mean(zonas[i][s] == 0)
        li[f"y_aux{i}"] = float(np.nanmedian(proj[i][s, 1] / H))
        li[f"x_aux{i}"] = float(np.nanmedian(proj[i][s, 0] / W))
        li[f"fora_ou_margem_aux{i}_%"] = 100 * np.mean(zonas[i][s] >= 1)
    li["par_offline_%"] = 100 * np.mean(both[s])
    li["par_offline_gate_%"] = 100 * np.mean(both[s] & (reproj[s] <= TRI_PAIR_MAX_ERRO_PX))
    li["epipolar_px"] = float(np.nanmedian(epi[s])) if both[s].any() else np.nan
    linhas.append(li)
pt = pd.DataFrame(linhas)
pt.to_csv(OUT / "trials_cobertura.csv", index=False, float_format="%.2f")
R["por_condicao"] = pt.groupby("cond")[["par_online_%", "par_offline_%", "par_offline_gate_%",
                                        "det_aux0_%", "det_aux1_%", "centro_aux0_%",
                                        "centro_aux1_%"]].mean().round(1)
R["corr"] = {
    "par_online~par_offline": float(pt["par_online_%"].corr(pt["par_offline_%"])),
    "par_online~centro_aux0": float(pt["par_online_%"].corr(pt["centro_aux0_%"])),
    "par_online~centro_aux1": float(pt["par_online_%"].corr(pt["centro_aux1_%"])),
    "det_aux1~y_aux1": float(pt["det_aux1_%"].corr(pt["y_aux1"])),
    "det_aux0~x_aux0": float(pt["det_aux0_%"].corr(pt["x_aux0"])),
}
R["medias_trial"] = pt[["par_online_%", "par_offline_%", "par_offline_gate_%", "det_aux0_%",
                        "det_aux1_%", "centro_aux0_%", "centro_aux1_%"]].mean().round(1).to_dict()
# perdas: quadros centrais sem deteccao (oclusao/pose) vs fora/margem
for i in (0, 1):
    s = me & (assoc[i] < 0)
    R[f"perdas_aux{i}"] = {
        "frac_perdida": float(s.sum() / me.sum()),
        "das_perdas_centro_%": float(100 * np.mean(zonas[i][s] == 0)),
        "das_perdas_margem_%": float(100 * np.mean(zonas[i][s] == 1)),
        "das_perdas_fora_%": float(100 * np.mean(zonas[i][s] == 2)),
        "das_perdas_sem_proj_%": float(100 * np.mean(zonas[i][s] == -1)),
        "das_perdas_com_alguma_mao_longe_%": float(100 * np.mean(det[i]["nmaos"][s] > 0)),
    }
# trials 24 e 36 citados pelo DSH
R["trial_24_36"] = pt[pt.n.isin([24, 36])].round(1).to_dict("records")

# ------------------------------------------------------------------ figuras
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for i, axx in zip((0, 1), axs):
    s = me & np.isfinite(proj[i]).all(1)
    ok = s & (assoc[i] >= 0); no = s & (assoc[i] < 0)
    axx.scatter(proj[i][no, 0], proj[i][no, 1], s=2, c="C3", alpha=.25, label="sem deteccao")
    axx.scatter(proj[i][ok, 0], proj[i][ok, 1], s=2, c="C2", alpha=.25, label="detectada")
    axx.add_patch(plt.Rectangle((0, 0), W, H, fill=False, lw=1.5))
    axx.add_patch(plt.Rectangle((W * MARGEM, H * MARGEM), W * (1 - 2 * MARGEM),
                                H * (1 - 2 * MARGEM), fill=False, ls="--", lw=.8))
    axx.set_xlim(-300, W + 300); axx.set_ylim(H + 300, -300); axx.set_aspect("equal")
    axx.set_title(f"aux{i} ({cal[i]['nome']}): punho do cue projetado, ME")
    axx.legend(markerscale=4, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "punho_no_quadro_aux.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(pt.n, pt["par_online_%"], "o-", ms=3, label="par online (KT_src=1)")
ax.plot(pt.n, pt["par_offline_%"], "s-", ms=3, label="par offline (as 2 vistas detectam a mao do cue)")
ax.plot(pt.n, pt["det_aux0_%"], ":", label="aux0 detecta")
ax.plot(pt.n, pt["det_aux1_%"], ":", label="aux1 detecta")
ax.set_xlabel("trial"); ax.set_ylabel("% dos quadros da ME"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "cobertura_por_trial.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(epi[np.isfinite(epi)], bins=80, range=(0, 80))
ax.axvline(np.nanmedian(epi), color="k", ls="--")
ax.set_xlabel("erro epipolar simetrico mediano por quadro (px)")
ax.set_title("Calibracao aux0<->aux1 medida na sessao")
fig.tight_layout(); fig.savefig(OUT / "erro_epipolar.png", dpi=110); plt.close(fig)


# ------------------------------------------------------------------ salvar
def conv(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.reset_index().to_dict("records")
    return str(o)


(OUT / "resultados.json").write_text(json.dumps(R, default=conv, indent=1,
                                                ensure_ascii=False), encoding="utf-8")
print(json.dumps(R, default=conv, indent=1, ensure_ascii=False))
