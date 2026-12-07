"""Par aux0/aux1 offline: triangula TODAS as combinacoes de maos por quadro.

Sem rotulo L/R e sem Kinect: cada combinacao (mao a em aux0, mao c em aux1) e'
triangulada com a calibracao salva; vale se reprojeta <= 20 px (gate do
paradigma). A mao 3D e' atribuida ao lado do corpo pelo x no referencial do
Kinect (dois aglomerados). Resultado = teto de cobertura do par nesta sessao.
"""
import json
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RAIZ = Path(__file__).resolve().parents[2]
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--cal-dir", default=str(RAIZ / "configs/calibracao"),
                 help="pasta com stereo_calibration.npz (aux0) e stereo_calibration_aux1.npz")
_ap.add_argument("--aux0", default="stereo_calibration.npz")
_ap.add_argument("--aux1", default="stereo_calibration_aux1.npz")
_ap.add_argument("--sufixo", default="", help="sufixo dos arquivos de saida")
ARGS = _ap.parse_args()
OUT = RAIZ / "outputs/visao/avaliacao_151734_claude"; CAL = Path(ARGS.cal_dir)
G = RAIZ / "gravacoes"; S = "gravacao_MEMI_S01_s1_20261201_151734"
def cal(f):
    d = np.load(CAL / f); return d["auxiliary_matrix"].reshape(3, 3), d["auxiliary_dist"].ravel(), d["rotation"].reshape(3, 3), d["translation"].ravel()
K0, D0, R0, T0 = cal(ARGS.aux0); K1, D1, R1, T1 = cal(ARGS.aux1)
Rab = R1 @ R0.T; Tab = T1 - Rab @ T0
d = {i: dict(np.load(OUT / f"maos_aux{i}.npz")) for i in (0, 1)}
tf = d[0]["t"]; n = len(tf)
und = lambda K, D, p: cv2.undistortPoints(p.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
P1 = np.hstack([np.eye(3), np.zeros((3, 1))]); P2 = np.hstack([Rab, Tab.reshape(3, 1)])
best_err = np.full(n, np.nan)
hands3d = []    # (quadro, erro, punho_kinect xyz, X21 kinect)
for f in range(n):
    for a in range(d[0]["nmaos"][f]):
        p0 = d[0]["lm"][f, a].astype(float); r0 = und(K0, D0, p0)
        for c in range(d[1]["nmaos"][f]):
            p1 = d[1]["lm"][f, c].astype(float); r1 = und(K1, D1, p1)
            h = cv2.triangulatePoints(P1, P2, r0.T, r1.T); Xa = (h[:3] / h[3]).T
            if not np.all(Xa[:, 2] > 0.2):
                continue
            Xb = (Rab @ Xa.T).T + Tab
            e0 = np.median(np.linalg.norm(cv2.projectPoints(Xa.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K0, D0)[0].reshape(-1, 2) - p0, axis=1))
            e1 = np.median(np.linalg.norm(cv2.projectPoints(Xb.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K1, D1)[0].reshape(-1, 2) - p1, axis=1))
            e = 0.5 * (e0 + e1)
            best_err[f] = np.nanmin([best_err[f], e])
            Xk = (R0.T @ (Xa - T0).T).T
            hands3d.append((f, e, Xk))
fr = np.array([h[0] for h in hands3d]); er = np.array([h[1] for h in hands3d]); Xk = np.array([h[2] for h in hands3d])
ok = er <= 20
# lados: 2 aglomerados no x do punho (referencial do Kinect)
xw = Xk[ok, 0, 0]; thr = np.median(xw)
for _ in range(20):
    thr = 0.5 * (xw[xw < thr].mean() + xw[xw >= thr].mean())
ev = sorted(json.load(open(next(G.glob(f"{S}_*_eventos.json")), encoding="utf-8"))["eventos"], key=lambda e: e["monotonic_s"])
tr, cond = [], None
for e in ev:
    if e["code"] in (811, 812, 813, 814): cond = e
    elif e["code"] == 778 and cond is not None and not cond.get("pratica"):
        tr.append({"ini": e["monotonic_s"], "mao": cond["mao"], "cond": cond["condicao"]})
    elif e["code"] == 779 and tr and "fim" not in tr[-1]: tr[-1]["fim"] = e["monotonic_s"]
tr = pd.DataFrame(tr); tr["n"] = np.arange(1, len(tr) + 1)
mov = pd.read_csv(G / f"{S}_movimento.csv", usecols=["t_mono_s", "KT_src"])
src = mov.KT_src.values[np.clip(np.searchsorted(mov.t_mono_s.values, tf), 0, len(mov) - 1)]
# qual aglomerado e' a mao direita: o que mais se move nos trials de mao direita
lado_x = np.where(Xk[:, 0, 0] < thr, "A", "B")
mexe = {}
for m in ("direita", "esquerda"):
    for g in ("A", "B"):
        sel = ok & (lado_x == g) & np.isin(fr, np.concatenate([np.where((tf >= r.ini) & (tf <= r.fim))[0] for r in tr[tr.mao == m].itertuples()]))
        mexe[(m, g)] = float(np.std(Xk[sel, 0, :], axis=0).sum()) if sel.any() else 0
grupo_dir = "A" if mexe[("direita", "A")] - mexe[("esquerda", "A")] > mexe[("direita", "B")] - mexe[("esquerda", "B")] else "B"
lin = []
for r in tr.itertuples():
    s = np.where((tf >= r.ini) & (tf <= r.fim))[0]
    g = grupo_dir if r.mao == "direita" else ("B" if grupo_dir == "A" else "A")
    tem = np.isin(s, fr[ok & (lado_x == g)])
    lin.append({"n": r.n, "cond": r.cond, "par_online_%": 100 * np.mean(src[s] == 1),
                "par_offline_cue_%": 100 * tem.mean(), "par_offline_qualquer_%": 100 * np.mean(best_err[s] <= 20)})
pt = pd.DataFrame(lin); pt.to_csv(OUT / f"par_offline_por_trial{ARGS.sufixo}.csv", index=False, float_format="%.1f")
me = np.concatenate([np.where((tf >= r.ini) & (tf <= r.fim))[0] for r in tr.itertuples()])
res = {"reproj_melhor_combinacao_px_p25_50_75_90_ME": np.nanpercentile(best_err[me], [25, 50, 75, 90]).round(1).tolist(),
       "frac_ME_com_alguma_mao_<=20px": float(np.mean(best_err[me] <= 20)),
       "frac_ME_com_alguma_mao_<=5px": float(np.mean(best_err[me] <= 5)),
       "media_trials": pt[["par_online_%", "par_offline_cue_%", "par_offline_qualquer_%"]].mean().round(1).to_dict(),
       "por_condicao": pt.groupby("cond")[["par_online_%", "par_offline_cue_%"]].mean().round(1).to_dict("index"),
       "corr_online_offline": round(float(pt["par_online_%"].corr(pt["par_offline_cue_%"])), 2),
       "limiar_x_lados_m": float(thr), "grupo_direita": grupo_dir, "mexe": {f"{k[0]}_{k[1]}": v for k, v in mexe.items()}}
oss = {}
Xok = Xk[ok]
for a, b in [(0, 5), (0, 17), (5, 17), (0, 9)]:
    L = np.linalg.norm(Xok[:, a] - Xok[:, b], axis=1) * 100; med = np.median(L)
    oss[f"{a}-{b}"] = {"mediana_cm": round(float(med), 2), "cv_robusto_%": round(float(1.4826 * np.median(np.abs(L - med)) / med * 100), 1)}
res["ossos_palma_validos"] = oss
(OUT / f"par_offline{ARGS.sufixo}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
fig, ax = plt.subplots(figsize=(6, 4)); ax.hist(best_err[me][np.isfinite(best_err[me])], bins=100, range=(0, 100))
ax.axvline(20, color="r", ls="--", label="gate 20 px"); ax.set_xlabel("reprojecao do par (px), melhor combinacao de maos, ME"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / f"reprojecao_par_offline{ARGS.sufixo}.png", dpi=110)
