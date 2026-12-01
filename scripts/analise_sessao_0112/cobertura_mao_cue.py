"""Cobertura da mao do cue por camera auxiliar, sem depender do rotulo L/R.

Por trial e por vista: a mao parada (nao-cue) forma um aglomerado fixo; a mao
do cue e' a deteccao longe dele (ou a mais longe quando ha 2 maos). Mede se a
mao do cue foi vista, onde no quadro (distancia da borda) e compara com o par
online (KT_src=1). Tambem mede a coerencia do rotulo do MediaPipe.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RAIZ = Path(__file__).resolve().parents[2]
G = RAIZ / "gravacoes"; S = "gravacao_MEMI_S01_s1_20261201_151734"
OUT = RAIZ / "outputs/visao/avaliacao_151734_claude"
W, H = 1280, 720
ev = sorted(json.load(open(next(G.glob(f"{S}_*_eventos.json")), encoding="utf-8"))["eventos"], key=lambda e: e["monotonic_s"])
mov = pd.read_csv(G / f"{S}_movimento.csv", usecols=["t_mono_s", "KT_src", "PALM_valid"])
d = {i: dict(np.load(OUT / f"maos_aux{i}.npz")) for i in (0, 1)}
tf = d[0]["t"]
# trials
tr, cond = [], None
for e in ev:
    if e["code"] in (811, 812, 813, 814): cond = e
    elif e["code"] == 778 and cond is not None and not cond.get("pratica"):
        tr.append({"ini": e["monotonic_s"], "cond": cond["condicao"], "mao": cond["mao"], "bloco": cond.get("bloco")})
    elif e["code"] == 779 and tr and "fim" not in tr[-1]: tr[-1]["fim"] = e["monotonic_s"]
tr = pd.DataFrame(tr); tr["n"] = np.arange(1, len(tr) + 1)
im = np.clip(np.searchsorted(mov.t_mono_s.values, tf), 0, len(mov) - 1)
src = mov.KT_src.values[im]; palm = mov.PALM_valid.values[im]
lin, todos = [], {0: [], 1: []}
cue_k = {i: np.full(len(tf), -1) for i in (0, 1)}
for _, r in tr.iterrows():
    s = np.where((tf >= r.ini) & (tf <= r.fim))[0]
    li = {"n": r.n, "bloco": r.bloco, "cond": r.cond, "mao": r.mao, "quadros": len(s),
          "par_online_%": 100 * np.mean(src[s] == 1), "palm_valid_%": 100 * np.mean(palm[s] == 1)}
    vis = {}
    for i in (0, 1):
        lm = d[i]["lm"][s, :, 0, :]; nm = d[i]["nmaos"][s]
        pts = lm.reshape(-1, 2); pts = pts[np.isfinite(pts).all(1)]
        # centro do aglomerado parado: ponto com mais vizinhos < 40 px
        if len(pts):
            dd = np.linalg.norm(pts[:, None] - pts[None], axis=2)
            c = pts[np.argmax((dd < 40).sum(1))]
        else:
            c = np.array([np.nan, np.nan])
        dist = np.linalg.norm(lm - c, axis=2)               # (q,2)
        dist[~np.isfinite(dist)] = -1
        k = np.argmax(dist, axis=1)
        dmax = dist[np.arange(len(s)), k]
        cue_vis = dmax > 60
        cue_px = np.where(cue_vis[:, None], lm[np.arange(len(s)), k], np.nan)
        x = cue_px[:, 0] / W; y = cue_px[:, 1] / H
        borda = np.fmin.reduce([x, 1 - x, y, 1 - y])
        vis[i] = cue_vis
        cue_k[i][s[cue_vis]] = k[cue_vis]
        todos[i].append(cue_px)
        li[f"cue_vis_aux{i}_%"] = 100 * cue_vis.mean()
        li[f"2maos_aux{i}_%"] = 100 * np.mean(nm == 2)
        li[f"borda_min_aux{i}"] = float(np.nanmin(borda)) if np.isfinite(borda).any() else np.nan
        li[f"y_med_aux{i}"] = float(np.nanmedian(y)); li[f"x_med_aux{i}"] = float(np.nanmedian(x))
        li[f"perto_borda_aux{i}_%"] = 100 * np.mean(borda[cue_vis] < 0.10) if cue_vis.any() else np.nan
        lab = d[i]["lado"][s][np.arange(len(s)), k][cue_vis]
        esperado = 1 if r.mao == "direita" else 2
        li[f"rotulo_coerente_aux{i}_%"] = 100 * np.mean(lab == esperado) if len(lab) else np.nan
    li["cue_vis_ambas_%"] = 100 * np.mean(vis[0] & vis[1])
    lin.append(li)
pt = pd.DataFrame(lin)
np.savez(OUT / "cue_indices.npz", k0=cue_k[0], k1=cue_k[1])
pt.to_csv(OUT / "trials_cobertura_cue.csv", index=False, float_format="%.1f")
cols = ["par_online_%", "cue_vis_aux0_%", "cue_vis_aux1_%", "cue_vis_ambas_%", "2maos_aux0_%", "2maos_aux1_%",
        "perto_borda_aux0_%", "perto_borda_aux1_%", "rotulo_coerente_aux0_%", "rotulo_coerente_aux1_%"]
res = {"media": pt[cols].mean().round(1).to_dict(),
       "por_condicao": pt.groupby("cond")[cols].mean().round(1).to_dict("index"),
       "corr_par_online": {c: round(float(pt["par_online_%"].corr(pt[c])), 2) for c in cols[1:]},
       "trials_par<20": pt[pt["par_online_%"] < 20][cols].mean().round(1).to_dict(),
       "trials_par>=80": pt[pt["par_online_%"] >= 80][cols].mean().round(1).to_dict(),
       "n_par<20": int((pt["par_online_%"] < 20).sum()),
       "trial_24_36": pt[pt.n.isin([24, 36])].round(1).to_dict("records")}
(OUT / "cobertura_cue.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for i, ax in zip((0, 1), axs):
    P = np.vstack(todos[i]); ax.scatter(P[:, 0], P[:, 1], s=1, alpha=.2)
    ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False)); ax.add_patch(plt.Rectangle((W*.1, H*.1), W*.8, H*.8, fill=False, ls="--"))
    ax.set_xlim(-20, W + 20); ax.set_ylim(H + 20, -20); ax.set_aspect("equal"); ax.set_title(f"aux{i}: punho da mao do cue na ME (deteccao offline)")
fig.tight_layout(); fig.savefig(OUT / "punho_cue_no_quadro.png", dpi=110)
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(pt.n, pt["par_online_%"], "o-", ms=3, label="par online (KT_src=1)")
ax.plot(pt.n, pt["cue_vis_ambas_%"], "s-", ms=3, label="mao do cue visivel nas 2 auxiliares (offline)")
ax.set_xlabel("trial"); ax.set_ylabel("% dos quadros da ME"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "par_online_vs_visibilidade.png", dpi=110)
