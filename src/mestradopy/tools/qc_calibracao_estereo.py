# -*- coding: utf-8 -*-
"""QC da calibracao estereo com MAOS REAIS (Kinect RGB + aux0 + aux1), offline.

Para rodar LOGO DEPOIS de recalibrar as cameras e ANTES da sessao: grava-se
~60 s com as maos passeando pelo workspace (alcance das garrafas/bola, as duas
maos, algumas pegadas), e este script diz se a calibracao serve.

    # 1) gravar o clipe de QC (3 vistas a 30 fps)
    .\\.venv\\Scripts\\python.exe src\\mestradopy\\tools\\teste_aquisicao_raw.py --segundos 60 --nome qc_calib_<data>
    # 2) rodar o QC
    .\\.venv\\Scripts\\python.exe src\\mestradopy\\tools\\qc_calibracao_estereo.py F:\\mestradopy_videos\\qc_calib_<data>

O que mede (sem rotulo L/R do MediaPipe -- todas as combinacoes de maos entre
as vistas sao testadas e fica a de menor erro, que e' a mesma mao fisica):
  - por PAR (aux0+aux1, kinect+aux0, kinect+aux1) e nas 3 VISTAS: erro de
    reprojecao mediano por quadro (px) e fracao de quadros <= limiar;
  - tamanho da palma triangulada (punho->base do indicador 0-5, punho->base
    do minimo 0-17, 5-17, punho->centro 0-9): uma calibracao torta encolhe/
    estica a mao (sessao 151734: 3,6 cm no 0-5, real ~9 cm);
  - cobertura: fracao de quadros com a mao em >= 2 vistas.

Criterio (spec 01/12/2026): APROVADO quando a mediana da reprojecao <= 4 px
em >= 80% dos quadros com mao em pelo menos um par, e a palma 0-5 entre 7 e
11 cm (CV robusto < 15%). Saida: qc_calibracao.json + histograma PNG na
pasta da sessao (ou --saida).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[3]
MODELO = RAIZ / "assets" / "models" / "hand_landmarker.task"
CAL_PADRAO = RAIZ / "configs" / "calibracao"

LIMIAR_PX = 4.0
FRACAO_MIN = 0.80
PALMA_05_CM = (7.0, 11.0)
CV_MAX = 15.0


# --------------------------------------------------------------- calibracao
def carrega_calibracao(cal_dir, aux0="stereo_calibration.npz",
                       aux1="stereo_calibration_aux1.npz"):
    """Camera -> (K, dist, R, T) no referencial do Kinect RGB (X_cam = R X_k + T)."""
    cams = {}
    for nome, arq in (("aux0", aux0), ("aux1", aux1)):
        caminho = Path(cal_dir) / arq
        if not caminho.exists():
            continue
        d = np.load(caminho)
        cams[nome] = (d["auxiliary_matrix"].reshape(3, 3).astype(float),
                      d["auxiliary_dist"].ravel().astype(float),
                      d["rotation"].reshape(3, 3).astype(float),
                      d["translation"].reshape(3).astype(float))
        if "kinect" not in cams:
            cams["kinect"] = (d["kinect_matrix"].reshape(3, 3).astype(float),
                              d["kinect_dist"].ravel().astype(float),
                              np.eye(3), np.zeros(3))
            cams["_tamanho_kinect"] = [int(v) for v in d["kinect_size"]]
        cams[f"_info_{nome}"] = {
            "arquivo": str(caminho),
            "data": time.strftime("%Y-%m-%d %H:%M",
                                  time.localtime(caminho.stat().st_mtime)),
            "rms": float(d["rms"]) if "rms" in d.files else None,
            "tamanho_aux": ([int(v) for v in d["auxiliary_size"]]
                            if "auxiliary_size" in d.files else None)}
    return cams


# --------------------------------------------------------------- videos
def vistas_da_sessao(pasta):
    """{vista: (video, csv)} a partir do meta.json (raw novo ou legado)."""
    pasta = Path(pasta)
    meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
    vistas = {}
    for cam in meta.get("cameras", []):
        vistas[f"aux{int(cam['index'])}"] = (pasta / cam["video"],
                                             pasta / cam["timestamps"])
    if meta.get("kinect"):
        vistas["kinect"] = (pasta / meta["kinect"]["video"],
                            pasta / meta["kinect"]["timestamps"])
    return vistas, meta


def le_tempos(csv_path):
    import csv as _csv
    with open(csv_path, encoding="utf-8") as fh:
        return np.array([float(r["monotonic_s"]) for r in _csv.DictReader(fh)])


def detecta(video, passo, conf, max_quadros=None):
    """MediaPipe (IMAGE) a cada `passo` quadros: {indice: [21x2 px, ...]}."""
    import mediapipe as mp
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELO)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=conf, min_hand_presence_confidence=conf)
    det = mp.tasks.vision.HandLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(str(video))
    saida, i = {}, 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % passo == 0:
            ok, q = cap.retrieve()
            if ok:
                h, w = q.shape[:2]
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=cv2.cvtColor(q, cv2.COLOR_BGR2RGB)))
                maos = [np.array([(p.x * w, p.y * h) for p in m], float)
                        for m in (res.hand_landmarks or [])[:2]]
                if maos:
                    saida[i] = maos
        i += 1
        if max_quadros and i >= max_quadros:
            break
    cap.release()
    det.close()
    return saida, i


# --------------------------------------------------------------- geometria
def triangula(cams, obs):
    """DLT linear de 21 pontos com N vistas. obs = {vista: 21x2 px}."""
    linhas_por_ponto = [[] for _ in range(21)]
    for v, px in obs.items():
        K, D, R, T = cams[v]
        n = cv2.undistortPoints(px.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        P = np.hstack([R, T.reshape(3, 1)])
        for j in range(21):
            x, y = n[j]
            linhas_por_ponto[j].append(x * P[2] - P[0])
            linhas_por_ponto[j].append(y * P[2] - P[1])
    X = np.zeros((21, 3))
    for j in range(21):
        A = np.asarray(linhas_por_ponto[j])
        _, _, vt = np.linalg.svd(A)
        X[j] = vt[-1, :3] / vt[-1, 3]
    return X


def reprojecao(cams, X, obs):
    erros = {}
    for v, px in obs.items():
        K, D, R, T = cams[v]
        Xc = (R @ X.T).T + T
        if not np.all(Xc[:, 2] > 0.1):
            return None
        rv, _ = cv2.Rodrigues(R)
        p, _ = cv2.projectPoints(X.reshape(-1, 1, 3), rv, T, K, D)
        erros[v] = float(np.median(np.linalg.norm(p.reshape(-1, 2) - px, axis=1)))
    return erros


def melhor_combinacao(cams, maos_por_vista):
    """Testa todas as combinacoes de maos entre as vistas; menor erro medio."""
    vistas = list(maos_por_vista)
    melhor = None
    for escolha in itertools.product(*[range(len(maos_por_vista[v]))
                                       for v in vistas]):
        obs = {v: maos_por_vista[v][k] for v, k in zip(vistas, escolha)}
        X = triangula(cams, obs)
        e = reprojecao(cams, X, obs)
        if e is None:
            continue
        media = float(np.mean(list(e.values())))
        if melhor is None or media < melhor[0]:
            melhor = (media, e, X)
    return melhor


def ossos(X):
    d = lambda a, b: float(np.linalg.norm(X[a] - X[b]) * 100.0)  # noqa: E731
    return {"0-5": d(0, 5), "0-17": d(0, 17), "5-17": d(5, 17), "0-9": d(0, 9)}


def resumo_ossos(lista):
    out = {}
    for chave in ("0-5", "0-17", "5-17", "0-9"):
        v = np.array([o[chave] for o in lista])
        if len(v) == 0:
            continue
        med = float(np.median(v))
        cv = float(1.4826 * np.median(np.abs(v - med)) / med * 100) if med else np.nan
        out[chave] = {"mediana_cm": round(med, 2), "cv_robusto_pct": round(cv, 1)}
    return out


# --------------------------------------------------------------- principal
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("sessao", help="pasta com meta.json + videos + timestamps")
    ap.add_argument("--cal-dir", default=str(CAL_PADRAO))
    ap.add_argument("--aux0", default="stereo_calibration.npz")
    ap.add_argument("--aux1", default="stereo_calibration_aux1.npz")
    ap.add_argument("--passo", type=int, default=3,
                    help="processa 1 a cada N quadros da referencia (padrao 3)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--tolerancia-ms", type=float, default=20.0,
                    help="pareamento de quadros entre vistas por timestamp")
    ap.add_argument("--max-quadros", type=int, default=0)
    ap.add_argument("--limiar-px", type=float, default=LIMIAR_PX)
    ap.add_argument("--saida", default="")
    args = ap.parse_args(argv)

    pasta = Path(args.sessao)
    cams = carrega_calibracao(args.cal_dir, args.aux0, args.aux1)
    vistas, meta = vistas_da_sessao(pasta)
    vistas = {v: c for v, c in vistas.items() if v in cams}
    if len(vistas) < 2:
        print(f"[qc] precisa de >= 2 vistas calibradas; achei {list(vistas)}")
        return 2
    print(f"[qc] vistas {list(vistas)} | calibracao {args.cal_dir}", flush=True)
    for v in ("aux0", "aux1"):
        info = cams.get(f"_info_{v}")
        if info:
            print(f"[qc]   {v}: {info['arquivo']} ({info['data']}, rms "
                  f"{info['rms']})", flush=True)

    # deteccao: a referencia (aux0 ou a 1a) com passo; as outras em TODOS os
    # quadros proximos -- simples: detecta todas com o mesmo passo de tempo.
    tempos = {v: le_tempos(c) for v, (_vid, c) in vistas.items()}
    deteccoes = {}
    for v, (vid, _c) in vistas.items():
        t0 = time.perf_counter()
        passo = max(1, args.passo if v != "kinect" else args.passo)
        deteccoes[v], n = detecta(vid, 1 if v != list(vistas)[0] else passo,
                                  args.conf, args.max_quadros or None)
        print(f"[qc] {v}: mao em {len(deteccoes[v])} quadros "
              f"(de {n}) em {time.perf_counter() - t0:.0f} s", flush=True)

    ref = list(vistas)[0]
    tol = args.tolerancia_ms / 1000.0
    pares = {"+".join(p): [] for p in itertools.combinations(sorted(vistas), 2)}
    if len(vistas) >= 3:
        pares["3vistas"] = []
    quadros_ref = sorted(i for i in range(0, len(tempos[ref]), args.passo))
    com_mao_2 = 0
    ossos_validos = []
    for i in quadros_ref:
        t = tempos[ref][i]
        maos = {}
        if i in deteccoes[ref]:
            maos[ref] = deteccoes[ref][i]
        for v in vistas:
            if v == ref:
                continue
            j = int(np.argmin(np.abs(tempos[v] - t)))
            if abs(tempos[v][j] - t) <= tol and j in deteccoes[v]:
                maos[v] = deteccoes[v][j]
        if len(maos) < 2:
            continue
        com_mao_2 += 1
        for chave in pares:
            sub = (list(maos) if chave == "3vistas"
                   else chave.split("+"))
            if chave == "3vistas" and len(maos) < 3:
                continue
            if not all(v in maos for v in sub):
                continue
            r = melhor_combinacao(cams, {v: maos[v] for v in sub})
            if r is None:
                continue
            pares[chave].append(r[0])
            if r[0] <= args.limiar_px:
                ossos_validos.append(ossos(r[2]))

    resultado = {"sessao": str(pasta), "calibracao": {
        k: v for k, v in cams.items() if k.startswith("_info")},
        "limiar_px": args.limiar_px, "quadros_avaliados": len(quadros_ref),
        "quadros_com_mao_em_2_vistas": com_mao_2, "pares": {}}
    aprovado_par = False
    for chave, erros in pares.items():
        e = np.asarray(erros)
        if len(e) == 0:
            resultado["pares"][chave] = {"quadros": 0}
            continue
        frac = float(np.mean(e <= args.limiar_px))
        resultado["pares"][chave] = {
            "quadros": int(len(e)),
            "reproj_px_p25_50_75_90": np.percentile(e, [25, 50, 75, 90]).round(2).tolist(),
            "fracao_ate_limiar": round(frac, 3)}
        if frac >= FRACAO_MIN:
            aprovado_par = True
    resultado["palma"] = resumo_ossos(ossos_validos)
    p05 = resultado["palma"].get("0-5", {})
    palma_ok = (bool(p05) and PALMA_05_CM[0] <= p05["mediana_cm"] <= PALMA_05_CM[1]
                and p05["cv_robusto_pct"] < CV_MAX)
    resultado["criterios"] = {
        "algum_par_com_>=80%_ate_limiar": aprovado_par,
        "palma_0-5_plausivel": palma_ok,
        "par_principal_aux0+aux1": resultado["pares"].get("aux0+aux1", {})}
    resultado["veredito"] = ("APROVADO" if (aprovado_par and palma_ok)
                             else "REPROVADO")
    saida = Path(args.saida) if args.saida else pasta
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "qc_calibracao.json").write_text(
        json.dumps(resultado, indent=1, ensure_ascii=False), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for chave, erros in pares.items():
            if erros:
                ax.hist(np.clip(erros, 0, 40), bins=80, range=(0, 40),
                        histtype="step", label=f"{chave} (n={len(erros)})")
        ax.axvline(args.limiar_px, color="r", ls="--",
                   label=f"limiar {args.limiar_px:g} px")
        ax.set_xlabel("reprojecao mediana por quadro (px)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(saida / "qc_calibracao_reprojecao.png", dpi=110)
    except Exception as exc:                           # noqa: BLE001
        print(f"[qc] (sem grafico: {exc})")

    print("\n=== QC DA CALIBRACAO ===")
    for chave, r in resultado["pares"].items():
        if r.get("quadros"):
            print(f"{chave:16s} n={r['quadros']:5d}  reproj p50={r['reproj_px_p25_50_75_90'][1]:6.2f} px  "
                  f"p90={r['reproj_px_p25_50_75_90'][3]:6.2f}  <= {args.limiar_px:g} px: "
                  f"{r['fracao_ate_limiar'] * 100:5.1f}%")
        else:
            print(f"{chave:16s} sem quadros com a mao nas vistas")
    for chave, r in resultado["palma"].items():
        print(f"palma {chave:5s} {r['mediana_cm']:5.2f} cm (CV {r['cv_robusto_pct']}%)")
    print(f"VEREDITO: {resultado['veredito']}  -> {saida / 'qc_calibracao.json'}")
    return 0 if resultado["veredito"] == "APROVADO" else 1


if __name__ == "__main__":
    sys.exit(main())
