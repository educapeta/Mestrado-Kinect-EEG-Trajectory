# -*- coding: utf-8 -*-
"""Recorta o video de DEMONSTRACAO das instrucoes a partir de uma sessao raw.

Pedido do piloto de 02/12/2026: em vez de texto, mostrar ~10 s de alguem
fazendo o trial. Este script junta a EXECUCAO (marcador 778 -> 779) de 2 trials
de condicoes diferentes, numa vista (padrao: Kinect RGB), com o nome da
condicao na tela, e grava em data\\instrucao\\demo_trial.mp4 -- o arquivo que
o paradigma mostra em loop nas instrucoes (--video-instrucao).

ATENCAO: o video mostra uma PESSOA. Use so' gravacoes da equipe e com o
consentimento de quem aparece; o arquivo fica em data\\ (nao versionado).

Uso:
    .\\.venv\\Scripts\\python.exe src\\mestradopy\\tools\\recorta_video_instrucao.py ^
        --videos F:\\mestradopy_videos\\gravacao_MEMI_PILOTO01_s1_20261202_105831 ^
        --eventos gravacoes\\gravacao_MEMI_PILOTO01_s1_20261202_105831_..._eventos.json
    # escolher os trials (numero da sessao) e a vista
    ... --trials 5,12 --vista aux00
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def carrega_trials(eventos_json):
    dados = json.loads(Path(eventos_json).read_text(encoding="utf-8"))
    ev = sorted(dados.get("eventos", []), key=lambda e: e.get("monotonic_s", 0))
    trials, cond, inicio = {}, None, None
    for e in ev:
        if e.get("pratica"):
            continue
        code = e.get("code")
        if code in (811, 812, 813, 814):
            cond = e
        elif code == 778:
            inicio = e["monotonic_s"]
        elif code == 779 and inicio is not None and cond is not None:
            n = int(cond.get("trial", 0))
            trials.setdefault(n, {"condicao": cond.get("condicao", ""),
                                  "ini": inicio, "fim": e["monotonic_s"]})
            inicio = None
        elif code == 796:
            trials.pop(int(e.get("trial", -1)), None)   # descarta cancelada
    return trials


def escolhe(trials, pedidos):
    if pedidos:
        return [n for n in pedidos if n in trials]
    vistos, saida = set(), []
    for n in sorted(trials):                  # 2 condicoes diferentes
        c = trials[n]["condicao"]
        if c not in vistos:
            vistos.add(c)
            saida.append(n)
        if len(saida) == 2:
            break
    return saida


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--videos", required=True, help="pasta raw da sessao")
    ap.add_argument("--eventos", required=True, help="JSON de eventos")
    ap.add_argument("--vista", default="kinect_rgb")
    ap.add_argument("--trials", default="", help="ex.: 5,12 (padrao: auto)")
    ap.add_argument("--antes", type=float, default=0.5)
    ap.add_argument("--depois", type=float, default=0.7)
    ap.add_argument("--largura", type=int, default=960)
    ap.add_argument("--saida", default=str(Path("data") / "instrucao"
                                           / "demo_trial.mp4"))
    args = ap.parse_args(argv)

    pasta = Path(args.videos)
    meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
    view = meta["views"][args.vista]
    with open(pasta / view["timestamps"], encoding="utf-8") as fh:
        tempos = np.array([float(r["monotonic_s"]) for r in csv.DictReader(fh)])
    trials = carrega_trials(args.eventos)
    pedidos = [int(t) for t in args.trials.split(",") if t.strip()]
    escolhidos = escolhe(trials, pedidos)
    if not escolhidos:
        print("nenhum trial valido encontrado")
        return 1
    cap = cv2.VideoCapture(str(pasta / view["video"]))
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    total = 0
    for n in escolhidos:
        t = trials[n]
        i0 = int(np.searchsorted(tempos, t["ini"] - args.antes))
        i1 = int(np.searchsorted(tempos, t["fim"] + args.depois))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        rotulo = t["condicao"].replace("_", " / ").upper()
        for _ in range(i1 - i0):
            ok, q = cap.read()
            if not ok:
                break
            esc = args.largura / q.shape[1]
            q = cv2.resize(q, (args.largura, int(q.shape[0] * esc)))
            if writer is None:
                writer = cv2.VideoWriter(str(saida),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                                         (q.shape[1], q.shape[0]))
            cv2.putText(q, rotulo, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 0, 0), 6)
            cv2.putText(q, rotulo, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 2)
            writer.write(q)
            total += 1
        print(f"trial {n} ({t['condicao']}): {i1 - i0} quadros")
    cap.release()
    if writer is not None:
        writer.release()
    print(f"{total} quadros (~{total / 30:.1f} s) -> {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
