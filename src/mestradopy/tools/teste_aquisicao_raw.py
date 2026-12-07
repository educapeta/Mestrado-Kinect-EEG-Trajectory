# -*- coding: utf-8 -*-
"""Teste/checagem da aquisicao RAW das 3 vistas (sem participante, sem EEG).

Usa EXATAMENTE as classes do paradigma (`core/aquisicao_raw.py`): webcams
auxiliares em thread propria + RGB do Kinect a cada quadro novo. Serve para
  (1) o teste de aceite de 10 min (fps real, perda de quadros, GB/h, codec);
  (2) a checagem rapida antes da sessao (30 s + mosaico JPG das 3 vistas para
      conferir enquadramento e exposicao).

Uso:
    # checagem rapida (30 s) com mosaico
    .\\.venv\\Scripts\\python.exe src\\mestradopy\\tools\\teste_aquisicao_raw.py --segundos 30
    # aceite de 10 min em F:
    .\\.venv\\Scripts\\python.exe src\\mestradopy\\tools\\teste_aquisicao_raw.py --segundos 600
    # sem Kinect
    .\\.venv\\Scripts\\python.exe src\\mestradopy\\tools\\teste_aquisicao_raw.py --sem-kinect

Criterio de aceite (spec 01/12/2026): >= 28 fps por vista, 0 descartados,
timestamps por quadro, arquivos validos depois do fim.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
for _p in (_SRC, _SRC / "core", _SRC / "tools", _SRC / "vision"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import aquisicao_raw as raw  # noqa: E402


def _transformar_aux():
    """Mesma transformacao do tracking (espelho das auxiliares)."""
    try:
        import cv2
        import kinect_imu_groundtruth as gt
        if getattr(gt, "AUXILIARY_MIRROR_HORIZONTAL", True):
            return lambda q: cv2.flip(q, 1)
        return None
    except Exception:                                  # noqa: BLE001
        import cv2
        return lambda q: cv2.flip(q, 1)


def _mosaico(caminho, quadros):
    import cv2
    paineis = []
    for nome, q in quadros:
        if q is None:
            q = np.zeros((360, 640, 3), np.uint8)
        esc = 360.0 / q.shape[0]
        p = cv2.resize(q, (int(q.shape[1] * esc), 360))
        cv2.putText(p, nome, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 255), 2)
        paineis.append(p)
    if paineis:
        cv2.imwrite(str(caminho), np.hstack(paineis))


def _verifica_arquivo(caminho):
    import cv2
    cap = cv2.VideoCapture(str(caminho))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, _ = cap.read()
    cap.release()
    return {"abre": bool(ok), "quadros_no_container": n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--segundos", type=float, default=30.0)
    ap.add_argument("--aux", default="0,1",
                    help="indices OpenCV das auxiliares (padrao 0,1)")
    ap.add_argument("--largura", type=int, default=1280)
    ap.add_argument("--altura", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--sem-kinect", action="store_true")
    ap.add_argument("--destino", default="",
                    help="pasta base (padrao F:\\mestradopy_videos ou gravacoes)")
    ap.add_argument("--nome", default="",
                    help="nome da pasta (padrao teste_raw_<data>)")
    args = ap.parse_args(argv)

    nome = args.nome or time.strftime("teste_raw_%Y%m%d_%H%M%S")
    pasta = (Path(args.destino) / nome if args.destino
             else raw.pasta_padrao_videos(nome))
    aux = [int(i) for i in args.aux.split(",") if i.strip()]
    print(f"[teste] destino {pasta} | aux {aux} | kinect "
          f"{'nao' if args.sem_kinect else 'sim'} | {args.segundos:g} s",
          flush=True)
    aq = raw.AquisicaoRaw(pasta, aux_indices=aux, largura=args.largura,
                          altura=args.altura, fps=args.fps,
                          transformar_aux=_transformar_aux(),
                          notas=["teste tecnico sem participante"])
    aq.abrir_webcams()
    kinect = None
    if not args.sem_kinect:
        try:
            from pykinect2 import PyKinectRuntime, PyKinectV2
            kinect = PyKinectRuntime.PyKinectRuntime(
                PyKinectV2.FrameSourceTypes_Color
                | PyKinectV2.FrameSourceTypes_Depth
                | PyKinectV2.FrameSourceTypes_Body)
            d = kinect.color_frame_desc
            aq.anexar_kinect(kinect, d.Width, d.Height)
        except Exception as exc:                       # noqa: BLE001
            print(f"[teste] Kinect indisponivel: {exc}", flush=True)
    aq.iniciar_monitor(periodo_s=30.0)
    t0 = time.monotonic()
    snap_feito = False
    try:
        while time.monotonic() - t0 < args.segundos:
            time.sleep(0.5)
            if not snap_feito and time.monotonic() - t0 > 5.0:
                snap_feito = True
                _mosaico(pasta / "mosaico_vistas.jpg",
                         [(v, l.snapshot()) for v, l in aq.leitores.items()])
                print(f"[teste] mosaico salvo: {pasta / 'mosaico_vistas.jpg'}",
                      flush=True)
    except KeyboardInterrupt:
        print("[teste] Ctrl+C: encerrando e fechando os arquivos", flush=True)
    meta_path = aq.encerrar("teste")
    if kinect is not None:
        try:
            kinect.close()
        except Exception:                              # noqa: BLE001
            pass
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    aprovado = True
    print("\n=== RESULTADO ===")
    for v, r in meta["views"].items():
        arq = _verifica_arquivo(pasta / r["video"]) if r["video"] else {}
        gbh = (r["bytes"] / 1e9 / (r["duracao_s"] / 3600.0)
               if r["duracao_s"] else float("nan"))
        ok = ((r["fps_medido"] or 0) >= 28.0 and r["descartados_fila"] == 0
              and arq.get("abre", False))
        aprovado &= ok
        print(f"{v:11s} {r['tamanho']} {r['codec']:5s} {r['quadros']:6d} q "
              f"{r['fps_medido']} fps  desc={r['descartados_fila']}  "
              f"{gbh:.1f} GB/h  arquivo_ok={arq.get('abre')}  "
              f"{'OK' if ok else 'FALHOU'}")
    print(f"alertas: {meta['alertas'] or 'nenhum'}")
    print(f"ACEITE: {'APROVADO' if aprovado else 'REPROVADO'}  ({pasta})")
    return 0 if aprovado else 1


if __name__ == "__main__":
    sys.exit(main())
