# -*- coding: utf-8 -*-
"""Aquisicao RAW das tres vistas (Kinect RGB + aux0 + aux1) a ~30 fps.

POR QUE EXISTE (sessao 151734, 01/12/2026): o laco de tracking do paradigma
lia as 3 cameras, rodava MediaPipe/Pose/IK e so' depois gravava os videos --
tudo em serie. Resultado: 6,2 Hz em TUDO (video, KT, esqueleto, IMU). Aqui a
captura e' separada do processamento:

  - cada webcam auxiliar tem uma thread de LEITURA propria (le no ritmo nativo
    da camera, sem MediaPipe) e uma thread de ESCRITA propria (codifica o
    video), ligadas por uma fila curta -- a codificacao nunca atrasa a leitura;
  - o RGB do Kinect e' copiado do buffer do pykinect2 por uma thread propria
    a cada quadro novo (30 fps), tambem com escritor proprio;
  - cada quadro gravado tem uma linha no CSV de timestamps com
    `time.monotonic()` (o MESMO relogio do `monotonic_s` dos marcadores no JSON
    de eventos) -- e' isso que permite alinhar video, EEG e IMU offline;
  - o CSV e' escrito DURANTE a gravacao (flush a cada 0,5 s), entao um ESC ou
    uma queda deixa os timestamps ate' o ultimo quadro.

Pose 3D, MediaPipe e ATHENA ficam para o processamento OFFLINE
(`tools/handmvnet_video_process.py`, `tools/qc_calibracao_estereo.py`).

Saida (uma pasta por sessao):
    meta.json
    aux00.mp4 / timestamps_aux00.csv
    aux01.mp4 / timestamps_aux01.csv
    kinect_rgb.mp4 / timestamps_kinect_rgb.csv
O formato do meta e dos CSVs e' o mesmo do `VideoRecorder` antigo e do
`handmvnet_video_record.py` (colunas frame, wall_s, wall_iso, monotonic_s,
perf_s, pos_msec, brightness, flash, manual_sync), mais colunas extras.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

#: Ordem de codecs (testada em 01/12/2026 nesta maquina): mp4v codifica 1080p
#: em ~13 ms/quadro e 720p em ~6 ms (cabe em 33 ms por thread); MJPG e' o
#: fallback (2-4x maior e mais lento). H.264 do OpenCV depende do OpenH264
#: (ausente: "Failed to load OpenH264") -- fora de proposito.
CODECS_RAW = (("mp4v", ".mp4"), ("MJPG", ".avi"))
#: Quadros que podem esperar na fila do escritor (3 s a 30 fps). Passou disso,
#: o quadro e' DESCARTADO e contado (a leitura nunca bloqueia).
FILA_MAX_QUADROS = 90
#: Abaixo disto (fps nos ultimos 5 s) o monitor avisa no console.
FPS_ALERTA = 24.0
#: Espaco minimo livre no destino para comecar/continuar (GB).
MIN_LIVRE_GB = 20.0
CSV_COLUNAS = ["frame", "wall_s", "wall_iso", "monotonic_s", "perf_s",
               "pos_msec", "brightness", "flash", "manual_sync",
               "captura_idx", "descartados_fila", "fonte_t"]


def livre_gb(pasta):
    try:
        return shutil.disk_usage(str(pasta)).free / 1024 ** 3
    except OSError:
        return 0.0


def pasta_padrao_videos(nome_sessao, base_csv=None):
    """F:\\mestradopy_videos\\<sessao> quando o F: existe; senao <csv>_videos."""
    if os.path.isdir("F:\\") and livre_gb("F:\\") > MIN_LIVRE_GB:
        return Path("F:\\mestradopy_videos") / nome_sessao
    if base_csv:
        base = Path(str(base_csv)).with_suffix("")
        return base.parent / (base.name + "_videos")
    return Path("gravacoes") / (nome_sessao + "_videos")


class EscritorVideo(threading.Thread):
    """Fila -> VideoWriter + CSV de timestamps de UMA vista."""

    def __init__(self, pasta, vista, fps_nominal=30.0, fila_max=FILA_MAX_QUADROS,
                 codecs=CODECS_RAW):
        super().__init__(daemon=True, name=f"escritor-{vista}")
        self.pasta = Path(pasta)
        self.vista = vista
        self.fps_nominal = float(fps_nominal)
        self.codecs = tuple(codecs)
        self.fila = queue.Queue(maxsize=int(fila_max))
        self.video_path = None
        self.codec = ""
        self.tamanho = None
        self.quadros = 0
        self.descartados = 0
        self.erro = ""
        self.t_criado = time.monotonic()
        self.t_primeiro = None
        self.t_ultimo = None
        self._recentes = []            # monotonic dos ultimos quadros (fps)
        self._lock = threading.Lock()
        self.csv_path = self.pasta / f"timestamps_{vista}.csv"
        self._csv = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._csv)
        self._w.writerow(CSV_COLUNAS)

    # ------------------------------------------------------------ produtor
    def put(self, quadro, t_mono, t_wall, captura_idx=0, fonte_t=float("nan")):
        """Nao bloqueia: fila cheia => descarta e conta."""
        try:
            self.fila.put_nowait((quadro, float(t_mono), float(t_wall),
                                  int(captura_idx), float(fonte_t)))
        except queue.Full:
            with self._lock:
                self.descartados += 1

    def encerrar(self, timeout=10.0):
        """Esvazia a fila, fecha o video e o CSV (idempotente)."""
        if self.is_alive():
            try:
                self.fila.put(None, timeout=1.0)
            except queue.Full:
                pass
            self.join(timeout=timeout)

    # ------------------------------------------------------------ consumidor
    def _abre(self, quadro):
        import cv2
        altura, largura = quadro.shape[:2]
        for fourcc, ext in self.codecs:
            caminho = self.pasta / f"{self.vista}{ext}"
            w = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*fourcc),
                                self.fps_nominal, (int(largura), int(altura)))
            if w.isOpened():
                self.video_path, self.codec = caminho, fourcc
                self.tamanho = (int(largura), int(altura))
                return w
            w.release()
        raise RuntimeError(f"nenhum codec abriu para {self.vista}")

    def run(self):
        writer = None
        ultimo_flush = time.monotonic()
        try:
            while True:
                item = self.fila.get()
                if item is None:
                    break
                quadro, t_mono, t_wall, idx, fonte_t = item
                if writer is None:
                    writer = self._abre(quadro)
                if (quadro.shape[1], quadro.shape[0]) != self.tamanho:
                    with self._lock:
                        self.descartados += 1
                    continue
                writer.write(quadro)
                with self._lock:
                    n = self.quadros
                    self.quadros += 1
                    if self.t_primeiro is None:
                        self.t_primeiro = t_mono
                    self.t_ultimo = t_mono
                    self._recentes.append(t_mono)
                    if len(self._recentes) > 300:
                        del self._recentes[:150]
                    descartados = self.descartados
                self._w.writerow([
                    n, f"{t_wall:.6f}", "", f"{t_mono:.6f}", f"{t_mono:.6f}",
                    "0.000", "", 0, 0, idx, descartados,
                    "" if not np.isfinite(fonte_t) else f"{fonte_t:.6f}"])
                agora = time.monotonic()
                if agora - ultimo_flush > 0.5:
                    self._csv.flush()
                    ultimo_flush = agora
        except Exception as exc:                       # noqa: BLE001
            self.erro = f"{type(exc).__name__}: {exc}"
            print(f"[raw] ERRO no escritor {self.vista}: {self.erro}",
                  flush=True)
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:                      # noqa: BLE001
                    pass
            try:
                self._csv.flush()
                self._csv.close()
            except Exception:                          # noqa: BLE001
                pass

    # ------------------------------------------------------------ estado
    def fps_recente(self, janela_s=5.0):
        with self._lock:
            if not self._recentes:
                return 0.0
            fim = self._recentes[-1]
            dentro = [t for t in self._recentes if t >= fim - janela_s]
        if len(dentro) < 2 or dentro[-1] <= dentro[0]:
            return 0.0
        return (len(dentro) - 1) / (dentro[-1] - dentro[0])

    def idade_s(self):
        with self._lock:
            ultimo = self.t_ultimo
        return None if ultimo is None else time.monotonic() - ultimo

    def resumo(self):
        with self._lock:
            dur = ((self.t_ultimo - self.t_primeiro)
                   if self.t_primeiro is not None and self.t_ultimo is not None
                   else 0.0)
            quadros, descartados = self.quadros, self.descartados
        return {
            "vista": self.vista,
            "video": None if self.video_path is None else self.video_path.name,
            "timestamps": self.csv_path.name,
            "codec": self.codec,
            "tamanho": list(self.tamanho) if self.tamanho else None,
            "quadros": int(quadros),
            "descartados_fila": int(descartados),
            "duracao_s": round(float(dur), 3),
            "fps_medido": (round((quadros - 1) / dur, 2) if dur > 0 else None),
            "bytes": (self.video_path.stat().st_size
                      if self.video_path is not None
                      and self.video_path.exists() else 0),
            "erro": self.erro,
        }


def abrir_webcam(indice, largura=1280, altura=720, fps=30.0, mjpeg=True,
                 travar_exposicao=True):
    """Abre a webcam UVC no modo certo. Devolve (captura, info) ou (None, info).

    ORDEM CRITICA (medida em 01/12/2026, commit 60f7477): FPS ANTES do fourcc.
    Setar CAP_PROP_FPS depois do MJPG faz o driver renegociar e voltar para
    YUY2 (720p a 7-9 fps).
    """
    import cv2
    info = {"indice": int(indice)}
    cap = cv2.VideoCapture(int(indice), cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        info["erro"] = "nao abriu (DirectShow)"
        return None, info
    try:
        cap.set(cv2.CAP_PROP_FPS, float(fps))
    except Exception:                                  # noqa: BLE001
        pass
    try:
        from camera_uvc import define_modo
        define_modo(cap, int(largura), int(altura), mjpeg=mjpeg)
    except Exception:                                  # noqa: BLE001
        if mjpeg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(largura))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(altura))
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:                                  # noqa: BLE001
        pass
    if travar_exposicao:
        try:
            from camera_uvc import trava_exposicao
            info["uvc"] = trava_exposicao(cap, fps=None,
                                          rotulo=f"aux{indice}") or {}
        except Exception as exc:                       # noqa: BLE001
            info["uvc"] = {"erro": f"{type(exc).__name__}: {exc}"}
    ok, quadro = False, None
    for _ in range(10):
        ok, quadro = cap.read()
        if ok and quadro is not None:
            break
        time.sleep(0.05)
    if not ok or quadro is None:
        cap.release()
        info["erro"] = "abriu mas nao entregou quadro"
        return None, info
    try:
        from camera_uvc import le_fourcc
        info["fourcc"] = le_fourcc(cap)
    except Exception:                                  # noqa: BLE001
        info["fourcc"] = "?"
    info["tamanho"] = [int(quadro.shape[1]), int(quadro.shape[0])]
    try:
        import camera_names
        info["nome"] = camera_names.nome_da_camera(int(indice)) or f"aux{indice}"
    except Exception:                                  # noqa: BLE001
        info["nome"] = f"aux{indice}"
    return cap, info


class LeitorWebcam(threading.Thread):
    """Le a webcam no ritmo nativo e entrega ao escritor (sem processamento)."""

    def __init__(self, captura, indice, escritor, parar, transformar=None):
        super().__init__(daemon=True, name=f"leitor-aux{indice}")
        self.cap = captura
        self.indice = int(indice)
        self.escritor = escritor
        self.parar = parar
        self.transformar = transformar
        self.leituras_vazias = 0
        self.erro = ""
        self.ultimo_quadro = None      # p/ snapshot (copia leve sob demanda)
        self._lock = threading.Lock()

    def run(self):
        seguidas = 0
        n = 0
        try:
            while not self.parar.is_set():
                ok, quadro = self.cap.read()
                t_mono, t_wall = time.monotonic(), time.time()
                if not ok or quadro is None:
                    self.leituras_vazias += 1
                    seguidas += 1
                    if seguidas >= 60:
                        self.erro = "camera parou de entregar quadros"
                        print(f"[raw] ERRO aux{self.indice}: {self.erro}",
                              flush=True)
                        break
                    time.sleep(0.005)
                    continue
                seguidas = 0
                if self.transformar is not None:
                    quadro = self.transformar(quadro)
                self.escritor.put(quadro, t_mono, t_wall, captura_idx=n)
                n += 1
                with self._lock:
                    self.ultimo_quadro = quadro
        finally:
            try:
                self.cap.release()
            except Exception:                          # noqa: BLE001
                pass

    def snapshot(self):
        with self._lock:
            return None if self.ultimo_quadro is None else self.ultimo_quadro


class LeitorKinectRGB(threading.Thread):
    """Copia cada quadro NOVO de cor do pykinect2 (30 fps) para o escritor.

    Usa o `_last_color_frame_time` do runtime (atualizado pela thread do
    pykinect2 a cada quadro que chega): nao depende de `has_new_color_frame`,
    que nesta versao do pykinect2 fica sempre True (o `_last_color_frame_access`
    nunca e' atualizado -- variavel local no `get_last_color_frame`).
    """

    def __init__(self, kinect, escritor, parar, largura=1920, altura=1080):
        super().__init__(daemon=True, name="leitor-kinect-rgb")
        self.kinect = kinect
        self.escritor = escritor
        self.parar = parar
        self.largura = int(largura)
        self.altura = int(altura)
        self.erro = ""
        self.ultimo_quadro = None
        self._lock = threading.Lock()

    def run(self):
        import cv2
        visto = None
        n = 0
        while not self.parar.is_set():
            try:
                t_fonte = getattr(self.kinect, "_last_color_frame_time", None)
                if t_fonte is None or t_fonte == visto:
                    time.sleep(0.003)
                    continue
                dados = self.kinect.get_last_color_frame()
                t_mono, t_wall = time.monotonic(), time.time()
                visto = t_fonte
                if dados is None:
                    continue
                bgra = dados.reshape((self.altura, self.largura, 4))
                bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                self.escritor.put(bgr, t_mono, t_wall, captura_idx=n,
                                  fonte_t=float(t_fonte))
                n += 1
                with self._lock:
                    self.ultimo_quadro = bgr
            except Exception as exc:                   # noqa: BLE001
                self.erro = f"{type(exc).__name__}: {exc}"
                print(f"[raw] ERRO no leitor do Kinect RGB: {self.erro}",
                      flush=True)
                time.sleep(0.1)

    def snapshot(self):
        with self._lock:
            return self.ultimo_quadro


class AquisicaoRaw:
    """Gerencia as vistas raw de uma sessao (webcams + Kinect RGB).

    Uso tipico (paradigma):
        raw = AquisicaoRaw(pasta, aux_indices=(0, 1))
        raw.abrir_webcams()            # ANTES de abrir o Kinect (USB)
        ... TrackingThread cria o Kinect e chama raw.anexar_kinect(kinect)
        raw.iniciar_monitor()
        ...
        raw.encerrar()                 # ESC/Ctrl+C/fim: fecha tudo e grava meta
    """

    def __init__(self, pasta, aux_indices=(0, 1), largura=1280, altura=720,
                 fps=30.0, transformar_aux=None, notas=(), extra_meta=None):
        self.pasta = Path(pasta)
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.aux_indices = tuple(int(i) for i in aux_indices)
        self.largura, self.altura, self.fps = int(largura), int(altura), float(fps)
        self.transformar_aux = transformar_aux
        self.parar = threading.Event()
        self.escritores = {}
        self.leitores = {}
        self.cameras_info = {}
        self.notas = list(notas)
        self.extra_meta = dict(extra_meta or {})
        self.t_inicio = time.monotonic()
        self.wall_inicio = time.time()
        self._encerrado = False
        self._monitor = None
        self.alertas = []
        self.livre_inicio_gb = round(livre_gb(self.pasta), 2)
        if self.livre_inicio_gb < MIN_LIVRE_GB:
            print(f"[raw] AVISO: so' {self.livre_inicio_gb:.1f} GB livres em "
                  f"{self.pasta} (minimo recomendado {MIN_LIVRE_GB:g} GB)",
                  flush=True)

    # ------------------------------------------------------------- webcams
    def abrir_webcams(self, timeout_s=10.0):
        for indice in self.aux_indices:
            resultado = {}

            def _abre(i=indice, r=resultado):
                r["cap"], r["info"] = abrir_webcam(i, self.largura,
                                                   self.altura, self.fps)

            t = threading.Thread(target=_abre, daemon=True)
            t.start()
            t.join(timeout_s)
            cap, info = resultado.get("cap"), resultado.get("info") or {
                "indice": indice, "erro": f"timeout {timeout_s:g} s"}
            self.cameras_info[f"aux{indice}"] = info
            if cap is None:
                print(f"[raw] AVISO: aux{indice} NAO abriu "
                      f"({info.get('erro')}); seguindo sem ela", flush=True)
                self.alertas.append({"vista": f"aux{indice}",
                                     "erro": info.get("erro")})
                continue
            vista = f"aux{indice:02d}"
            esc = EscritorVideo(self.pasta, vista, self.fps)
            leitor = LeitorWebcam(cap, indice, esc, self.parar,
                                  transformar=self.transformar_aux)
            self.escritores[vista] = esc
            self.leitores[vista] = leitor
            esc.start()
            leitor.start()
            print(f"[raw] {vista} {info.get('nome')} {info.get('tamanho')} "
                  f"fourcc={info.get('fourcc')} -> gravando em thread propria",
                  flush=True)
        return [v for v in self.leitores if v.startswith("aux")]

    # ------------------------------------------------------------- kinect
    def anexar_kinect(self, kinect, largura=1920, altura=1080):
        """Chamado quando o runtime do Kinect existe (TrackingThread)."""
        if "kinect_rgb" in self.leitores or self.parar.is_set():
            return
        esc = EscritorVideo(self.pasta, "kinect_rgb", self.fps)
        leitor = LeitorKinectRGB(kinect, esc, self.parar, largura, altura)
        self.escritores["kinect_rgb"] = esc
        self.leitores["kinect_rgb"] = leitor
        self.cameras_info["kinect_rgb"] = {"tamanho": [int(largura),
                                                       int(altura)],
                                           "nome": "Kinect v2 RGB"}
        esc.start()
        leitor.start()
        print(f"[raw] kinect_rgb {largura}x{altura} -> gravando em thread "
              "propria", flush=True)

    # ------------------------------------------------------------- monitor
    def status(self):
        return {v: {"fps_5s": round(e.fps_recente(), 1),
                    "quadros": e.quadros, "descartados": e.descartados,
                    "idade_s": (None if e.idade_s() is None
                                else round(e.idade_s(), 2))}
                for v, e in self.escritores.items()}

    def linha_status(self):
        partes = []
        for v, s in self.status().items():
            partes.append(f"{v} {s['fps_5s']:.1f} fps ({s['quadros']} q, "
                          f"{s['descartados']} desc)")
        return " | ".join(partes) or "(nenhuma vista)"

    def iniciar_monitor(self, periodo_s=30.0, avisar=print):
        """Thread que imprime o estado e AVISA fps baixo / vista parada."""
        def _laco():
            proximo_resumo = time.monotonic() + periodo_s
            avisado = set()
            while not self.parar.wait(2.0):
                agora = time.monotonic()
                for v, e in list(self.escritores.items()):
                    idade = e.idade_s()
                    if agora - e.t_criado < 8.0:
                        continue          # aquecimento das cameras
                    parada = idade is None or idade > 1.0
                    lenta = e.fps_recente() < FPS_ALERTA
                    if (parada or lenta) and v not in avisado:
                        avisado.add(v)
                        msg = (f"[raw] ALERTA {v}: "
                               + ("SEM QUADRO ha >1 s" if parada else
                                  f"{e.fps_recente():.1f} fps (< "
                                  f"{FPS_ALERTA:g})"))
                        self.alertas.append({"vista": v, "monotonic_s":
                                             round(agora, 3), "msg": msg})
                        avisar(msg)
                    elif not parada and not lenta and v in avisado:
                        avisado.discard(v)
                        avisar(f"[raw] {v} normalizou "
                               f"({e.fps_recente():.1f} fps)")
                if livre_gb(self.pasta) < 5.0:
                    avisar(f"[raw] ALERTA: disco quase cheio em {self.pasta}")
                if agora >= proximo_resumo:
                    proximo_resumo = agora + periodo_s
                    avisar(f"[raw] {self.linha_status()} | livre "
                           f"{livre_gb(self.pasta):.0f} GB")

        self._monitor = threading.Thread(target=_laco, daemon=True,
                                         name="raw-monitor")
        self._monitor.start()

    # ------------------------------------------------------------- fim
    def encerrar(self, motivo="fim"):
        """Para leitores, esvazia escritores e grava o meta.json. Idempotente."""
        if self._encerrado:
            return self.meta_path
        self._encerrado = True
        self.parar.set()
        for leitor in self.leitores.values():
            leitor.join(timeout=2.0)
        for esc in self.escritores.values():
            esc.encerrar(timeout=15.0)
        meta = self.meta(motivo)
        self.meta_path = self.pasta / "meta.json"
        try:
            self.meta_path.write_text(json.dumps(meta, ensure_ascii=False,
                                                 indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"[raw] AVISO: meta.json nao gravado: {exc}", flush=True)
        for v, r in meta["views"].items():
            print(f"[raw] {v}: {r['quadros']} quadros, {r['fps_medido']} fps, "
                  f"{r['descartados_fila']} descartados, "
                  f"{r['bytes'] / 1e9:.2f} GB ({r['codec']})", flush=True)
        print(f"[raw] videos em {self.pasta}", flush=True)
        return self.meta_path

    def meta(self, motivo=""):
        import cv2
        views = {v: e.resumo() for v, e in self.escritores.items()}
        cameras = []
        aux_indices = []
        for v, r in views.items():
            if not v.startswith("aux"):
                continue
            idx = int(v[3:])
            aux_indices.append(idx)
            info = self.cameras_info.get(f"aux{idx}", {})
            cameras.append({"index": idx, "name": info.get("nome", v),
                            "video": r["video"], "timestamps": r["timestamps"],
                            "fps": r["fps_medido"], "resolution": r["tamanho"],
                            "fourcc_captura": info.get("fourcc"),
                            "uvc": info.get("uvc")})
        meta = {
            "schema_version": 2,
            "script": "aquisicao_raw.py",
            "session_name": self.pasta.name,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S",
                                     time.localtime(self.wall_inicio)),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "motivo_fim": motivo,
            "host": platform.node(),
            "python": sys.version.split()[0],
            "opencv": getattr(cv2, "__version__", "?"),
            "pose_offline": True,
            "nota_pose": ("Aquisicao RAW: nenhum MediaPipe/ATHENA/Pose rodou "
                          "nas auxiliares durante a sessao. Pose 3D e "
                          "lateralidade saem do processamento offline; KT_*/"
                          "PALM_* do CSV de movimento sao auxiliares de UI/"
                          "origem, NAO ground truth."),
            "relogio": ("monotonic_s = time.monotonic() do processo do "
                        "paradigma (mesmo relogio dos marcadores do JSON de "
                        "eventos e do log nativo dos IMUs)"),
            "fps_nominal": self.fps,
            "resolucao_aux_pedida": [self.largura, self.altura],
            # Mesma convencao do VideoRecorder antigo: quadros auxiliares ja'
            # gravados transformados/espelhados como no tracking.
            "aux_mirrored": bool(self.transformar_aux is not None),
            "mirror": bool(self.transformar_aux is not None),
            "views": views,
            "cameras": cameras,
            "aux_indices": sorted(aux_indices),
            "livre_inicio_gb": self.livre_inicio_gb,
            "livre_fim_gb": round(livre_gb(self.pasta), 2),
            "alertas": list(self.alertas),
            "notas": list(self.notas),
        }
        if "kinect_rgb" in views:
            meta["kinect"] = {"video": views["kinect_rgb"]["video"],
                              "timestamps": views["kinect_rgb"]["timestamps"],
                              "size": views["kinect_rgb"]["tamanho"]}
        meta.update(self.extra_meta)
        return meta


# ===========================================================================
# PROCESSO PROPRIO (01/12/2026): a gravacao roda FORA do processo do paradigma
# ===========================================================================
# Medido na fumaca do paradigma (generator + Qt + tracking do Kinect no MESMO
# processo): o RGB do Kinect caiu para 13 fps e a aux1 para 24-27 fps -- a
# thread do pykinect2 e os leitores disputam o GIL com o tracking/MediaPipe,
# o muxer e o Qt. Sozinho (tools/teste_aquisicao_raw.py) o mesmo codigo da'
# 30/30/30 fps. O Kinect v2 aceita varios processos ao mesmo tempo (o servico
# do SDK multiplexa; medido: gravador a 29,8 fps com outro processo rodando o
# tracking do Kinect + MediaPipe). Entao o paradigma dispara ESTE modulo como
# subprocesso e conversa por stdin/stdout. `time.monotonic()` no Windows e' o
# QueryPerformanceCounter, comum a todos os processos: os timestamps dos
# videos continuam no MESMO relogio dos marcadores do paradigma.


def _caminhos_projeto():
    aqui = Path(__file__).resolve()
    src = aqui.parents[1]                       # src/mestradopy
    return [str(src), str(src / "core"), str(src / "tools"),
            str(src / "vision"), str(src / "eeg"), str(src / "acquisition")]


class ProcessoRaw:
    """Interface do paradigma para o gravador raw em SUBPROCESSO.

    Mesma cara da `AquisicaoRaw` para quem chama (pasta, alertas, status(),
    encerrar(), anexar_kinect() no-op). O filho grava aux + Kinect RGB; o pai
    so' repassa as linhas `[raw]` do filho para o console.
    """

    def __init__(self, pasta, aux_indices=(0, 1), largura=1280, altura=720,
                 fps=30.0, kinect=True, extra_meta=None, notas=(),
                 avisar=print):
        self.pasta = Path(pasta)
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.aux_indices = tuple(int(i) for i in aux_indices)
        self.largura, self.altura, self.fps = int(largura), int(altura), float(fps)
        self.kinect = bool(kinect)
        self.avisar = avisar
        self.alertas = []
        self.meta_final = None
        self.meta_path = self.pasta / "meta.json"
        self._ultimo_status = ""
        self._pronto = threading.Event()
        self._proc = None
        self._relay = None
        self._encerrado = False
        extra = dict(extra_meta or {})
        extra["notas_pai"] = list(notas)
        (self.pasta / "meta_extra.json").write_text(
            json.dumps(extra, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")

    def iniciar(self, timeout_pronto=60.0):
        import subprocess
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            _caminhos_projeto() + [p for p in env.get("PYTHONPATH", "").split(
                os.pathsep) if p])
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--dir", str(self.pasta),
               "--aux", ",".join(str(i) for i in self.aux_indices) or "-",
               "--largura", str(self.largura), "--altura", str(self.altura),
               "--fps", str(self.fps)]
        if not self.kinect:
            cmd.append("--sem-kinect")
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1, creationflags=flags, env=env)
        self._relay = threading.Thread(target=self._repassa, daemon=True,
                                       name="raw-relay")
        self._relay.start()
        if not self._pronto.wait(timeout_pronto):
            self.avisar(f"[raw] AVISO: o gravador nao ficou PRONTO em "
                        f"{timeout_pronto:g} s; seguindo (confira o console)")
        return self._proc.poll() is None

    def _repassa(self):
        for linha in self._proc.stdout:
            linha = linha.rstrip()
            if not linha:
                continue
            if "PRONTO" in linha:
                self._pronto.set()
            if "ALERTA" in linha or "ERRO" in linha:
                self.alertas.append({"monotonic_s": round(time.monotonic(), 3),
                                     "msg": linha})
            if " fps (" in linha:
                self._ultimo_status = linha
            # filtra o ruido do MediaPipe/absl que o import do gt imprime
            if linha.startswith(("W0000", "I0000", "WARNING: All log",
                                 "WARNING: Logging before")):
                continue
            self.avisar(linha if linha.startswith("[") else f"[raw] {linha}")
        self._pronto.set()

    def anexar_kinect(self, *_a, **_k):
        """No-op: o filho abre o PROPRIO runtime do Kinect."""

    def iniciar_monitor(self, *_a, **_k):
        """No-op: o filho ja' vigia fps/quadros e o pai repassa os alertas."""

    def status(self):
        if self.meta_final:
            return {v: {"quadros": r.get("quadros"),
                        "fps_medido": r.get("fps_medido"),
                        "descartados": r.get("descartados_fila")}
                    for v, r in self.meta_final.get("views", {}).items()}
        return {"ultimo_status": self._ultimo_status,
                "vivo": bool(self._proc is not None
                             and self._proc.poll() is None)}

    def encerrar(self, motivo="fim", timeout=25.0):
        if self._encerrado:
            return self.meta_path
        self._encerrado = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write(f"stop {motivo}\n")
                proc.stdin.flush()
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout)
            except Exception:                          # noqa: BLE001
                self.avisar("[raw] AVISO: gravador nao fechou a tempo; "
                            "matando (o ultimo pedaco do video pode faltar)")
                proc.kill()
        if self._relay is not None:
            self._relay.join(timeout=2.0)
        try:
            self.meta_final = json.loads(self.meta_path.read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            self.meta_final = None
        return self.meta_path


def main(argv=None):
    """Gravador raw autonomo (chamado pelo ProcessoRaw ou na mao)."""
    import argparse
    ap = argparse.ArgumentParser(description="gravador raw (subprocesso)")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--aux", default="0,1")
    ap.add_argument("--largura", type=int, default=1280)
    ap.add_argument("--altura", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--sem-kinect", action="store_true")
    args = ap.parse_args(argv)
    for p in _caminhos_projeto():
        if p not in sys.path:
            sys.path.insert(0, p)
    import cv2
    espelhar = True
    try:
        import kinect_imu_groundtruth as gt      # tambem aplica o patch do pykinect2
        espelhar = bool(getattr(gt, "AUXILIARY_MIRROR_HORIZONTAL", True))
    except Exception as exc:                     # noqa: BLE001
        gt = None
        print(f"[raw] AVISO: kinect_imu_groundtruth indisponivel ({exc})",
              flush=True)
    pasta = Path(args.dir)
    extra = {}
    try:
        extra = json.loads((pasta / "meta_extra.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        pass
    aux = [int(i) for i in args.aux.split(",") if i.strip().lstrip("-").isdigit()]
    aq = AquisicaoRaw(pasta, aux_indices=aux, largura=args.largura,
                      altura=args.altura, fps=args.fps,
                      transformar_aux=(lambda q: cv2.flip(q, 1)) if espelhar
                      else None,
                      notas=["gravado em subprocesso (ProcessoRaw)"],
                      extra_meta=extra)
    aq.abrir_webcams()
    kinect = None
    if not args.sem_kinect:
        try:
            from pykinect2 import PyKinectRuntime, PyKinectV2
            kinect = PyKinectRuntime.PyKinectRuntime(
                PyKinectV2.FrameSourceTypes_Color)
            d = kinect.color_frame_desc
            aq.anexar_kinect(kinect, d.Width, d.Height)
        except Exception as exc:                 # noqa: BLE001
            print(f"[raw] AVISO: Kinect RGB NAO sera gravado ({exc})",
                  flush=True)
    aq.iniciar_monitor(periodo_s=60.0)
    print(f"[raw] PRONTO: {', '.join(aq.leitores) or 'nenhuma vista'} -> "
          f"{pasta}", flush=True)
    motivo = {"v": "fim"}
    fim = threading.Event()

    def _le_stdin():
        try:
            for linha in sys.stdin:
                if linha.strip().startswith("stop"):
                    motivo["v"] = linha.strip()[4:].strip() or "fim"
                    break
        except Exception:                        # noqa: BLE001
            pass
        fim.set()                                # stop OU pai morreu (EOF)

    threading.Thread(target=_le_stdin, daemon=True).start()
    try:
        while not fim.wait(0.5):
            pass
    except KeyboardInterrupt:
        motivo["v"] = "ctrl+c"
    caminho = aq.encerrar(motivo["v"])
    if kinect is not None:
        try:
            kinect.close()
        except Exception:                        # noqa: BLE001
            pass
    print(f"[raw] META {caminho}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
