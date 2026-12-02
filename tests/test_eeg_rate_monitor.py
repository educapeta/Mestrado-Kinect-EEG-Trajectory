"""Monitor da taxa efetiva de EEG (diagnostico do piloto de 02/12/2026).

Unitario (relogio simulado), regressao do laco dos hotkeys, ferramenta de
reescrita do ``Time`` e integracao REAL (gp.Generator -> RecordingMuxer ->
CsvWriter) com carga CPU-bound artificial. ~30 s. Sem aparelho nem cameras.

Uso:  .\\.venv\\Scripts\\python.exe tests\\test_eeg_rate_monitor.py
"""
import json
import os
import queue
import sys
import tempfile
import threading
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("", "core", "tools", "eeg", "vision", "acquisition"):
    sys.path.insert(0, os.path.join(RAIZ, "src", "mestradopy", _p))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

import eeg_rate_monitor as m
import hotkeys
import reconstruir_tempo_eeg as rt


def simular(mon, taxa, duracao, t, passo=1):
    """Alimenta o monitor com blocos de `passo` amostras a `taxa` Hz."""
    for _ in range(int(round(duracao * taxa / passo))):
        t += passo / taxa
        mon.update(passo, t)
    return t


def test_500hz_fica_ok():
    mon = m.EegRateMonitor(500)
    simular(mon, 500.0, 60.0, 100.0)
    r = mon.resumo()
    assert mon.estado == m.OK and not mon.consumir_transicoes()
    assert abs(r["fs_efetivo_medio"] - 500) < 0.5, r
    assert abs(r["atraso_final_s"]) < 0.01 and r["veredito"] == "OK", r
    assert 495 < r["taxa_janela_min_hz"] <= r["taxa_janela_max_hz"] < 505, r


def test_116hz_dispara_alerta_e_atraso_cresce():
    mon = m.EegRateMonitor(500)
    t = simular(mon, 116.0, 4.0, 0.0)
    assert mon.estado == m.OK, "nao pode alarmar antes de a janela encher"
    t = simular(mon, 116.0, 6.0, t)
    assert mon.estado == m.ALERTA
    trans = mon.consumir_transicoes()
    assert [x["para"] for x in trans] == [m.ALERTA], trans
    assert mon.consumir_transicoes() == []
    atraso1 = mon.atraso_s
    simular(mon, 116.0, 10.0, t)
    assert mon.atraso_s > atraso1 + 7.0, (atraso1, mon.atraso_s)
    r = mon.resumo()
    assert abs(r["fs_efetivo_medio"] - 116) < 1 and r["n_alertas"] == 1, r
    assert r["veredito"] == "REPROVADA", r


def test_histerese_e_recuperacao():
    mon = m.EegRateMonitor(500, janela_s=2, recuperacao_s=3)
    t = simular(mon, 500.0, 4.0, 0.0)
    t = simular(mon, 465.0, 5.0, t)                       # 93% -> AVISO
    assert mon.estado == m.AVISO
    for _ in range(4):                    # oscila em torno de 95%: nao pisca
        t = simular(mon, 478.0, 3.0, t)
        t = simular(mon, 470.0, 3.0, t)
    assert [x["para"] for x in mon.consumir_transicoes()] == [m.AVISO]
    t = simular(mon, 116.0, 5.0, t)
    assert mon.estado == m.ALERTA
    t = simular(mon, 455.0, 5.0, t)                       # 91%: segue ALERTA
    assert mon.estado == m.ALERTA
    mon.consumir_transicoes()
    t = simular(mon, 500.0, 3.0, t)
    assert mon.estado != m.OK, "recuperacao exige 3 s estaveis"
    simular(mon, 500.0, 5.0, t)
    assert mon.estado == m.OK
    assert len(mon.consumir_transicoes()) <= 2


def test_fonte_parada_tambem_alarma():
    mon = m.EegRateMonitor(500, janela_s=2)
    t = simular(mon, 500.0, 5.0, 0.0)
    for _ in range(20):
        t += 0.2
        mon.avaliar(t)
    assert mon.estado == m.ALERTA and mon.resumo()["atraso_final_s"] > 3.9


def test_sidecar_e_fechamento():
    with tempfile.TemporaryDirectory() as pasta:
        caminho = m.caminho_sidecar(os.path.join(pasta, "g.csv"))
        mon = m.EegRateMonitor(500, sidecar_path=caminho)
        t = simular(mon, 500.0, 8.0, 50.0)
        # sem fechar (queda do programa): o flush periodico ja' deixou dados
        idx, tem = rt.pares_do_sidecar(caminho)
        assert len(idx) > 50 and idx[-1] > 2500, (len(idx), idx[-1:])
        r1 = mon.fechar()
        mon.update(500, t + 1)
        assert mon.fechar() == r1 and mon.total == r1["amostras"]
        linhas = open(caminho, encoding="utf-8").read().splitlines()
        assert linhas[0] == m.CABECALHO_TEMPO
        idx, tem = rt.pares_do_sidecar(caminho)
        assert idx[0] == 0 and idx[-1] == r1["amostras"] - 1
        assert idx[2] - idx[1] == 50 and np.all(np.diff(tem) > 0)


def test_reescreve_time_sem_tocar_no_original():
    with tempfile.TemporaryDirectory() as pasta:
        csv = os.path.join(pasta, "g.csv")
        original = "# device: x\nTime, Ch01\n" + "".join(
            f"{i / 500:.3f},{i}\n" for i in range(1160))
        open(csv, "w", encoding="utf-8", newline="").write(original)
        mon = m.EegRateMonitor(500, sidecar_path=m.caminho_sidecar(csv))
        simular(mon, 116.0, 10.0, 7.0)
        mon.fechar()
        assert rt.main([csv]) == 0
        assert open(csv, encoding="utf-8", newline="").read() == original
        novo = open(csv[:-4] + "_tempo_real.csv", encoding="utf-8").readlines()
        assert novo[:2] == ["# device: x\n", "Time, Ch01\n"]
        ultimo = float(novo[-1].split(",")[0])
        assert abs(ultimo - 1159 / 116) < 0.05, ultimo
        assert novo[-1].split(",")[1] == "1159\n"
        # sem sidecar: pelos eventos, ignorando o ADIADO (indice tardio)
        eventos = [{"sample_index": int(116 * s), "monotonic_s": 7.0 + s}
                   for s in range(0, 10)]
        eventos.insert(3, {"sample_index": 900, "monotonic_s": 9.5})
        js = os.path.join(pasta, "e.json")
        json.dump({"eventos": eventos}, open(js, "w"))
        idx, tem = rt.pares_dos_eventos(js)
        assert 900 not in idx and len(idx) == 10, idx


def test_hotkeys_dormem_entre_varreduras():
    leituras = []
    vigia = hotkeys.GlobalHotkeyWatcher(
        [("x", 1, None)], interval=0.02,
        key_down=lambda vk: leituras.append(1) and False)
    vigia.start()
    time.sleep(0.5)
    t0 = time.perf_counter()
    vigia.stop(timeout=1.0)
    assert not vigia.is_alive() and time.perf_counter() - t0 < 0.5
    assert 3 <= len(leituras) <= 40, f"{len(leituras)} varreduras em 0,5 s"


def test_alarme_na_tela():
    import eeg_motor_paradigm as p
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    estado = p.SharedState()
    assert estado.alarme_aquisicao() is None
    janela = p.StimulusWindow()
    janela.show()
    janela.set_alarme(estado.alarme_aquisicao())
    assert not janela._alarme.isVisible()
    estado.set_rate_status(m.ALERTA, "TAXA EEG BAIXA: 116 Hz de 500")
    janela.set_alarme(estado.alarme_aquisicao())
    assert janela._alarme.isVisible() and "116" in janela._alarme.text()
    estado.set_link_status(0, "x")
    assert estado.alarme_aquisicao()[1] == "LINK EEG PERDIDO"
    estado.set_link_status(1)
    estado.set_rate_status(m.OK)
    janela.set_alarme(estado.alarme_aquisicao())
    assert not janela._alarme.isVisible()
    janela.close()
    assert app is not None


def _no_de_carga(p, ligada):
    """No' que queima 4 ms de CPU (segurando o GIL) por bloco quando ligado:
    consumidor lento, o mesmo regime do piloto."""
    class Carga(p.IONode):
        def step(self, data):
            if ligada.is_set():
                fim = time.perf_counter() + 0.004
                while time.perf_counter() < fim:
                    pass
            return {p.PORT_OUT: data[p.PORT_IN]}
    return Carga()


def _montar(pasta, frame_size, ligada=None):
    import gpype as gp
    import eeg_motor_paradigm as p
    csv = os.path.join(pasta, "t.csv")
    eventos = os.path.join(pasta, "t_eventos.json")
    fila, estado = queue.Queue(), p.SharedState()
    monitor = m.EegRateMonitor(500, sidecar_path=m.caminho_sidecar(csv))
    pipeline = gp.Pipeline()
    fonte = gp.Generator(sampling_rate=500, channel_count=8,
                         frame_size=frame_size)
    muxer = p.RecordingMuxer(fila, estado, hold_s=0.2, fs=500,
                             events_path=eventos, write_motion=False,
                             rate_monitor=monitor)
    writer = p.RecordingCsvWriter(file_name=csv)
    if ligada is None:
        pipeline.connect(fonte, muxer)
    else:
        carga = _no_de_carga(p, ligada)
        pipeline.connect(fonte, carga)
        pipeline.connect(carga, muxer)
    pipeline.connect(muxer, writer)
    vigia = p.LinkWatchdog(muxer, estado, fila, rate_monitor=monitor)
    return p, pipeline, vigia, muxer, fila, estado, monitor, writer, csv, eventos


def _marcar(fila, codigo):
    fila.put({"code": codigo, "nome": "teste", "monotonic_s": time.monotonic()})


def test_integracao_gerador_e_carga_cpu():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as pasta:
        ligada = threading.Event()
        (p, pipeline, vigia, muxer, fila, estado, monitor, writer, csv,
         eventos) = _montar(pasta, 1, ligada)
        pipeline.start()
        vigia.start()
        time.sleep(8.0)
        _marcar(fila, 768)
        limpo = monitor.instantaneo()
        assert limpo[0] == m.OK and 475 < limpo[1] < 525, limpo

        ligada.set()
        time.sleep(8.0)
        sob_carga, alarme = monitor.instantaneo(), estado.alarme_aquisicao()
        _marcar(fila, 778)
        time.sleep(0.5)
        vigia.stop()
        pipeline.stop()
        p._align_event_json(writer, eventos, csv)
        print(f"    limpo {limpo[1]:.0f} Hz | sob carga {sob_carga[1]:.0f} Hz "
              f"({sob_carga[0]}, atraso {sob_carga[2]:.1f} s)")
        assert sob_carga[0] == m.ALERTA and sob_carga[1] < 450, sob_carga
        assert alarme and "TAXA EEG BAIXA" in alarme[1], alarme

        real = p._caminho_real_csv(writer)
        dados = json.load(open(real[:-4] + "_eventos.json", encoding="utf-8"))
        bloco = dados["taxa_efetiva"]
        assert bloco["fs_nominal"] == 500 and bloco["n_alertas"] >= 1, bloco
        assert bloco["veredito"] == "REPROVADA", bloco
        assert bloco["sidecar_tempo"] == real[:-4] + "_tempo.csv", bloco
        assert os.path.exists(bloco["sidecar_tempo"])
        codigos = [e["code"] for e in dados["eventos"]]
        assert p.CODE_RATE_LOW in codigos, codigos
        assert codigos.count(p.CODE_RATE_LOW) <= 2, codigos   # sem piscar
        for e in dados["eventos"]:
            assert "atraso_eeg_s" in e and "sample_index_emissao" in e, e
        baixa = next(e for e in dados["eventos"] if e["code"] == p.CODE_RATE_LOW)
        assert baixa["estado"] in (m.AVISO, m.ALERTA), baixa


def test_integracao_frame_size_16():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as pasta:
        (p, pipeline, vigia, muxer, fila, estado, monitor, writer, csv,
         eventos) = _montar(pasta, 16)
        pipeline.start()
        vigia.start()
        time.sleep(2.0)
        _marcar(fila, 768)
        time.sleep(5.0)
        taxa = monitor.instantaneo()
        vigia.stop()
        pipeline.stop()
        assert taxa[0] == m.OK and 475 < taxa[1] < 525, taxa
        dados = json.load(open(eventos, encoding="utf-8"))
        indice = dados["eventos"][0]["sample_index"]
        linhas = open(p._caminho_real_csv(writer), encoding="utf-8").readlines()
        inicio = next(i for i, x in enumerate(linhas)
                      if x.startswith("Time")) + 1
        marca = [float(x.rsplit(",", 1)[1]) for x in linhas[inicio:]]
        assert indice % 16 == 0 and marca.index(768.0) == indice, indice


if __name__ == "__main__":
    falhas = 0
    nomes = [n for n in list(globals()) if n.startswith("test_")]
    for nome in sys.argv[1:] or nomes:
        try:
            globals()[nome]()
            print(f"OK    {nome}", flush=True)
        except Exception:                                     # noqa: BLE001
            falhas += 1
            import traceback
            traceback.print_exc()
            print(f"FALHA {nome}", flush=True)
    print(f"{len(sys.argv[1:] or nomes) - falhas} ok, {falhas} falha(s)",
          flush=True)
    sys.stdout.flush()
    os._exit(1 if falhas else 0)
