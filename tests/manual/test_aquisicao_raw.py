"""Teste da aquisicao RAW e do log/vigia dos IMUs (01/12/2026), sem hardware.

Casos:
1. `ImuReceiver.iniciar_log`: TODA amostra UDP vira uma linha no CSV nativo
   (pc_monotonic_s + os 10 campos do ESP32), com estatisticas de lacuna;
2. `ImuBank.iniciar_log`: um arquivo por lado (_imu_R / _imu_L);
3. `ImuWatchdog`: lado que nunca mandou e lado que parou viram alarme (uma vez
   por queda) e a volta vira recuperacao, com callbacks;
4. `EscritorVideo`: quadros sinteticos -> video legivel + CSV de timestamps
   escrito durante a gravacao, com as colunas do formato offline;
5. fila cheia descarta e CONTA (a leitura nunca bloqueia);
6. `AquisicaoRaw` com leitor falso: encerrar() fecha tudo e grava o meta.json
   com pose_offline=True; segunda chamada e' idempotente.
"""
import csv
import json
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

import aquisicao_raw as raw                                  # noqa: E402
from imu import ImuBank, ImuReceiver, ImuWatchdog            # noqa: E402

PORTA_D, PORTA_E = 4510, 4511
tmp = Path(tempfile.mkdtemp(prefix="teste_raw_"))


def envia(sock, porta, t_us, yaw=0.0):
    sock.sendto(f"{t_us},1.0,2.0,{yaw},0.0,0.0,1.0,0.1,0.2,0.3".encode(),
                ("127.0.0.1", porta))


# 1) + 2) log nativo por lado ------------------------------------------------
banco = ImuBank(f"{PORTA_D},{PORTA_E}")
banco.start()
logs = banco.iniciar_log(str(tmp / "sessao"))
assert set(logs) == {1, 2}, logs
assert logs[1].endswith("_imu_R.csv") and logs[2].endswith("_imu_L.csv")
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    for i in range(50):
        envia(s, PORTA_D, 1000 + i * 10000, yaw=i * 0.1)
        if i % 2 == 0:
            envia(s, PORTA_E, 5000 + i * 10000)
        time.sleep(0.004)
    time.sleep(0.3)
finally:
    s.close()
est = banco.estatisticas()
banco.stop()
linhas_d = list(csv.reader(open(logs[1], encoding="utf-8")))
linhas_e = list(csv.reader(open(logs[2], encoding="utf-8")))
assert linhas_d[0][0] == "pc_monotonic_s" and len(linhas_d[0]) == 11
assert len(linhas_d) - 1 == 50, len(linhas_d)
assert len(linhas_e) - 1 == 25, len(linhas_e)
assert int(linhas_d[1][1]) == 1000 and float(linhas_d[-1][4]) == 4.9
assert est["direita"]["amostras"] == 50 and est["esquerda"]["amostras"] == 25
assert est["direita"]["lacunas_maiores_1s"] == 0
print(f"1-2) OK: log nativo 50/25 linhas, estatisticas {est['direita']}")

# 3) vigia -------------------------------------------------------------------


class BancoFalso:
    def __init__(self):
        self.lados = [1, 2]
        self.portas = [(1, 4210), (2, 4211)]
        self.idades = {1: 0.1, 2: None}

    def idade_s(self, lado):
        return self.idades[lado]


falso = BancoFalso()
perdidos, voltas, msgs = [], [], []
vig = ImuWatchdog(falso, timeout=1.0,
                  on_perdido=lambda l, i: perdidos.append((l, round(i, 1))),
                  on_recuperado=lambda l, d: voltas.append(l),
                  avisar=msgs.append)
vig.verificar(agora=100.0)          # t0
assert not perdidos
vig.verificar(agora=101.5)          # esquerda nunca mandou: 1,5 s
assert perdidos == [(2, 1.5)], perdidos
vig.verificar(agora=102.0)          # nao repete o alarme
assert len(perdidos) == 1
falso.idades[1] = 3.0               # direita parou
vig.verificar(agora=103.0)
assert perdidos[-1][0] == 1 and len(perdidos) == 2
falso.idades[1] = 0.05              # direita voltou
vig.verificar(agora=104.0)
assert voltas == [1], voltas
r = vig.resumo()
assert r["quedas"] == {"direita": 1, "esquerda": 1}, r
assert any("ALARME" in m for m in msgs)
print(f"3) OK: vigia {r['quedas']} | {len(r['eventos'])} eventos")

# 4) escritor de video -------------------------------------------------------
esc = raw.EscritorVideo(tmp, "aux00", fps_nominal=30.0)
esc.start()
for i in range(45):
    q = np.full((120, 160, 3), (i * 5) % 255, np.uint8)
    esc.put(q, 10.0 + i / 30.0, 1e9 + i / 30.0, captura_idx=i)
    time.sleep(0.002)
esc.encerrar()
res = esc.resumo()
assert res["quadros"] == 45 and res["descartados_fila"] == 0, res
assert res["video"] and (tmp / res["video"]).exists()
import cv2                                                   # noqa: E402
cap = cv2.VideoCapture(str(tmp / res["video"]))
ok, _ = cap.read()
cap.release()
assert ok, "video nao abre"
ts = list(csv.DictReader(open(tmp / "timestamps_aux00.csv", encoding="utf-8")))
assert len(ts) == 45 and abs(float(ts[1]["monotonic_s"]) - (10 + 1 / 30)) < 1e-5
for col in ("frame", "wall_s", "monotonic_s", "perf_s", "captura_idx"):
    assert col in ts[0], col
print(f"4) OK: escritor {res['quadros']} quadros, {res['fps_medido']} fps, "
      f"codec {res['codec']}")

# 5) fila cheia descarta e conta ---------------------------------------------
esc2 = raw.EscritorVideo(tmp, "fila", fila_max=3)      # NAO iniciado
for i in range(8):
    esc2.put(np.zeros((10, 10, 3), np.uint8), float(i), float(i))
assert esc2.descartados == 5, esc2.descartados
esc2.start()
esc2.encerrar()
print("5) OK: fila cheia -> 5 descartados contados")

# 6) AquisicaoRaw com leitor falso -------------------------------------------


class CapturaFalsa:
    def __init__(self):
        self.n = 0

    def read(self):
        time.sleep(1 / 60)
        self.n += 1
        return True, np.full((90, 160, 3), self.n % 255, np.uint8)

    def release(self):
        pass


aq = raw.AquisicaoRaw(tmp / "sessao_raw", aux_indices=())
e3 = raw.EscritorVideo(aq.pasta, "aux07", 30.0)
l3 = raw.LeitorWebcam(CapturaFalsa(), 7, e3, aq.parar)
aq.escritores["aux07"], aq.leitores["aux07"] = e3, l3
e3.start()
l3.start()
time.sleep(0.6)
caminho = aq.encerrar("teste")
assert aq.encerrar("de novo") == caminho                    # idempotente
meta = json.loads(Path(caminho).read_text(encoding="utf-8"))
assert meta["pose_offline"] is True and meta["aux_indices"] == [7]
assert meta["views"]["aux07"]["quadros"] > 10, meta["views"]
assert not l3.is_alive() and not e3.is_alive()
print(f"6) OK: meta.json {meta['views']['aux07']['quadros']} quadros, "
      f"pose_offline={meta['pose_offline']}")

print("AQUISICAO_RAW_OK: 6/6 casos (log nativo, log por lado, vigia, escritor, "
      "fila cheia, encerramento/meta)")
sys.exit(0)
