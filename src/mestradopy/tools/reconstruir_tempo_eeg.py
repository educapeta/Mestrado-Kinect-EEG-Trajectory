"""Reescreve a coluna ``Time`` de um CSV de EEG com o relogio REAL do PC.

A coluna ``Time`` do g.Pype e' nominal (indice / fs). Este script gera uma
COPIA (``<csv>_tempo_real.csv``) em que ``Time`` e' o tempo decorrido desde a
primeira linha, interpolado por ``sample_index`` a partir de:

  * o sidecar ``<csv>_tempo.csv`` (sessoes gravadas com o monitor de taxa); ou
  * o ``*_eventos.json`` (``--eventos``), para sessoes antigas sem sidecar:
    cada evento traz ``sample_index`` e ``monotonic_s``.

O CSV original NUNCA e' alterado.

LIMITE: o relogio e' o de PROCESSAMENTO no PC. Se a taxa ficou abaixo de fs,
houve amostra PERDIDA e a linha pode ter sido adquirida segundos antes do
tempo escrito aqui (buffer do driver). Reescrever o tempo nao recupera dado.

Uso:
    python reconstruir_tempo_eeg.py gravacao.csv
    python reconstruir_tempo_eeg.py eeg.csv --eventos eventos.json --saida x.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "core"))
from eeg_rate_monitor import caminho_sidecar  # noqa: E402


def pares_do_sidecar(caminho):
    """(sample_index, monotonic_s) do ``_tempo.csv`` (ignora linha truncada)."""
    indices, tempos = [], []
    with open(caminho, "r", encoding="utf-8") as arquivo:
        arquivo.readline()
        for linha in arquivo:
            partes = linha.split(",")
            if len(partes) != 4 or not linha.endswith("\n"):
                continue
            indices.append(int(partes[0]))
            tempos.append(float(partes[1]))
    return np.array(indices, dtype=float), np.array(tempos, dtype=float)


def pares_dos_eventos(caminho):
    """(sample_index, monotonic_s) dos eventos, sem os ADIADOS.

    Um evento adiado por colisao ganha um ``sample_index`` posterior ao
    instante do seu ``monotonic_s``; ele e' reconhecido por ter indice maior
    que o de algum evento emitido depois.
    """
    with open(caminho, "r", encoding="utf-8") as arquivo:
        eventos = json.load(arquivo)["eventos"]
    pares = sorted(
        (float(e["monotonic_s"]),
         float(e.get("sample_index_emissao", e["sample_index"])))
        for e in eventos if "monotonic_s" in e and "sample_index" in e)
    bons, menor = [], float("inf")
    for t, i in reversed(pares):
        if i <= menor:
            bons.append((i, t))
            menor = i
    bons.reverse()
    return (np.array([p[0] for p in bons], dtype=float),
            np.array([p[1] for p in bons], dtype=float))


def tempo_por_linha(n_linhas, indices, tempos, fs):
    """Relogio de cada linha. Fora dos pares extrapola com a taxa MEDIA
    medida entre o primeiro e o ultimo par (com poucos pares, ate' 1 s de
    relogio entre eles, usa a fs nominal)."""
    if len(indices) < 2:
        raise ValueError("menos de 2 pares (sample_index, monotonic_s)")
    unicos, posicao = np.unique(indices, return_index=True)
    tempos = tempos[posicao]
    linhas = np.arange(n_linhas, dtype=float)
    saida = np.interp(linhas, unicos, tempos)
    antes, depois = linhas < unicos[0], linhas > unicos[-1]
    vao = tempos[-1] - tempos[0]
    passo = vao / (unicos[-1] - unicos[0]) if vao > 1.0 else 1.0 / fs
    saida[antes] = tempos[0] - (unicos[0] - linhas[antes]) * passo
    saida[depois] = tempos[-1] + (linhas[depois] - unicos[-1]) * passo
    return saida


def reescrever(csv, saida, indices, tempos, fs=500.0, absoluto=False):
    """Grava ``saida`` com a coluna Time refeita; devolve um resumo."""
    if os.path.abspath(saida) == os.path.abspath(csv):
        raise ValueError("a saida nao pode ser o CSV original")
    with open(csv, "r", encoding="utf-8") as arquivo:
        linhas = arquivo.readlines()
    inicio = next(i for i, texto in enumerate(linhas)
                  if texto.startswith("Time,")) + 1
    dados = [texto for texto in linhas[inicio:] if "," in texto]
    t = tempo_por_linha(len(dados), indices, tempos, fs)
    if not absoluto:
        t = t - t[0]
    with open(saida, "w", encoding="utf-8", newline="") as arquivo:
        arquivo.writelines(linhas[:inicio])
        for instante, texto in zip(t, dados):
            arquivo.write(f"{instante:.4f}" + texto[texto.index(","):])
    duracao = float(t[-1] - t[0])
    return {"linhas": len(dados), "duracao_real_s": round(duracao, 3),
            "duracao_nominal_s": round(len(dados) / fs, 3),
            "taxa_media_hz": (round((len(dados) - 1) / duracao, 2)
                              if duracao > 0 else None),
            "saida": saida}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0])
    parser.add_argument("csv")
    parser.add_argument("--sidecar", default="",
                        help="padrao: <csv>_tempo.csv")
    parser.add_argument("--eventos", default="",
                        help="usa o *_eventos.json no lugar do sidecar")
    parser.add_argument("--saida", default="",
                        help="padrao: <csv>_tempo_real.csv")
    parser.add_argument("--fs", type=float, default=500.0)
    parser.add_argument("--absoluto", action="store_true",
                        help="Time = time.monotonic (o mesmo dos eventos e "
                             "dos videos) em vez de tempo desde a 1a linha")
    args = parser.parse_args(argv)
    if args.eventos:
        indices, tempos = pares_dos_eventos(args.eventos)
    else:
        indices, tempos = pares_do_sidecar(
            args.sidecar or caminho_sidecar(args.csv))
    saida = args.saida or os.path.splitext(args.csv)[0] + "_tempo_real.csv"
    resumo = reescrever(args.csv, saida, indices, tempos, fs=args.fs,
                        absoluto=args.absoluto)
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    media = resumo["taxa_media_hz"]
    if media is not None and media < 0.99 * args.fs:
        print("AVISO: taxa abaixo do nominal -- houve perda de amostras; o "
              "tempo escrito e' o de processamento, nao o de aquisicao.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
