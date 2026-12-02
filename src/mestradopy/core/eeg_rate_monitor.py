"""Monitor da TAXA EFETIVA de EEG (linhas gravadas por segundo de relogio).

Por que existe (piloto de 02/12/2026): o CSV saiu com ~116 linhas/s em vez de
500 e ninguem viu durante a sessao -- a coluna ``Time`` do g.Pype e' NOMINAL
(indice / fs) e so' o vigia de link olhava o contador, que continuava andando.
Este modulo compara o numero de amostras que chegaram com ``time.monotonic()``,
alarma quando a taxa cai e grava um sidecar ``<csv>_tempo.csv`` com o relogio
real de chegada, para a coluna ``Time`` poder ser refeita depois
(``tools/reconstruir_tempo_eeg.py``).

Python puro (sem g.Pype/Qt): ``update`` e' chamado a cada bloco pelo
``RecordingMuxer``; ``avaliar`` e ``consumir_transicoes`` pelo ``LinkWatchdog``.

Convencao de sinal: ``atraso_s = (t - t0) - amostras / fs`` -- POSITIVO quando
faltam amostras em relacao ao relogio (em 500 Hz perfeitos fica em ~0).

Limite: o relogio do sidecar e' o de PROCESSAMENTO no PC. Se o consumo ficar
abaixo de fs, o buffer do driver enche e descarta; o instante de aquisicao de
uma linha pode entao ser bem anterior ao de processamento. Taxa abaixo do
nominal significa sessao com PERDA, nao apenas com relogio errado.
"""

from __future__ import annotations

import collections
import threading
import time

OK = "OK"
AVISO = "AVISO"
ALERTA = "ALERTA"
_GRAVIDADE = {OK: 0, AVISO: 1, ALERTA: 2}

#: Cabecalho do sidecar ``<csv>_tempo.csv``.
CABECALHO_TEMPO = "sample_index,monotonic_s,taxa_janela_hz,atraso_s"

#: Criterios do veredito final: taxa media minima (fracao de fs) e atraso
#: acumulado maximo (s). 1% de folga cobre a resolucao de ``time.monotonic`` no
#: Windows (~16 ms) mesmo num teste de poucos segundos.
VEREDITO_FRACAO_MINIMA = 0.99
VEREDITO_ATRASO_MAX_S = 2.0


def caminho_sidecar(csv_nome):
    """``<csv sem extensao>_tempo.csv``."""
    texto = str(csv_nome)
    if texto.lower().endswith(".csv"):
        texto = texto[:-4]
    return texto + "_tempo.csv"


class EegRateMonitor:
    """Taxa efetiva em janela e acumulada, com estados OK / AVISO / ALERTA."""

    def __init__(self, fs_nominal, janela_s=5.0, aviso=0.95, alerta=0.90,
                 histerese=0.02, sidecar_path=None, passo_amostras=50,
                 flush_s=1.0, recuperacao_s=5.0):
        if fs_nominal <= 0:
            raise ValueError("fs_nominal deve ser positivo")
        self.fs_nominal = float(fs_nominal)
        self.janela_s = float(janela_s)
        self.aviso = float(aviso)
        self.alerta = float(alerta)
        self.histerese = float(histerese)
        #: Para MELHORAR de estado a condicao tem de durar tanto (piorar e'
        #: imediato): sem isso rajadas fazem o estado piscar e cada piscada
        #: vira marcador.
        self.recuperacao_s = float(recuperacao_s)
        self._melhora_desde = None
        self.passo_amostras = max(1, int(passo_amostras))
        self.flush_s = float(flush_s)
        self.sidecar_path = None if sidecar_path is None else str(sidecar_path)
        self._lock = threading.Lock()
        self._janela = collections.deque()      # (t, total de amostras)
        self._t0 = None
        self._t = None
        self._t_amostra = None                  # ultima chegada de amostra
        self.total = 0
        self.estado = OK
        self.taxa_janela_hz = None              # None ate' a janela encher
        self.taxa_min_hz = None
        self.taxa_max_hz = None
        self.atraso_s = 0.0
        self.atraso_max_s = 0.0
        self.n_avisos = 0
        self.n_alertas = 0
        self.tempo_fora_ok_s = 0.0
        self._transicoes = []
        self._fechado = False
        self._arquivo = None
        self._proxima_linha = 0                 # total que dispara nova linha
        self._ultima_linha = -1
        self._ultimo_flush = 0.0
        if self.sidecar_path:
            try:
                self._arquivo = open(self.sidecar_path, "w", encoding="utf-8",
                                     newline="\n")
                self._arquivo.write(CABECALHO_TEMPO + "\n")
                self._arquivo.flush()
            except OSError as exc:
                print(f"[taxa] AVISO: sidecar de tempo desligado ({exc})",
                      flush=True)
                self._arquivo = None
                self.sidecar_path = None

    # ------------------------------------------------------------ entrada
    def update(self, n_amostras, t_mono=None):
        """Registra um bloco de ``n_amostras`` que chegou em ``t_mono``."""
        t = time.monotonic() if t_mono is None else float(t_mono)
        n = int(n_amostras)
        with self._lock:
            if self._fechado:
                return self.estado
            if self._t0 is None:
                if n <= 0:
                    return self.estado
                # o 1o bloco cobre o intervalo ANTERIOR a sua chegada
                self._t0 = t - n / self.fs_nominal
                self._t = self._t0
                self._janela.append((self._t0, 0))
            if self.estado != OK:
                self.tempo_fora_ok_s += max(0.0, t - self._t)
            self._t = max(t, self._t)
            self.total += n
            if n > 0:
                self._t_amostra = self._t
            self.atraso_s = (self._t - self._t0) - self.total / self.fs_nominal
            self.atraso_max_s = max(self.atraso_max_s, self.atraso_s)
            self._atualizar_janela()
            if n > 0 and self.total >= self._proxima_linha:
                self._gravar_linha()
            return self.estado

    def avaliar(self, t_mono=None):
        """Reavalia sem amostras novas (fonte parada tambem derruba a taxa)."""
        return self.update(0, t_mono)

    def _atualizar_janela(self):
        janela = self._janela
        janela.append((self._t, self.total))
        limite = self._t - self.janela_s
        while len(janela) > 2 and janela[1][0] <= limite:
            janela.popleft()
        t_ref, n_ref = janela[0]
        if t_ref > limite or self._t <= t_ref:
            return                              # janela ainda nao encheu
        taxa = (self.total - n_ref) / (self._t - t_ref)
        self.taxa_janela_hz = taxa
        self.taxa_min_hz = (taxa if self.taxa_min_hz is None
                            else min(self.taxa_min_hz, taxa))
        self.taxa_max_hz = (taxa if self.taxa_max_hz is None
                            else max(self.taxa_max_hz, taxa))
        self._transitar(self._novo_estado(taxa / self.fs_nominal))

    def _novo_estado(self, razao):
        volta_aviso = self.alerta + self.histerese
        volta_ok = self.aviso + self.histerese
        if razao < self.alerta:
            return ALERTA
        if self.estado == OK:
            return AVISO if razao < self.aviso else OK
        if razao >= volta_ok:
            return OK
        if self.estado == ALERTA and razao < volta_aviso:
            return ALERTA
        return AVISO

    def _transitar(self, novo):
        if _GRAVIDADE[novo] < _GRAVIDADE[self.estado]:
            if self._melhora_desde is None:
                self._melhora_desde = self._t
            if self._t - self._melhora_desde < self.recuperacao_s:
                return
        self._melhora_desde = None
        if novo == self.estado:
            return
        anterior, self.estado = self.estado, novo
        if novo == AVISO and anterior == OK:
            self.n_avisos += 1
        elif novo == ALERTA:
            self.n_alertas += 1
        self._transicoes.append({
            "de": anterior, "para": novo, "monotonic_s": round(self._t, 6),
            "amostras": self.total,
            "taxa_janela_hz": round(self.taxa_janela_hz, 1),
            "atraso_s": round(self.atraso_s, 3)})

    # -------------------------------------------------------------- saida
    def consumir_transicoes(self):
        """Transicoes de estado ainda nao tratadas (cada uma sai uma vez)."""
        with self._lock:
            saida, self._transicoes = self._transicoes, []
            return saida

    def instantaneo(self):
        """(estado, taxa em janela ou None, atraso_s) coerentes entre si."""
        with self._lock:
            return self.estado, self.taxa_janela_hz, self.atraso_s

    def _gravar_linha(self):
        self._proxima_linha = (
            (self.total // self.passo_amostras) + 1) * self.passo_amostras
        if self._arquivo is None:
            return
        taxa = ("nan" if self.taxa_janela_hz is None
                else f"{self.taxa_janela_hz:.2f}")
        try:
            self._arquivo.write(f"{self.total - 1},{self._t_amostra:.6f},"
                                f"{taxa},{self.atraso_s:.4f}\n")
            self._ultima_linha = self.total - 1
            if self._t - self._ultimo_flush >= self.flush_s:
                self._arquivo.flush()
                self._ultimo_flush = self._t
        except (OSError, ValueError) as exc:
            print(f"[taxa] AVISO: sidecar de tempo parou ({exc})", flush=True)
            self._arquivo = None

    def resumo(self):
        """Bloco ``taxa_efetiva`` do ``*_eventos.json``."""
        with self._lock:
            return self._resumo()

    def _resumo(self):
        duracao = 0.0
        if self._t0 is not None:
            # ate' a ultima avaliacao: uma fonte que parou no fim conta
            duracao = self._t - self._t0
        media = self.total / duracao if duracao > 0 else None
        atraso_final = duracao - self.total / self.fs_nominal
        if media is None:
            veredito = "SEM DADOS"
        elif (media < VEREDITO_FRACAO_MINIMA * self.fs_nominal
              or atraso_final > VEREDITO_ATRASO_MAX_S or self.n_alertas):
            veredito = "REPROVADA"
        elif self.n_avisos:
            veredito = "ATENCAO"
        else:
            veredito = "OK"

        def arred(valor, casas=2):
            return None if valor is None else round(valor, casas)

        return {
            "fs_nominal": self.fs_nominal,
            "fs_efetivo_medio": arred(media),
            "amostras": self.total,
            "duracao_s": round(duracao, 3),
            "janela_s": self.janela_s,
            "taxa_janela_min_hz": arred(self.taxa_min_hz),
            "taxa_janela_max_hz": arred(self.taxa_max_hz),
            "atraso_final_s": round(atraso_final, 3),
            "atraso_max_s": round(self.atraso_max_s, 3),
            "n_avisos": self.n_avisos,
            "n_alertas": self.n_alertas,
            "tempo_fora_do_ok_s": round(self.tempo_fora_ok_s, 1),
            "estado_final": self.estado,
            "veredito": veredito,
            "sidecar_tempo": self.sidecar_path,
            "nota": ("atraso_s = relogio decorrido - amostras/fs_nominal "
                     "(positivo = faltam amostras). Relogio de PROCESSAMENTO "
                     "no PC; a coluna Time do CSV e' nominal."),
        }

    def fechar(self):
        """Fecha o sidecar e congela os numeros (idempotente)."""
        with self._lock:
            if not self._fechado:
                self._fechado = True
                if self._arquivo is not None:
                    if self.total and self._ultima_linha != self.total - 1:
                        self._gravar_linha()
                    try:
                        if self._arquivo is not None:
                            self._arquivo.close()
                    except OSError:
                        pass
                    self._arquivo = None
            return self._resumo()
