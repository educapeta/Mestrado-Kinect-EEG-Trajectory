"""Pausa do experimentador (P / Num0) e palmas com aviso -- piloto de 02/12/2026.

Casos:
1. P durante a ME: a trial e' interrompida (796 motivo=pausa) e a pausa (786)
   fica parada ate' o ESPACO; nada roda sozinho;
2. ESPACO dentro do dwell e' ignorado; ESPACO novo fecha a pausa (787), roda a
   contagem 5-4-3-2-1 e REPETE a mesma trial (768 com o mesmo numero);
3. P de novo com a pausa ativa = retomar;
4. P na pausa pos-MI: nada descartado (sem 796); a pausa entra antes da
   proxima trial e ela roda depois;
5. P durante a pausa entre blocos / fora de trial e' ignorado;
6. palmas: tela de instrucao espera o ESPACO; depois contagem 3-2-1 e so'
   entao o 785 + bipe; 3 palmas e segue para a origem;
7. teclado numerico: VK de Num0/1/2 e P definidos no hotkeys.
"""
from __future__ import annotations

import sys

sys.path.insert(0, ".")

import eeg_motor_paradigm as p  # noqa: E402
import hotkeys  # noqa: E402

TRIALS = [{"objeto": o, "mao": m, "condicao": f"{o}_{m}"}
          for o, m in (("garrafa", "direita"), ("bola", "esquerda"),
                       ("garrafa", "esquerda"), ("bola", "direita"))]


class Relogio:
    def __init__(self):
        self.agora = 1000.0

    def monotonic(self):
        return self.agora

    def __getattr__(self, nome):          # strftime etc.
        import time
        return getattr(time, nome)


RELOGIO = Relogio()


class Janela:
    def __init__(self):
        self.chamadas = []

    def __getattr__(self, nome):
        def f(*a, **k):
            self.chamadas.append((nome,) + a)
        return f

    def ultima_msg(self):
        msgs = [c[1] for c in self.chamadas if c[0] == "show_message"]
        return msgs[-1] if msgs else ""


class Ctl(p._ParadigmController):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.eventos = []
        self.fila = []

    def _schedule(self, delay_ms, fn):
        gen = self._generation
        self.fila.append((gen, fn))

    def _emit(self, code, **extra):
        self.eventos.append((code, extra))

    def roda(self, n=200):
        """Roda os agendamentos pendentes (respeitando a geracao)."""
        for _ in range(n):
            if not self.fila:
                return
            gen, fn = self.fila.pop(0)
            if gen == self._generation:
                fn()

    def codigos(self):
        return [c for c, _ in self.eventos]


def novo(por_bloco=2):
    janela = Janela()
    c = Ctl(window=janela, marker_queue=None, state=p.SharedState(),
            config={"trials": TRIALS, "home_sec": 2.0, "me_sec": 4.0,
                    "video_sec": 4.0, "mi_sec": 4.0, "pos_mi_sec": 2.0,
                    "trials_por_bloco": por_bloco, "blocos": 2,
                    "pausa_bloco_sec": 0, "contagem": 0,
                    "contagem_retomada": 2, "olhos_abertos": 0.0,
                    "olhos_fechados": 0.0, "repouso_ativo": 0.0,
                    "preparacao": False, "priming_dir": "",
                    "salvar_priming": False, "on_session_start": None})
    return c, janela


p.time = RELOGIO
_beeps = []
p._beep_async = lambda *a, **k: _beeps.append(a)

# 1) P durante a ME -------------------------------------------------------
c, j = novo()
c._run_trial(0)
c.fila.clear()
c._state.set_phase(p.PHASE_ME, cue="garrafa_direita")
c.pause_trial()
cods = c.codigos()
assert p.CODE_TRIAL_CANCEL in cods and p.CODE_EXP_PAUSE_START in cods, cods
cancel = dict(c.eventos)[p.CODE_TRIAL_CANCEL]
assert cancel["motivo"] == "pausa" and cancel["trial"] == 1, cancel
assert c._pausa_exp_ativa and c._pause_on_end is not None
c.roda(20)                       # ticks da tela de pausa: nada inicia
assert p.CODE_EXP_PAUSE_END not in c.codigos()
assert "PAUSA" in j.ultima_msg(), j.ultima_msg()
print("1) OK: P na ME -> 796(pausa) + 786, sessao parada")

# 2) ESPACO no dwell ignorado; ESPACO novo retoma e REPETE a trial ----------
RELOGIO.agora += 0.1
c.skip()
c.roda(5)
assert p.CODE_EXP_PAUSE_END not in c.codigos(), "dwell nao respeitado"
RELOGIO.agora += 1.0
c.skip()
c.roda(50)
assert p.CODE_EXP_PAUSE_END in c.codigos(), c.codigos()
trials_768 = [e for code, e in c.eventos if code == p.CODE_TRIAL]
assert [e["trial"] for e in trials_768][:2] == [1, 1], trials_768
assert not c._pausa_exp_ativa
print("2) OK: ESPACO retoma (787) e a trial 1 e' REPETIDA")

# 3) P de novo com a pausa ativa = retomar --------------------------------
c, j = novo()
c._run_trial(1)
c.fila.clear()
c._state.set_phase(p.PHASE_MI, cue="bola_esquerda")
c.pause_trial()
RELOGIO.agora += 1.0
c.pause_trial()                  # P de novo
c.roda(50)
assert p.CODE_EXP_PAUSE_END in c.codigos()
assert [e["trial"] for code, e in c.eventos if code == p.CODE_TRIAL][:2] == [2, 2]
print("3) OK: P com a pausa ativa retoma")

# 4) P na pausa pos-MI: nada descartado -----------------------------------
c, j = novo(por_bloco=4)
c._run_trial(0)
c.fila.clear()
c._end_mi()                      # entra na pausa pos-MI
assert c._em_pos_mi
RELOGIO.agora += 1.0
c.pause_trial()
assert c._pausa_pedida and p.CODE_TRIAL_CANCEL not in c.codigos()
c.roda(3)                        # fim da pausa pos-MI -> pausa do experimentador
assert p.CODE_EXP_PAUSE_START in c.codigos(), c.codigos()
assert p.CODE_TRIAL_CANCEL not in c.codigos()
RELOGIO.agora += 1.0
c.skip()
c.roda(50)
assert [e["trial"] for code, e in c.eventos if code == p.CODE_TRIAL][:2] == [1, 2]
print("4) OK: P no pos-MI -> pausa antes da trial 2, sem descarte")

# 5) ignorado na pausa entre blocos e fora de trial ------------------------
c, j = novo()
c._run_trial(1)
c.fila.clear()
c._end_block(2)
n = len(c.eventos)
RELOGIO.agora += 1.0
c.pause_trial()
assert len(c.eventos) == n and not c._pausa_exp_ativa
c2, _ = novo()
c2._state.set_phase(p.PHASE_ORIGIN)
RELOGIO.agora += 1.0
c2.pause_trial()
assert not c2.eventos and not c2._pausa_exp_ativa
print("5) OK: P ignorado na pausa entre blocos e na origem")

# 6) palmas ----------------------------------------------------------------
c, j = novo()
c._origin_calibration = lambda: c.eventos.append(("ORIGEM", {}))
_beeps.clear()
c._sync_palma_start()
c.roda(20)
assert p.CODE_SYNC_CLAP not in c.codigos(), "palma antes do ESPACO"
assert "PALMAS" in j.ultima_msg(), j.ultima_msg()
c.skip()
c.roda(200)
palmas = [e for code, e in c.eventos if code == p.CODE_SYNC_CLAP]
assert [e["indice"] for e in palmas] == [1, 2, 3], palmas
contagens = [ch for ch in j.chamadas if ch[0] == "show_countdown"]
assert len(contagens) == 9, len(contagens)      # 3-2-1 antes de cada palma
assert len(_beeps) == 3 and c.codigos()[-1] == "ORIGEM"
print("6) OK: instrucao + ESPACO, contagem 3-2-1 antes de cada um dos 3 BIPES")

# 7) teclas -----------------------------------------------------------------
assert (hotkeys.VK_P, hotkeys.VK_NUMPAD0, hotkeys.VK_NUMPAD1,
        hotkeys.VK_NUMPAD2) == (0x50, 0x60, 0x61, 0x62)
print("7) OK: VK de P e Num0/1/2")

print("PAUSA_EXPERIMENTADOR_OK: 7/7 casos")
sys.exit(0)
