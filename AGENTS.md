# AGENTS.md — instruções para agentes no mestradopy

Este arquivo é lido por **todos** os agentes que trabalham neste repositório
(DeepSeek Harness, Claude, Cline ou outro). Ele é a fonte comum de regras.
O estado vivo do projeto fica em `docs/ESTADO_ATUAL.md`; as decisões, em
`docs/DECISOES.md`; o registro detalhado de iterações, em
`docs/guias/HISTORICO_ITERACOES.txt`.

Idioma: português. Usuário: Güths (mestrando; dono do projeto).

## 1. O projeto em 5 linhas

- Mestrado em BCI: decodificar a **pose contínua da mão** (posição xyz +
  rotação 6D + abertura) a partir de **EEG**.
- A **execução motora (ME)** fornece o rótulo de pose (câmeras); o modelo deve
  transferir para a **imagética motora (MI)**. Classificação L/R/repouso é
  baseline.
- Hipóteses: H1 ME→pose; H2 transferência ME→MI (maior risco); H3
  classificação MI; H4 online (opcional). Escopo: `docs/ESCOPO_TESE_POSE_MI.md`.
- Arquitetura alvo: SAND-Pose + ramo multiescala E2T
  (`docs/SAND_POSE_ARCHITECTURE.md`, `docs/ARQUITETURA_MULTIESCALA_E2T_SAND.md`).
- Hardware: g.Nautilus 32 ch @ 500 Hz (g.Pype), Kinect v2 + webcams aux0/aux1
  (par aux = ground truth primário), IMUs ESP32/MPU6050.

## 2. Antes de começar qualquer tarefa

1. Ler `docs/ESTADO_ATUAL.md` (o que está validado, o que está em andamento e
   com quem).
2. `git pull` na `main`; criar branch próprio: `claude/<tarefa>`,
   `deepseek/<tarefa>`, etc.
3. Marcar a tarefa em "Em andamento" no `docs/ESTADO_ATUAL.md`
   (agente, branch, data).
4. Se a tarefa toca um dos arquivos centrais abaixo, conferir que nenhum outro
   agente está com ele em andamento:
   - `src/mestradopy/core/eeg_motor_paradigm.py`
   - `src/mestradopy/core/kinect_imu_groundtruth.py`
   - `src/mestradopy/core/stereo_calibration.py`
   - `firmware/`

## 3. Ao terminar

1. Relatório com números em `docs/validation/<TEMA>_<AAAAMMDD>.md` quando
   houver resultado.
2. Uma entrada nova no fim de `docs/guias/HISTORICO_ITERACOES.txt`:
   `ITEM <n> (<dd/mm/aaaa>) [<agente>] - <título>`, no formato
   PROBLEMA -> EVIDÊNCIA -> CAUSA RAIZ -> SOLUÇÃO (ou FEITO/PENDENTE).
   Append-only: nunca reescrever itens antigos.
3. Decisão tomada com o usuário → uma linha em `docs/DECISOES.md`.
4. Atualizar `docs/ESTADO_ATUAL.md` (tirar de "Em andamento", ajustar
   "Próximos passos").
5. Commit no branch próprio; merge na `main` só com o ok do usuário.

## 4. Ambiente

- Windows, PowerShell. Python **sempre** `.\.venv\Scripts\python.exe` (3.11.9).
  Existem duas instalações de `gtec_gds`; só a do `.venv` funciona.
- GPU: Intel XPU (`torch 2.14.0+xpu`), sem CUDA.
- PYTHONPATH para comandos diretos (os scripts em `scripts/` já definem):

```powershell
$env:PYTHONPATH = "$PWD\src\mestradopy;$PWD\src\mestradopy\core;$PWD\src\mestradopy\tools;$PWD\src\mestradopy\eeg;$PWD\src\mestradopy\vision;$PWD\src\mestradopy\acquisition"
```

## 5. Regras do repositório (do README)

- A raiz só aceita os itens listados em `tests/manual/test_estrutura_raiz.py`.
  Rodar `scripts\verificar_raiz.ps1` antes de commitar.
- Saídas sempre em `outputs/<area>/<experimento>/`; dados e caches em `data/`
  (não versionados); calibrações em `configs/calibracao/`.
- Código novo em `src/mestradopy/` ou `scripts/`; relatórios em
  `docs/validation/`; literatura em `docs/literature/`.
- `archive/` não se apaga sem revisão do usuário.

## 6. O que nunca fazer

- Coletar dados de participantes antes da aprovação do CEP.
- Escrever no banco do Citavi (`*.ctv6`) ou mover PDFs da pasta do Citavi;
  só leitura com o Citavi fechado (`docs/literature/FLUXO_CITAVI_E_MATRIZ.md`).
- Commitar PDFs, dados brutos, chaves de API ou tokens.
- Reportar métrica sem o protocolo de split (por trial, por sessão, LOSO) e sem
  baseline; janelas de um mesmo trial não são amostras independentes.
- Chamar a trajetória da ME de "ground truth da MI".
- Apagar ou "consertar" resultado negativo: registrar como negativo.

## 7. Onde está cada coisa

| Assunto | Arquivo |
|---|---|
| Estado atual e próximos passos | `docs/ESTADO_ATUAL.md` |
| Decisões | `docs/DECISOES.md` |
| Histórico detalhado (itens 1–n) | `docs/guias/HISTORICO_ITERACOES.txt` |
| Mapa do código | `docs/MAPA_ESSENCIAIS_EEG.md` |
| Testes e resultados EEG | `docs/validation/HISTORICO_TESTES_20261125.md` |
| Runbook de aquisição vigente | `docs/guias/RUNBOOK_AQUISICAO_4X4X4X2.md` |
| Cronograma e gates | `docs/CRONOGRAMA_6_MESES.md` |
| Literatura | `docs/literature/INDICE.md` |
| Tese LaTeX (fora do repo) | `C:\Users\Usuario\OneDrive\Desktop\Mestrado_Projeto\Tese_Latex_Agente` |
