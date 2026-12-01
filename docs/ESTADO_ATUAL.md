# Estado atual do projeto

**Última atualização:** 01/12/2026 [Claude]
**Regra:** uma página. Quem terminar uma tarefa atualiza este arquivo
(ver `AGENTS.md`). Detalhes ficam nos relatórios e no histórico.

## Em andamento

| Tarefa | Agente | Branch | Desde |
|---|---|---|---|
| Organizar biblioteca Citavi → `docs/literature/` | Claude | — | 01/12/2026 |

## Resumo em uma frase

Aquisição e ground truth prontos para coletar no protocolo 4x4x4x2, mas ainda
não há nenhuma sessão real com EEG 32 canais + pose; nenhuma rede de pose foi
validada.

## O que está validado

| Frente | Resultado | Fonte |
|---|---|---|
| Classificação L/R no piloto (3 canais, 120 trials) | FBCSP BA 0,908; pré-cue 0,462; ME 0,783; MI 0,892; p≈0,01 | `docs/validation/HISTORICO_TESTES_20261125.md` |
| ERD/ERS da MI | beta baixo 13–20 Hz: −18% a −24% em C3/C4/Cz | `docs/validation/ERD_ERS_MI_20261127.md` |
| WAY-EEG-GAL (ME, regressão within) | Ridge PCC 0,21–0,38 por alvo | `docs/validation/WAY_GAL_FINAL_20261126.md` |
| Ground truth par aux0/aux1 | erro 1,79 cm em 0,5 m; CV rigidez 2,2% | `docs/validation/MULTICAM_VALIDATION_20261130.md` |
| Gate ATHENA de lateralidade | pares válidos 23% → 77%; 0 swaps; 73/73 checks | `docs/validation/LATERALIDADE_ATHENA_20261130.md` |
| Preflight de aquisição (30/11) | aux0 1,70 px; aux1 1,32 px; Kinect 41,6 fps | `docs/validation/MULTICAM_PARADIGM_20261130.md` |

## Resultados negativos (registrar na tese)

- Transferência BCIC 2b → piloto: ≈ acaso em todos os métodos.
- BCIC 2b: FBCSP 0,679, EEGCCT 0,641, CIACNet 0,699 (nenhum ≥ 0,70).
- WAY-EEG-GAL: EEGNet within PCC 0,167 (< Ridge 0,234); LOSO negativo.

## Pendências conhecidas

1. Primeira sessão real do protocolo 2.2-pose-4x4x4x2 (100 trials, 4 classes).
2. Registrar EMG para descartar contaminação muscular no FBCSP.
3. Implementar SAND-Pose (`pose_dataset.py`, `sand_pose_model.py`,
   `sand_pose_treino.py`, testes) — especificado, não implementado.
4. Corrigir bug do CIACNet no piloto (`finetune.py` usa o fold de treino como
   teste) e rodar de novo.
5. Repetir o protocolo de 0,5 m 3–5 vezes com o gate ATHENA; validar
   orientação e abertura.
6. Ruído de 60 Hz (84–99 µV no desktop): terra/referência; operar na bateria.
7. Confirmar status do CEP (prazo de submissão era 19/11/2026 para a reunião de
   07/12/2026) — perguntar ao usuário.
8. Congelar a duração ME/MI: o cronograma fala em 8 s; o runbook vigente usa
   4 s + 4 s.
9. Higiene: `tools/roda_testes.py` com caminhos antigos; laudo pós-sessão
   consolidado ainda pendente.

## Próximos passos (ordem sugerida)

1. Biblioteca Citavi → `docs/literature/` (artigos de arquitetura/rede neural).
2. Sessão real 4x4x4x2 + QC (`docs/guias/RUNBOOK_AQUISICAO_4X4X4X2.md`).
3. SAND-Pose com dados sintéticos, depois com a sessão real.
