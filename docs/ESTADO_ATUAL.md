# Estado atual do projeto

**Última atualização:** 01/12/2026 [Claude + DeepSeek]
**Regra:** uma página. Quem terminar uma tarefa atualiza este arquivo
(ver `AGENTS.md`). Detalhes ficam nos relatórios e no histórico.

## Em andamento

| Tarefa | Agente | Branch | Desde |
|---|---|---|---|
| Organizar biblioteca Citavi → `docs/literature/` | Claude | — | 01/12/2026 |
| Teste de aquisição do protocolo 4x4x4x2 (vídeo + ATHENA + palma) | DeepSeek/usuário | main | 01/12/2026 |
| Correções do paradigma pós-teste (bipes de fim, contagem de retomada, baseline OA→OF, impedância com nomes) — **aplicado, falta validar na bancada** | Claude | `claude/correcoes-paradigma-0112` | 01/12/2026 |

## Resumo em uma frase

O trial 4x4x4x2 está pronto para teste de bancada: ground truth multicam
(aux0/aux1) com gate ATHENA, gravação opcional de vídeo das 3 vistas e pausa
indefinida; ainda não há sessão real com EEG 32 canais + pose.


## O que está validado

| Frente | Resultado | Fonte |
|---|---|---|
| Classificação L/R no piloto (3 canais, 120 trials) | FBCSP BA 0,908; pré-cue 0,462; ME 0,783; MI 0,892; p≈0,01 | `docs/validation/HISTORICO_TESTES_20261125.md` |
| ERD/ERS da MI | beta baixo 13–20 Hz: −18% a −24% em C3/C4/Cz | `docs/validation/ERD_ERS_MI_20261127.md` |
| WAY-EEG-GAL (ME, regressão within) | Ridge PCC 0,21–0,38 por alvo | `docs/validation/WAY_GAL_FINAL_20261126.md` |
| Ground truth par aux0/aux1 | erro 1,79 cm em 0,5 m; CV rigidez 2,2% | `docs/validation/MULTICAM_VALIDATION_20261130.md` |
| Gate ATHENA de lateralidade | pares válidos 23% → 77%; 0 swaps; 73/73 checks | `docs/validation/LATERALIDADE_ATHENA_20261130.md` |
| Preflight de aquisição (30/11) | aux0 1,70 px; aux1 1,32 px; Kinect 41,6 fps | `docs/validation/MULTICAM_PARADIGM_20261130.md` |
| Gravação de vídeo no trial | Kinect RGB + aux0/aux1 + timestamps; meta lido pelo `handmvnet_video_process` (teste local OK) | `docs/guias/RUNBOOK_AQUISICAO_4X4X4X2.md` |
| Pausa entre blocos | indeterminada até ESPAÇO (`--pausa-bloco-sec 0`); depois do ESPAÇO, contagem 5-4-3-2-1 (01/12, falta validar na bancada) | `src/mestradopy/core/eeg_motor_paradigm.py` |
| Fase de sincronização | 3 palmas (785; EEG+vídeo+IMU); analisador criado, **ainda não validado em sessão** | `src/mestradopy/tools/analisa_sincronia_palma.py` |
| Sessão teste 01/12 (3 eletrodos) | 100 trials; 3 vídeos; par aux0/aux1 **45%** na ME; 31/100 trials com par <20%; enquadramento/oclusão; palma no vídeo ±31 ms | `docs/validation/SESSAO_TESTE_3ELETRODOS_20261201.md` |
| Avaliação independente da sessão 01/12 | 6,2 Hz = laço serial de tracking (não as câmeras); mão do cue visível nas 2 auxiliares em 75% da ME, <1% perto da borda; **calibração estéreo inválida no dia** (reprojeção do par 23,7 px); **0/100 trials com IMU** (esquerdo não lido, direito caiu aos 478 s); yaw +4,5°/min. Sessão = teste técnico, não ground truth | `docs/validation/AVALIACAO_INDEPENDENTE_SESSAO_151734_20261201.md` |
| IMUs das duas mãos (01/12) | portas 4210=direita / 4211=esquerda; ~54–62 Hz; jitter 6–8 ms; idade <0,02 s; ambos recebendo | `tools/teste_imu_dois_esp32.py` + `tools/diagnostico_hotspot.py` |

## Resultados negativos (registrar na tese)

- Transferência BCIC 2b → piloto: ≈ acaso em todos os métodos.
- BCIC 2b: FBCSP 0,679, EEGCCT 0,641, CIACNet 0,699 (nenhum ≥ 0,70).
- WAY-EEG-GAL: EEGNet within PCC 0,167 (< Ridge 0,234); LOSO negativo.

## Pendências conhecidas

1. Primeira sessão real do protocolo 2.2-pose-4x4x4x2 (100 trials, 4 classes).
   Teste de 01/12 concluído, mas a qualidade multicam foi baixa na ME (par 45%;
   31/100 trials com par <20%); refazer com as câmeras reposicionadas.
2. Registrar EMG para descartar contaminação muscular no FBCSP.
3. Implementar SAND-Pose (`pose_dataset.py`, `sand_pose_model.py`,
   `sand_pose_treino.py`, testes) — especificado, não implementado.
4. CIACNet no piloto: conferir o vazamento treino/teste já corrigido e
   reproduzir o resultado antes de usar na tese.
5. Repetir o protocolo de 0,5 m 3–5 vezes com o gate ATHENA; validar
   orientação e abertura.
6. Ruído de 60 Hz (84–99 µV no desktop): terra/referência; operar na bateria.
7. Confirmar status do CEP (prazo de submissão era 19/11/2026 para a reunião de
   07/12/2026) — perguntar ao usuário. **Sem CEP, não coletar participante.**
8. Congelar a duração ME/MI: o cronograma fala em 8 s; o runbook vigente usa
   4 s + 4 s.
9. Higiene: `tools/roda_testes.py` com caminhos antigos; laudo pós-sessão
   consolidado ainda pendente.
10. Validar a fase de 3 palmas (marcador 785) na primeira sessão: conferir
    offset EEG↔IMU e EEG↔frame de vídeo com
    `tools/analisa_sincronia_palma.py`.
11. Verificar o FPS **real** dos vídeos na primeira sessão; `--video-fps` é
    nominal e a gravação ocorre no ritmo do tracking. Se ficar <10 Hz, avaliar
    captura dedicada a 30 Hz para o ground truth final.
12. Decidir se o vídeo de hoje fica ligado na sessão completa ou só no teste
    reduzido (CPU/IO e espaço em disco).
13. Próxima sessão: `--imu-portas 4210,4211` (sem isso o IMU esquerdo não é
    lido) e alarme de pacote; recalibrar aux0, aux1 e o par entre elas com QC
    de reprojeção em mãos; usar o RGB do Kinect como 3ª vista; separar captura
    a 30 fps do processamento (ver avaliação independente de 01/12).
13b. Confirmar fisicamente o lado das luvas (mover só a direita/depois só a
    esquerda em `tools/teste_imu_dois_esp32.py`); as portas 4210/4211 estão
    corretas no software, mas o hardware pode estar trocado.
14. Reposicionar as auxiliares: a aux1 atual corta a mão/bola no bordo inferior
    e a aux0 fica muito lateral; subir/afastar, garantir margem no workspace e
    recalibrar o stereo antes da próxima sessão.
15. Investigar o IMU na palma: o vídeo alinhou ±31 ms ao marcador, mas o pico
    de |acc| escolhido ficou +610/+719 ms; não usar o IMU como sincronismo até
    entender montagem/eixo/transiente.
16. Validar na bancada as correções de 01/12 do paradigma: bipe grave no fim da
    ME/MI, contagem 5-4-3-2-1 após a pausa entre blocos e após C, baseline
    OA→OF sem repouso ativo, painel de impedância com nomes (conferir que
    Cz = Ch16 na montagem do g.Nautilus) e `--canais-ativos C3,Cz,C4`.

## Próximos passos (ordem sugerida)

1. Biblioteca Citavi → `docs/literature/` (artigos de arquitetura/rede neural).
   Arquitetura consolidada (proposta, 01/12): `docs/ARQUITETURA_SAND_POSE_CONSOLIDADA.md`;
   próximo passo de rede = gates E1/E3 no WAY-EEG-GAL antes de implementar o SAND-Pose.
2. Sessão real 4x4x4x2 + QC (`docs/guias/RUNBOOK_AQUISICAO_4X4X4X2.md`).
3. SAND-Pose com dados sintéticos, depois com a sessão real.
