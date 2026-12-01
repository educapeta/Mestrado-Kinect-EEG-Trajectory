# Registro de decisões

Uma linha por decisão tomada com o usuário. Mais recente no topo.
Formato: data · decisão · motivo · origem (agente / documento).
Decisões anteriores a 01/12/2026 foram reconstruídas do histórico e dos docs.

| Data | Decisão | Motivo | Origem |
|---|---|---|---|
| 01/12/2026 | Memória compartilhada entre agentes: `AGENTS.md` + `CLAUDE.md` na raiz, `docs/ESTADO_ATUAL.md`, `docs/DECISOES.md`, histórico append-only com tag do agente, um branch por agente | trabalho em paralelo no DeepSeek Harness e no Claude | Claude, pedido do usuário |
| 01/12/2026 | Gerenciador de referências = Citavi (só leitura do `.ctv6`) | evitar corromper a biblioteca | `docs/literature/FLUXO_CITAVI_E_MATRIZ.md` |
| 30/11/2026 | Par aux0/aux1 vira fonte primária do ground truth; Kinect+aux e depth são fallback | CV de rigidez 2,2% vs 12,1% do Kinect | `docs/validation/MULTICAM_PARADIGM_20261130.md` |
| 30/11/2026 | HandMvNet não é fonte primária; fica como comparação offline | erro sintético 121 mm, latência 15,8 s | `docs/validation/HANDMVNET_CHECKPOINT_20261130.md` |
| 27/11/2026 | Protocolo 2.2-pose-4x4x4x2: ME 4 s, pausa 4 s, MI 4 s, pausa 2 s; 4 classes (garrafa/bola × mão); 100 trials/sessão | reduzir fadiga e duração da visita | `docs/guias/RUNBOOK_AQUISICAO_4X4X4X2.md` |
| 26/11/2026 | Validação da arquitetura no WAY-EEG-GAL = within-participant; LOSO só como referência | biomecânica e escala variam entre sujeitos | `docs/validation/WAY_GAL_FINAL_20261126.md` |
| 17/11/2026 | Reorganização em `src/`, `data/`, `outputs/`, `docs/`…; raiz limpa com checagem automática | raiz virou "garagem" | `docs/guias/MIGRACAO_ESTRUTURA.md` |
| 11/11/2026 | Não coletar dados humanos antes da aprovação do CEP; mudança substancial = novo projeto vinculado | exigência ética (CEPSH/UFSC) | HISTORICO item 185 |
| 10/11/2026 | Alvo principal = pose final/hold (xyz + 6D + abertura); velocidade auxiliar; classificação MI = baseline | pose final é menos sensível ao ritmo da MI | `docs/ESCOPO_TESE_POSE_MI.md` |
| 10/11/2026 | Avaliação principal zero-shot ME→MI + fine-tune; rótulo fraco da ME na MI só exploratório | não assumir que MI reproduz a ME | `docs/ESCOPO_TESE_POSE_MI.md` |
| 10/11/2026 | Rotação em 6D com perda geodésica; nunca MSE em Euler | continuidade da representação | `docs/SAND_POSE_ARCHITECTURE.md` |
| 21/10/2026 | Todo o desenvolvimento passa a ser feito em uma sessão principal; o histórico é o registro para os outros agentes | regra antiga de "arquivos do Cline" revogada | HISTORICO item 93 |
| 30/09/2026 | EEG gravado cru; filtros só no monitoramento; movimento em arquivo separado a 30 Hz | evitar dupla filtragem e arquivos gigantes | HISTORICO seção 8 (#1, #4) |
| 30/09/2026 | Benchmark final do online = um novo participante (o próprio usuário) | avaliação honesta do online | HISTORICO seção 8 (#6) |
