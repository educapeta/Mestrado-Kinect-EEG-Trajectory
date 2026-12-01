# Registro de decisões

Uma linha por decisão tomada com o usuário. Mais recente no topo.
Formato: data · decisão · motivo · origem (agente / documento).
Decisões anteriores a 01/12/2026 foram reconstruídas do histórico e dos docs.

| Data | Decisão | Motivo | Origem |
|---|---|---|---|
| 01/12/2026 | **FEITO** · O trial grava opcionalmente vídeo das 3 vistas (`--gravar-videos`): Kinect RGB + aux0 + aux1, timestamps por frame e `meta.json` compatível com `handmvnet_video_process` | permitir reprocessar o ground truth multicam/ATHENA offline, sem pesar no tempo real | Güths (thread), DeepSeek |
| 01/12/2026 | **FEITO** · Pausas entre blocos indeterminadas: `--pausa-bloco-sec 0` espera ESPAÇO, sem contagem | participante descansa o quanto precisar; evita bloquear a sessão por timer | Güths (thread), DeepSeek |
| 01/12/2026 | **FEITO** · Fase de sincronização com 3 palmas guiadas por BIPE, marcador EEG 785 e IMU da mão; analisador `tools/analisa_sincronia_palma.py` | provar alinhamento EEG↔vídeo↔IMU; vídeo a 10 fps só dá resolução de 100 ms, o IMU dá o offset fino | Güths (thread), DeepSeek |
| 01/12/2026 | **PROPOSTA** · Métrica principal = pose final **entre trials** (RMSE/geodésica/abertura + PCC/R² entre trials e do resíduo sobre o protótipo da classe); PCC da curva no tempo só para comparar com a literatura, sempre ao lado do baseline "template sem EEG" | r≈0,9 do SAND/M3T mede o *quando* de um gesto estereotipado; simulação sem EEG dá 0,95 | Claude, `docs/ARQUITETURA_SAND_POSE_CONSOLIDADA.md` §1 |
| 01/12/2026 | **PROPOSTA** · Encoder único pequeno (30–80 mil parâmetros), janela 2 s a 100 Hz, frente Sinc aprendível em 2 caminhos (amplitude 0,3–4 Hz + envelope μ/β 8–30 Hz), Transformer de 2–3 camadas, pooling MIL por trial; ramo longo de 8 s vira ablação | transferência para MI depende de μ/β (piloto: 12–24 Hz); poucos trials | idem §3 |
| 01/12/2026 | **PROPOSTA** (revista em §12: mistura de protótipos de pegada) · Cabeça de pose final = protótipo da classe + resíduo (P2); regressão direta (P1) como ablação; cabeças de classe (núcleo), velocidade (só ME, peso baixo), fase e domínio (opcionais) | com 4 alvos fixos a pose é quase categórica; separar o categórico do contínuo | idem §4 |
| 01/12/2026 | **PROPOSTA** · Transferência ME→MI por EA por condição + alinhamento do embedding condicionado à classe; rótulo de MI no few-shot = protótipo instruído; pose da ME do mesmo trial só exploratório | usa só rótulos que existem na MI | idem §5 |
| 01/12/2026 | **PROPOSTA** · Split dentro do sujeito por bloco/run, aninhado (validação interna separada), ME e MI do mesmo trial no mesmo fold; baselines B0–B5 obrigatórios; a rede só conta se vencer o protótipo predito pelo FBCSP | Del Pup 2025; EEGNet 0,167 < Ridge 0,234 | idem §6 |
| 01/12/2026 | **PROPOSTA** · Gate G1 antes do dado real: no WAY-EEG-GAL, E1 (template na métrica do SAND) e E3 (encoder ≥ Ridge entre trials, split por série) | evitar implementar a rede inteira sem evidência | idem §7 |
| 01/12/2026 | **Decidido pelo usuário** · A variação contínua de pose vem da **forma livre de pegar** o objeto (pinça, pela ponta, invertida…), escolhida pelo participante em cada trial; a posição do alvo não muda. **PROPOSTA decorrente:** cabeças de pegada (clusters da ME) e sinergias dos 21 landmarks, pose por mistura de protótipos de pegada + resíduo, MI instruída a imaginar a pegada recém-executada (rótulo fraco), controle de carryover na pausa ME→MI | com 4 alvos fixos a pose seria quase só classe | Güths (thread), `docs/ARQUITETURA_SAND_POSE_CONSOLIDADA.md` §12 |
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
