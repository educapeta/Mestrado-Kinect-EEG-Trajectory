# SAND-Pose — arquitetura consolidada (proposta)

**Data:** 01/12/2026 (rev. 3) · **Agente:** Claude · **Status:** PROPOSTA (nada implementado)

> **Leia primeiro a seção 13 (rev. 3).** Ela incorpora o objetivo como o Güths o
> definiu (e já tinha discutido com o DeepSeek Harness, sessão `4b09cbf0`,
> 23–24/11/2026): **regredir a pose da mão no espaço**. Os alvos são a
> lateralidade (classe), a velocidade xyz do dorso (integrada em trajetória), a
> pose final do hold-lift (xyz + roll/pitch/yaw) e a abertura do atuador, com a
> pose final servindo de âncora para a velocidade integrada. Pegada livre e
> posição de colocação na mesa **enriquecem o dataset, não são alvos**. A seção
> 13 prevalece sobre as seções 4 e 12 (cabeças de objeto, de tipo de pegada e de
> sinergias e "protótipo + resíduo" deixam de ser núcleo). As seções 1–3 e 5–8
> continuam valendo onde não houver conflito.

**Substitui como referência principal:** `docs/SAND_POSE_ARCHITECTURE.md` (spec de
tensores/treino, continua válida no que não conflitar) e
`docs/ARQUITETURA_MULTIESCALA_E2T_SAND.md` (o ramo longo vira ablação opcional).

---

## 0. Resumo em 10 linhas

1. **Os r≈0,9 da literatura e o nosso PCC 0,23 medem coisas diferentes.** SAND,
   M3T e E2T correlacionam a *curva no tempo* de um movimento estereotipado; o
   nosso Ridge correlaciona a *variação entre trials* do deslocamento final. Uma
   simulação sem EEG nenhum (só a trajetória média) dá r = 0,95–0,97 na métrica
   deles (seção 1.2). A diferença é de estimando, e só em parte de vazamento.
2. **Encoder único, pequeno (~30–80 mil parâmetros)**, com frente espectral de
   dois caminhos: potenciais lentos (0,3–4 Hz, base do SAND/M3T) e envelope dos
   ritmos sensório-motores (8–30 Hz, ERD/ERS). O segundo é o que tem chance de
   sobreviver na MI (no nosso piloto a MI é decodificada em 12–24 Hz, não em
   8–12 Hz nem em <4 Hz).
3. **Uma janela de entrada (2 s, 100 Hz), um encoder compartilhado**; a predição
   por trial sai de *pooling por atenção* sobre várias janelas da mesma fase
   (MIL). O ramo longo de 8 s deixa de ser núcleo.
4. **Cabeça principal = pose final por "protótipo + resíduo"**: o modelo escolhe
   (suavemente) entre as poses médias das classes e soma um resíduo pequeno.
   Isso torna explícito o que de fato é contínuo no nosso protocolo de 4 alvos.
5. **Cabeças auxiliares:** velocidade (só ME, peso baixo), classificação
   (mão × objeto), fase do movimento (opcional).
6. **Transferência ME→MI por alinhamento condicionado à classe**: a MI tem rótulo
   de classe; puxamos o embedding da MI da classe k para o centróide da ME da
   classe k. A cabeça de pose, treinada na ME, passa a valer na MI.
7. **Avaliação:** dentro do sujeito, split por **bloco/run** (ME e MI do mesmo
   trial sempre no mesmo fold), validação aninhada para early stopping, toda
   normalização ajustada só no treino (Del Pup 2025).
8. **Baselines obrigatórios:** média do treino, protótipo de classe (oráculo e
   predito), Ridge, FBCSP→protótipo, EEGNet. A rede só é contribuição se vencer
   o protótipo predito pelo FBCSP.
9. **Gate antes do dado real:** no WAY-EEG-GAL, (a) reproduzir a métrica do SAND
   com o baseline de template e (b) mostrar o encoder ≥ Ridge na métrica por
   trial. Sem isso, a tese usa Ridge/FBCSP + cabeça pequena, e a contribuição
   passa a ser a formulação e a avaliação, não a rede.
10. **Fonte da variação contínua (decidido na rev. 2):** o participante escolhe
    livremente a forma de pegar (pinça, pela ponta, invertida…). Isso cria
    variação real de trajetória, rotação e dos 21 landmarks dentro de cada classe,
    e muda as cabeças e a avaliação (seção 12).

---

## 1. Por que os números da literatura não são comparáveis com os nossos

### 1.1. O que cada trabalho mede de fato

| Trabalho | Dado | Split | Métrica | Pontos de atenção |
|---|---|---|---|---|
| **SAND** (Fu 2026) | WAY-EEG-GAL, 12 suj., P4 (dorso da mão), 100 Hz, T=960 (9,6 s) | "5-fold", sem dizer por trial ou por série | PCC da curva xyz no tempo: 0,96/0,95/0,93 | min-max de EEG **e** cinemática por canal (sem dizer se só no treino); ICA+ICLabel ≥0,90; filtro 0,1–40 Hz; 59.785 parâmetros |
| **M3T** (Zhu 2026) | WAY-EEG-GAL, 18 canais, 0,5–12 Hz, 100 Hz; janelas de 5 s com stride 1 s no **fluxo contínuo** | por **sessão** (8 treino / 1 teste) e leave-one-session-out | PCC da curva concatenada: 0,88/0,88/0,87 | cinemática passa-baixa 2 Hz zero-fase; min-max; **sessões com PCC negativo foram excluídas da média** (P2, P5, P11); 337 mil parâmetros |
| **E2T** (Kwon 2026) | próprio, 12 suj., 64 canais, 500 Hz; ME 8 s + MI 8 s; 4 direções | por sujeito; folds não detalhados | CC da **velocidade** no tempo: ME 0,77, MI 0,71 | rótulo da MI = velocidade da ME **do mesmo trial**; 4 tarefas com direções distintas; leave-one-task-out cai para 0,47–0,55 e foi feito só nos 6 melhores sujeitos |
| **MTRT** (Wang 2023) | próprio, 20 suj., ombro/cotovelo/punho | "randomize the data" + 10-fold | ρ = 0,94 | split aleatório por amostra: vazamento provável |
| **Tang** (2024) | próprio, 20 suj., 8 juntas dos dedos, abrir/fechar | 10 folds **sequenciais por trial** (sem sobreposição) | r = 0,63 | o mais honesto do grupo; movimento rítmico |
| **Korik** (2019) | MI de trajetória 3D, 3 suj. | offline/online | classificação do alvo pela trajetória | offline 45% (acaso 33%); **online no nível do acaso** |
| **Nosso Ridge** (WAY, 26/11) | 12 suj., 32 canais | GroupKFold por trial, dentro do sujeito | PCC **entre trials** do deslocamento no hold | 0,234 posição; 0,275 orientação; 0,213 abertura |
| **Nosso EEGNet** (WAY, 26/11) | idem | por série (6/1/2), dentro do sujeito | PCC entre trials, média por sujeito | 0,167 (4 sujeitos ≤0) |

### 1.2. A conta que explica a maior parte da diferença

No WAY-EEG-GAL todo trial é o mesmo gesto (alcançar, levantar, segurar, voltar)
para o mesmo objeto no mesmo lugar. A curva xyz no tempo é quase igual em todo
trial. Uma correlação calculada **ao longo do tempo** premia saber *quando* a mão
se move, não *para onde*.

Simulação feita nesta tarefa (numpy, trajetória mínimo-jerk de alcance/lift/
retorno, amplitude ±10% e início ±150 ms entre trials, 100 trials de treino e 100
de teste). O "modelo" é só a **trajetória média do treino**, sem EEG:

| Métrica | x | z |
|---|---:|---:|
| PCC no fluxo concatenado (estilo M3T) | **0,968** | **0,947** |
| PCC médio por trial (estilo SAND) | **0,977** | **0,952** |
| PCC entre trials do deslocamento final (nossa métrica) | 0 (predição constante) | — |

Leitura: um preditor sem informação neural nenhuma já chega à faixa de 0,95 na
métrica do SAND quando sabe o tempo do cue. Em janelas sobre o fluxo contínuo
(M3T), o modelo precisa inferir a fase a partir do EEG, o que potenciais
evocados pelo cue, o MRCP e artefatos de movimento fazem bem. Isso é decodificar
**"está se movendo agora"**, não **"qual pose"**.

Vazamentos que podem somar por cima (Del Pup 2025): normalização min-max e ICA
ajustadas no conjunto inteiro, filtros zero-fase (não causais), janelas
sobrepostas do mesmo trial em treino e teste, early stopping no próprio teste e
exclusão de sessões ruins.

**Consequência para a tese:** reportar sempre as duas famílias de métrica, cada
uma ao lado do seu baseline "sem EEG" (seção 6). O número que responde à
pergunta da tese é o **entre trials** (e o resíduo acima do protótipo da classe).

> A simulação é ilustrativa. A confirmação no dado real é o experimento **E1**
> (seção 8): calcular o PCC "estilo SAND" do template no WAY-EEG-GAL.

---

## 2. Requisitos que a arquitetura precisa cumprir

| # | Requisito | De onde vem |
|---|---|---|
| R1 | Prever pose final: xyz (3) + rotação 6D (6) + abertura (1) | escopo, DECISOES 10/11 |
| R2 | Treinar com pose medida só na ME; nunca chamar a ME de ground truth da MI | escopo §1.1, AGENTS §6 |
| R3 | Funcionar com ~100 trials por sessão, 4 classes, poucos sujeitos | runbook 4x4x4x2 |
| R4 | Ser comparável a Ridge/FBCSP no mesmo split | WAY_GAL_FINAL, HISTORICO_TESTES |
| R5 | Janela que caiba na MI de 4 s sem atravessar a ME | ARQUITETURA_MULTIESCALA §3 |
| R6 | Ter variante causal para o online (H4) | escopo §4 |
| R7 | Usar o que sabemos da MI no nosso piloto: informação em 12–24 Hz, 8–12 Hz no acaso | HISTORICO_TESTES §3.1 |
| R8 | Rotação 6D + perda geodésica; nunca MSE em Euler | DECISOES 10/11 |

---

## 3. Arquitetura proposta

### 3.1. Visão geral

```text
EEG bruto (32 ch, 500 Hz)
  │  pré-processamento mínimo (Del Pup 2024): notch 60 Hz, passa-faixa 0,3–40 Hz
  │  (causal na variante online), CAR, reamostra 100 Hz, z-score por canal
  │  com estatística do TREINO, EA (alinhamento euclidiano) por sessão e condição
  ▼
janela 2 s = 200 amostras  (stride 0,25 s no treino; 0,1–0,25 s no online)
  ▼
┌─────────────────────── FRENTE ESPECTRAL (2 caminhos) ───────────────────────┐
│ A. lento: Sinc aprendível 0,3–4 Hz (+ 4–8 Hz)   → mantém AMPLITUDE (MRCP)   │
│ B. ritmos: Sinc aprendível μ, β-baixo, β-alto    → ENVELOPE (log-potência    │
│    (init 8–12, 12–16, 16–20, 20–24, 24–30 Hz)       em janelas de 100 ms)    │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
        conv espacial depthwise por banda (estilo EEGNet/SAND, kernel = 32 canais)
                                       ▼
        tokens de 100 ms (20 por janela), d = 32–48, + codificação posicional
                                       ▼
        Transformer pequeno: 2–3 camadas, 4 cabeças  (ou bloco FFT-attention do SAND)
                                       ▼
        h_t (sequência)  ──────────────┬──────────── pooling por atenção ─▶ z (janela)
                                       │                                     │
                                       │     várias janelas da mesma fase ───┤
                                       │     pooling por atenção (MIL) ─────▶ z_trial
                                       ▼                                     ▼
                         cabeças por passo de tempo                  cabeças por trial
                         (velocidade, fase)                (pose final, classe)
```

### 3.2. Pré-processamento (mínimo e sem vazamento)

- Filtro, CAR e reamostragem são operações por amostra: podem ser aplicados no
  registro inteiro **desde que causais** na avaliação online. Na avaliação offline
  aceita-se zero-fase, mas marcar no relatório.
- **Tudo que estima parâmetro a partir de dados** (z-score, min-max, ICA, PCA,
  referência do EA, normalizador da pose) é ajustado **só no fold de treino**.
- Sem ICA no núcleo (Del Pup 2024; Kang 2024, este sem PDF no Citavi). ICA entra
  só como ablação.
- **EA por condição:** calcular a matriz de referência de covariância separada
  para ME e para MI (com trials de treino). Ataca a diferença de distribuição
  ME→MI sem rótulo de pose. Já existe uso de EA no repo
  (`tools/transfer_bci2b_csp_ea.py`). Referência primária (He & Wu 2019) **não
  está na biblioteca**: buscar.

### 3.3. Frente espectral de dois caminhos (o ponto mais importante)

| Caminho | Bandas | O que codifica | Evidência | Esperado na MI |
|---|---|---|---|---|
| A. lento (amplitude) | 0,3–4 Hz (+θ) | potenciais lentos/MRCP sintonizados à cinemática | SAND (0–12 Hz), M3T (0,5–12 Hz), revisão Wang 2023 | fraco e contaminado por artefato na ME |
| B. ritmos (envelope) | μ e β (8–30 Hz) | ERD/ERS sensório-motor | McFarland 2000 (topografias ME≈MI), Pfurtscheller 1997/2006, Korik 2019, nosso FBCSP | é o que sobrevive na MI |

Por que dois caminhos e não só o "0–12 Hz" do SAND:

- O sinal de baixa frequência que dá r alto na ME vem em parte do próprio
  movimento (MRCP, artefato de movimento, potencial visual). Na MI ele é bem mais
  fraco. Um modelo treinado só nele tende a **não transferir**.
- No nosso piloto, a MI é classificada em 12–24 Hz (BA 0,77–0,81 por banda) e
  8–12 Hz fica no acaso (0,51). Isso aponta para β, não para delta.
- Filtros Sinc aprendíveis (E2T) deixam a rede ajustar as bordas sem perder
  interpretabilidade: as frequências de corte aprendidas viram resultado.

Ablação obrigatória: só A, só B, A+B, sempre medindo **ME e MI**.

### 3.4. Encoder temporal

- Tokens de 100 ms (20 por janela de 2 s). Atenção O(N²) com N=20 é barata; o
  ganho de custo do FFT-attention do SAND não é necessário nessa escala, mas o
  bloco pode ser testado como variante (o código já existe em
  `sand_trajectory_model.py`).
- 2–3 camadas, d = 32–48, 4 cabeças, dropout 0,2–0,3, codificação posicional (o
  E2T mostra que tirar a codificação posicional é a perda mais forte entre os
  módulos).
- **Orçamento de parâmetros: 30–80 mil.** O SAND tem 59.785; o M3T, 337 mil;
  temos ~100 trials/sessão. Brigato 2020 e Gotz 2022 (biblioteca 04) sustentam
  modelos pequenos com poucos exemplos.
- Multiescala do M3T: opcional, como segunda resolução de tokens (200 ms) com
  atenção cruzada. Só entra se a ablação mostrar ganho.

### 3.5. Agregação por trial (substitui o ramo longo de 8 s)

- Cada fase (ME 0,5–4 s; MI 0,5–4 s) gera 7–15 janelas de 2 s.
- Um pooling por atenção sobre os `z` das janelas produz `z_trial` (multiple-
  instance learning, opção 2 do escopo §3.5.1). O rótulo de pose final é único
  por trial e o modelo aprende quais janelas pesam mais.
- Na MI de 4 s isso nunca atravessa a ME.
- Online: o mesmo encoder roda janela a janela com estado acumulado (média
  exponencial dos `z`), que é a versão causal do mesmo pooling.
- O ramo longo de 8 s do `ARQUITETURA_MULTIESCALA_E2T_SAND.md` vira **ablação
  opcional** e só faz sentido se a decisão pendente nº 8 (ME/MI de 8 s) for
  tomada.

---

## 4. Cabeças do decoder

### 4.1. Quadro geral

| Cabeça | Saída | Rótulo na ME | Rótulo na MI | Papel | Status proposto |
|---|---|---|---|---|---|
| **P. Pose final** | p (3), r6D (6), g (1) | pose do hold medida | **nenhum** (zero-shot) ou protótipo instruído (few-shot) | alvo principal (H1/H2) | núcleo |
| **C. Classe** | mão (2) × objeto (2) + repouso | classe | classe | baseline H3 + protótipo da P + âncora da transferência | núcleo |
| **V. Velocidade** | v(t) (3) por token | derivada da trajetória | máscara (sem perda) | regularização temporal (E2T) | núcleo, peso baixo |
| **F. Fase** | repouso/alcance/hold/retorno por token | do kinematics | sem perda | gating online, interpretação | opcional |
| **D. Domínio** | ME vs MI (reversão de gradiente) | ME | MI | invariância ME↔MI | opcional, ablação |

### 4.2. Cabeça P — três opções e a recomendada

**P1. Regressão direta** (spec atual): `z_trial → MLP → (p, r6D, g)`, com cabeças
separadas para posição e rotação (spec §3.1). Simples, mas com 4 alvos fixos ela
aprende basicamente a média de cada classe e o PCC entre trials fica dominado
pela classe.

**P2. Protótipo + resíduo (recomendada):**

```text
π  = softmax(cabeça C)                       # probabilidade de cada classe k
μ_k = pose média da classe k no TREINO (por sujeito)
p̂  = Σ_k π_k · μ_k,p   + Δp(z_trial)         # Δp pequeno, com penalidade L2
R̂  = GS( Σ_k π_k · r6D_k  + Δr(z_trial) )    # GS = Gram-Schmidt 6D → SO(3)
ĝ  = σ( Σ_k π_k · logit(g_k) + Δg(z_trial) ) # abertura limitada ao intervalo do sujeito
```

- Separa explicitamente o que é **categórico** (qual alvo) do que é **contínuo**
  (desvio dentro da classe). Cada parte tem métrica própria (seção 6.3).
- Na MI, o "protótipo instruído" (a pose média da ME para aquele alvo) é um
  rótulo **legítimo**: é o alvo instruído, não a pose imaginada. Resolve a
  decisão aberta nº 1 do escopo (§10) de forma defensável.
- Se Δ não ganhar nada sobre o protótipo, o resultado honesto é: "o EEG decodifica
  o alvo; a variação contínua dentro do alvo não é decodificável com este
  desenho". Isso é um resultado, não uma falha.

**P3. Mistura de gaussianas / saída probabilística:** prevê média e variância
(NLL gaussiana para p e g; von Mises–Fisher ou Bingham para R). Dá incerteza útil
para o online (não mover o robô quando a variância for alta). Fica para depois
que P2 funcionar.

**Restrições geométricas (MTRT):** a 6D com Gram-Schmidt já garante R ∈ SO(3).
Se no futuro prevermos keypoints (punho, MCPs), adicionar a perda de comprimento
de segmento constante do MTRT (L_DCL) em vez de prever pontos livres.

**Abertura (Tang 2024):** r ≈ 0,63 para juntas dos dedos em abrir/fechar
rítmico, split sequencial por trial. É a ordem de grandeza realista para g. Na
pose final, g tem pouca variância dentro da classe (garrafa vs bola já define
quase tudo): mais um motivo para P2.

### 4.3. Cabeça V — velocidade auxiliar

- Por token (100 ms), 3 saídas, só na ME (máscara zero na MI).
- Perda: MSE na velocidade normalizada + (1 − PCC) por trial. O termo de
  correlação evita que a rede aprenda só a escala.
- Consistência com P (peso pequeno): `|| Δp_trial − Σ_t v̂_t·Δt ||²`. Nunca usar a
  integral da velocidade como pose final (deriva).
- O E2T mostra que a velocidade é decodificável na ME (0,77) e que o mesmo
  modelo produz algo correlacionado na MI quando o rótulo da MI é a ME do mesmo
  trial. Isso é a opção 3 do escopo (rótulo fraco): fica exploratório.

### 4.4. Cabeça C — classificação

- Classes do protocolo 4x4x4x2: (garrafa, bola) × (esquerda, direita), mais
  repouso a partir do baseline pré-cue.
- É o baseline H3 e a âncora da transferência (seção 5.3).
- Comparar sempre com FBCSP (BA 0,908 no piloto L/R de 3 canais).

---

## 5. Perdas e treino

### 5.1. Perda total

```text
L = λ_p · Huber(p̂, p)            # p normalizado por sujeito (estatística do treino)
  + λ_R · geodésica(R̂, R)        # arccos((tr(R̂ᵀR) − 1)/2), em rad
  + λ_g · Huber(ĝ, g)
  + λ_Δ · ||Δ||²                 # mantém o resíduo pequeno (só na P2)
  + λ_c · CE(classe)
  + λ_v · [MSE(v̂, v) + (1 − PCC(v̂, v))] · máscara_ME
  + λ_s · suavidade(v̂)
  + λ_k · consistência(Δp, ∫v̂)
  + λ_a · alinhamento ME↔MI condicionado à classe   (seção 5.3)
```

Pesos iniciais propostos: λ_p = λ_R = 1; λ_g = 0,5; λ_Δ = 0,1; λ_c = 0,5;
λ_v = 0,3; λ_s = λ_k = 0,05; λ_a = 0,1. Ablação: ponderação por incerteza
aprendida (Kendall 2018, **não está na biblioteca**).

Treino: AdamW, lr 1e-3, weight decay 1e-3, clip de gradiente 1,0 (como no SAND),
early stopping pela perda de pose na validação **interna**.

Augmentation leve: ruído gaussiano (E2T), deslocamento temporal de ±100 ms,
dropout de canal. Nada que misture trials de folds diferentes.

### 5.2. Estágios

| Estágio | Dado | Cabeças ativas | Objetivo |
|---|---|---|---|
| 0. Pré-treino (opcional) | WAY-EEG-GAL (ME, mão direita) e IACKD (Cai 2026) | P (deslocamento), V | inicializar o encoder; **gate G1** |
| 1. ME | sessão própria, fase ME | P, C, V, (F) | H1 |
| 2. MI zero-shot | fase MI, sem ajuste | — (só avaliação) | H2 sem rótulo |
| 3. MI few-shot | k trials de MI por classe | C + alinhamento; P só com protótipo instruído | H2 com calibração curta |
| 4. MI rótulo fraco | MI com a pose da ME do mesmo trial | P | **exploratório**, nunca resultado principal |

### 5.3. Transferência ME→MI condicionada à classe

A MI não tem pose, mas tem classe. Proposta:

```text
c_k^ME = centróide de z_trial da ME da classe k (no treino)
L_a    = Σ_k  mean_{i ∈ MI, y_i = k} || z_i − c_k^ME ||²      (ou MMD por classe)
```

- Leva a MI para a região do espaço latente onde a cabeça de pose foi treinada.
- Usa só rótulos que existem (classe), não inventa pose.
- No zero-shot (estágio 2) não há L_a; ela entra no few-shot (estágio 3).
- Junto com o EA por condição (3.2), é a aposta principal para H2.
- Base neurofisiológica: sobreposição espacial ME/MI em μ/β (McFarland 2000;
  Ehrsson 2003), com amplitude menor na MI, o que favorece alinhar distribuições
  em vez de supor equivalência.

---

## 6. Protocolo de avaliação

### 6.1. Split (Del Pup 2025 adaptado ao dentro-do-sujeito)

- **Unidade de split = bloco de trials contíguos** (ou run), nunca janela e nunca
  trial isolado. A ME e a MI do mesmo trial ficam sempre no mesmo fold (estão a
  4 s de distância e compartilham estado, deriva e impedância).
- **Aninhado:** para cada bloco de teste, um bloco de validação interna separado
  para early stopping e escolha de hiperparâmetros. Nenhuma decisão olha o teste.
- **Dentro do sujeito** é a validação principal (DECISOES 26/11). LOSO só como
  referência, reportado mesmo se negativo.
- Com 100 trials/sessão: 5 blocos de 20 trials, leave-one-block-out, com o bloco
  seguinte como validação interna.
- No WAY-EEG-GAL: split por série (como o EEGNet within de 26/11: 6/1/2).

### 6.2. Higiene

- Toda estatística (z-score, EA, normalizador da pose, protótipos μ_k, PCA) vem
  do treino do fold.
- Seed fixa e no mínimo 3 seeds por configuração; reportar média ± dp.
- Teste de permutação por trial (embaralhar rótulos entre trials, ≥100
  permutações), como já foi feito no FBCSP.
- Controles de artefato na ME: (a) desempenho na janela pré-movimento (antes do
  onset cinemático), (b) EMG quando disponível, (c) desempenho só com canais
  frontais/temporais (se for alto, é artefato). O SAND argumenta contra EMG só
  pelo espectro da predição, o que é fraco.

### 6.3. Métricas (sempre por sujeito, depois média ± dp)

| Família | Métrica | Baseline "sem EEG" ao lado |
|---|---|---|
| Pose final, entre trials | RMSE (mm), erro geodésico mediano e p95 (°), erro de abertura (mm); PCC e R² entre trials | média do treino; protótipo da classe verdadeira (oráculo) |
| Resíduo | PCC/R² entre trials de (pose − protótipo da classe) | zero |
| Classe | acurácia balanceada, kappa | acaso; FBCSP |
| Curva no tempo (comparação com a literatura) | PCC por trial da velocidade/posição; DTW | template médio alinhado ao cue (seção 1.2) |
| MI | as mesmas, contra o protótipo instruído | protótipo predito por FBCSP na MI |

Critério de "a rede contribui": vencer o **protótipo predito pelo FBCSP** no erro
de pose final e ter PCC do resíduo > 0 com p < 0,05 (permutação), na maioria dos
sujeitos.

### 6.4. Baselines obrigatórios (mesmo split, mesma métrica)

| Id | Baseline | Já existe? |
|---|---|---|
| B0 | média do treino | trivial |
| B1 | protótipo da classe verdadeira (oráculo) | trivial |
| B2 | FBCSP → classe → protótipo | FBCSP em `eeg/fbcsp/` |
| B3 | Ridge (time_bins / bandpower) | `tools/way_gal_bench.py` |
| B4 | EEGNet within | `tools/way_gal_cnn_within.py` |
| B5 | SAND original (só posição) | `core/sand_traj_treino.py` |
| — | SAND-Pose (esta proposta) e ablações | a implementar |

---

## 7. Experimentos de validação antes da coleta (gates)

| Id | Experimento | Dado | Critério | Custo |
|---|---|---|---|---|
| **E1** | PCC "estilo SAND/M3T" do template médio alinhado ao cue | WAY-EEG-GAL | se ≥ 0,85, confirma a seção 1.2 no dado real e vira parágrafo da tese | baixo, horas |
| **E2** | Rodar o código público do M3T no nosso loader com split por série | WAY-EEG-GAL | reproduz ~0,88? E o template, quanto dá? | médio |
| **E3 = G1** | Encoder SAND-Pose (só P e V) vs Ridge na métrica entre trials | WAY-EEG-GAL, split por série | ≥ Ridge (0,234) com teste pareado nos 12 sujeitos | médio |
| **E4** | Teste sintético: dados com sinal plantado em β (ERD) e em delta (MRCP) | sintético | a rede recupera os dois; ablação A/B se comporta como esperado | baixo |
| **E5** | Ablação A/B/A+B na ME vs MI | primeira sessão real | o caminho B transfere melhor para MI | depende do CEP |

Se **G1 falhar**: manter a formulação (P2 + C + avaliação) com features de
FBCSP/Ridge e uma cabeça linear pequena. A tese continua de pé, porque a
contribuição passa a ser o desenho ME→MI e a avaliação honesta.

---

## 8. Riscos

| Risco | Prob. | Impacto | Mitigação |
|---|---|---|---|
| Com 4 alvos fixos, pose contínua = classificação | ~~alta~~ média (rev. 2) | alto | pegada livre (seção 12) + métrica de resíduo sobre o protótipo da classe |
| Rede não supera Ridge (já aconteceu: 0,167 vs 0,234) | alta | médio | gate G1; orçamento ≤80 mil parâmetros; fallback linear |
| Sinal da ME vem de artefato de movimento/EMG | média | alto | controles da 6.2; caminho B; EMG |
| MI não transfere (H2 falha) | média | alto | plano B do escopo: pose na ME + classificação na MI |
| Comparação injusta com a literatura | alta se não tratado | alto (banca) | tabela 1.1 + E1 + as duas famílias de métrica |
| Vazamento no nosso próprio split | média | alto | split por bloco, aninhado, testes `test_no_leakage` estendidos à pose |
| Duração ME/MI ainda não congelada (4 s vs 8 s) | certa | baixo | arquitetura usa 2 s e MIL; funciona nos dois casos |
| Rótulo de rotação/abertura ruidoso (par aux) | média | médio | máscara de qualidade; pesos por confiança; gate ATHENA |
| Poucos sujeitos para LOSO | certa | baixo | LOSO só como referência |

---

## 9. O que muda em relação à spec atual

| Item | Antes (`SAND_POSE_ARCHITECTURE.md` + multiescala) | Proposto |
|---|---|---|
| Frente | `SpectralFeatureExtractor` 1–30 Hz | Sinc aprendível em 2 caminhos (amplitude lenta + envelope μ/β) |
| Janela/contexto | 2 s + ramo longo de 8 s | 2 s + pooling MIL sobre a fase; 8 s vira ablação |
| Saída de pose | sequência S=30 de pose | pose final por trial (protótipo + resíduo); sequência só na cabeça V |
| Abertura | não especificada no modelo | cabeça própria, limitada por sigmoide |
| Classificação | opcional | núcleo (âncora da transferência e do protótipo) |
| Transferência | zero-shot + fine-tune genérico | EA por condição + alinhamento condicionado à classe |
| Métrica | RMSE/geodésica + PCC por eixo | + baselines sem EEG, resíduo, duas famílias de métrica |
| Split | "por sessão; depois LOSO" | por bloco, aninhado, ME e MI do mesmo trial juntos |

Os tensores (`windows.npz`, 6D, geodésica, normalizador no checkpoint) e a regra
de não mexer em `SANDTrajectory` continuam valendo.

---

## 10. Decisões abertas para o Güths e os orientadores

1. ~~Variar a posição do alvo entre trials?~~ **Respondido (rev. 2):** a variação
   vem da forma livre de pegar. Abertas agora: como instruir a variedade (12.5) e
   como registrar a pegada usada na MI (12.4).
2. Aceitar P2 (protótipo + resíduo) como cabeça principal, com P1 como ablação.
3. Aceitar o "protótipo instruído" como rótulo de MI no few-shot.
4. Rodar E1 e E3 no WAY-EEG-GAL antes de implementar o resto.
5. ME/MI de 4 s ou 8 s (pendência nº 8 do ESTADO_ATUAL); a arquitetura não
   depende disso.

---

## 11. Referências usadas (arquivos em `docs/biblioteca/`)

| Ref. | Arquivo | Usado para |
|---|---|---|
| Fu 2026 (SAND) | `01_decodificacao_continua/Fu2026_SAND_spectral_attention_hand_kinematics.pdf` | frente espectral, FFT-attention, orçamento de parâmetros, métrica |
| Zhu 2026 (M3T) | `01_decodificacao_continua/Zhu2026_M3T_attention_multiscale_trajectory.pdf` | multiescala, split por sessão, exclusão de sessões, banda 0,5–12 Hz |
| Kwon 2026 (E2T) | `01_decodificacao_continua/Kwon2026_E2T_EEG_to_trajectory_transformer.pdf` | Sinc aprendível, codificação posicional, velocidade, ME→MI, leave-one-task-out |
| Wang 2023 (MTRT) | `01_decodificacao_continua/Wang2023_MTRT_motion_trajectory_transformer.pdf` | restrição geométrica na perda; split aleatório |
| Tang 2024 | `01_decodificacao_continua/Tang2024_continuous_hand_grasp_reconstruction.pdf` | abertura da mão, r≈0,63 com split sequencial |
| Korik 2019 | `01_decodificacao_continua/Korik2019_decoding_imagined_3D_arm_trajectories.pdf` | MI de trajetória; offline ≠ online |
| Wang 2023 (revisão) | `01_decodificacao_continua/Wang2023_review_motion_trajectory_reconstruction.pdf` | panorama de métricas e decodificadores |
| Del Pup 2025 | `04_metodologia_dl_eeg/DelPup2025_data_partitioning_EEG_deep_learning.pdf` | split aninhado, vazamento |
| Del Pup 2024 | `04_metodologia_dl_eeg/DelPup2024_role_of_EEG_preprocessing_deep_learning.pdf` | pré-processamento mínimo |
| Brigato 2020; Gotz 2022 | `04_metodologia_dl_eeg/` | modelos pequenos com poucos dados |
| Luciw 2014 (WAY-EEG-GAL); Cai 2026 (IACKD) | `02_datasets/` | pré-treino e gates |
| McFarland 2000; Ehrsson 2003; Pfurtscheller 1997/2006 | `06_neurofisiologia_me_mi/` | sobreposição ME/MI, ERD/ERS |
| Faghfouri 2025 | `07_classificacao_mi/` | ME e MI com desempenho parecido em classificação de punho |

**Faltam na biblioteca (vale buscar no Citavi ou na web):** He & Wu 2019
(alinhamento euclidiano), Kendall 2018 (ponderação de perdas por incerteza),
Ganin 2016 (reversão de gradiente), Zhou 2019 (representação 6D de rotação),
Bradberry 2010 / Kobler 2018–2020 (decodificação de trajetória por potenciais
lentos), Lawhern 2018 (EEGNet).

---

*Lido nesta tarefa: SAND, M3T, E2T e Del Pup 2025 por inteiro nas seções de
método e resultado; MTRT, Tang, Korik e a revisão nos resumos e métodos de
avaliação. A simulação da seção 1.2 está descrita no texto e pode ser refeita
em ~30 linhas de numpy.*

---

## 12. Revisão 2 — variação pela forma livre de pegar (substituída em parte pela seção 13)

### 12.1. O que muda no problema

Em cada trial a classe continua fixa (mão × objeto), mas o participante escolhe
**como** pegar: pinça, preensão palmar, pela ponta, garrafa de cabeça para baixo
etc. Consequências:

- A pose final passa a ter **variação grande dentro da classe**, principalmente
  na **rotação** (invertida ≈ 180°) e na **configuração dos dedos**. O resíduo
  sobre o protótipo da classe deixa de ser pequeno e vira a parte central de H1.
- A **trajetória** também muda (aproximação diferente para cada pegada), então a
  cabeça de velocidade carrega informação real, não só a fase.
- A distribuição da pose dentro da classe fica **multimodal** (uma moda por tipo
  de pegada). Regressão com MSE/Huber puxa a predição para a média entre modas,
  que pode ser uma pose que ninguém fez (ex.: garrafa "de lado" entre normal e
  invertida). A cabeça precisa tratar isso.
- O alvo passa a incluir a **mão inteira (21 landmarks)**, não só punho + abertura.

### 12.2. Cabeças revisadas

**P2' — mistura de protótipos de pegada + resíduo (substitui P2):**

```text
no TREINO, por sujeito e por classe c:
   agrupar as poses finais da ME em K_c tipos de pegada
   (k-means sobre [R 6D, sinergias da mão]; K_c escolhido por silhueta, 2–5)
   → protótipos μ_{c,j} e rótulo de pegada j para cada trial de treino

cabeça C  : classe c (mão × objeto)                  — como antes
cabeça G  : tipo de pegada j | c  (softmax sobre K_c) — NOVA
pose      : p̂, R̂, ŝ = Σ_j π_{c,j} · μ_{c,j}  + Δ(z_trial)
```

- Média ponderada só **dentro** da moda mais provável na inferência (usar a moda
  de maior π para R; média ponderada da rotação só entre protótipos próximos),
  para não cair entre modas.
- Os tipos de pegada vêm dos dados da ME, não de uma lista fixa. Se o
  participante declarar a pegada (12.4), usar essa etiqueta para validar os
  clusters.

**S — sinergias da mão (nova, substitui a "abertura" escalar):**

- Os 21 landmarks (63 coordenadas) são expressos no referencial do punho e
  reduzidos por PCA ajustada no treino a **3–5 sinergias** (a 1ª costuma ser a
  abertura; Tang 2024 decodifica 8 juntas com r≈0,63).
- A cabeça prevê os coeficientes; os landmarks são reconstruídos pela PCA.
- Perda de comprimento de segmento constante (L_DCL do MTRT) sobre os landmarks
  reconstruídos, para manter a mão anatomicamente possível.
- Abertura (distância polegar–indicador) continua como **métrica** derivada.

**V — velocidade:** sobe de peso (λ_v 0,3 → 0,5), porque a trajetória agora
difere entre pegadas. Avaliar também PCC da velocidade **depois de subtrair a
média da classe**, que é o que mostra decodificação da trajetória específica.

Quadro atualizado:

| Cabeça | Saída | Status |
|---|---|---|
| P2' pose | xyz + R 6D via mistura de protótipos de pegada + resíduo | núcleo |
| C classe | mão × objeto (+ repouso) | núcleo |
| G pegada | tipo de pegada dentro da classe | **núcleo (nova)** |
| S sinergias | 3–5 coeficientes PCA dos 21 landmarks | núcleo (nova) |
| V velocidade | v(t) por token | núcleo, peso 0,5 |
| F fase, D domínio | — | opcionais |

Perdas novas: `λ_G · CE(pegada)` (0,5) e `λ_S · Huber(sinergias)` (0,5) +
`λ_DCL · L_DCL` (0,1). A perda geodésica da rotação continua; com pegada
invertida, ela é a que mais pesa.

### 12.3. Avaliação revisada

Baselines "sem EEG" passam a ser dois níveis de oráculo:

| Id | Baseline | O que mede |
|---|---|---|
| B1 | protótipo da **classe** verdadeira | quanto a classe sozinha explica |
| B1g | protótipo da **pegada** verdadeira (cluster) | teto do que é categórico |
| B2 | FBCSP → classe → protótipo | baseline neural da classe |
| B2g | FBCSP → classe + pegada → protótipo | baseline neural da pegada |

Afirmações em degraus, cada uma com teste de permutação por trial:

1. O EEG decodifica a **classe** (já esperado; H3).
2. O EEG decodifica a **pegada dentro da classe** acima do acaso (acurácia
   balanceada de G).
3. O EEG decodifica a **pose contínua dentro da pegada** (PCC/R² do resíduo sobre
   B1g > 0).

O degrau 2 é a contribuição nova mais provável; o 3 é o mais difícil.

Split: estratificar os blocos para que cada tipo de pegada apareça em treino e
teste; reportar o erro por tipo de pegada. Pegada que só aparece no teste é
reportada à parte ("pegada nova", generalização).

### 12.4. MI: qual pegada foi imaginada?

Com pegada livre, a MI tem um problema novo: a classe é instruída, mas a pegada
imaginada não é observável. Proposta:

- **Instrução:** "imagine exatamente a pegada que você acabou de fazer". Isso
  torna a pose da ME do mesmo trial o **rótulo fraco** natural da MI (opção 3 do
  escopo, que passa de exploratória a **análise principal de H2, rotulada como
  rótulo fraco**). Continua proibido chamar de ground truth da MI.
- **Registro da pegada:** etiqueta automática da pegada a partir dos landmarks da
  ME (cluster da 12.2) e, se viável, uma confirmação rápida do participante após
  a MI (tecla 1–4 ou "igual / diferente"). Dá um rótulo categórico verificável.
- **Controle de carryover (novo e importante):** a MI começa 4 s depois do fim
  da ME. O EEG da MI pode carregar o rebote β pós-movimento (PMBR) e outros
  restos que dependem de **como** a pessoa pegou. Aí o modelo "decodificaria a
  pegada na MI" sem haver imagética. Controle: decodificar a pegada também na
  **pausa entre ME e MI** e no início da MI; se a pausa decodificar tão bem
  quanto a MI tardia, é carryover. Usar só a parte tardia da MI (2–4 s) na
  análise principal e reportar a curva no tempo.

### 12.5. Riscos novos

| Risco | Mitigação |
|---|---|
| Participante repete sempre a mesma pegada (sem variação) | instruir variar; meta de pelo menos 2–3 pegadas por classe por bloco; contador na tela do operador |
| Muitas pegadas raras → poucos trials por cluster | limitar K_c a 2–5; agrupar raras como "outra" |
| Médias entre modas (rotação "no meio") | mistura de protótipos + decisão pela moda mais provável |
| Landmarks dos dedos ruidosos ou ocluídos | máscara por qualidade do par aux; prever sinergias em vez de 63 coordenadas |
| Carryover ME→MI confundido com imagética | controle da pausa (12.4) |
| Pegada escolhida já no cue → EEG de planejamento difere | é sinal legítimo de intenção; registrar o tempo da escolha não é possível, então reportar como limitação |
| Mudança de protocolo (instrução de pegada livre) | entra na emenda do CEP de fevereiro/2027 e no runbook |

---

## 13. Revisão 3 — regressão da pose no espaço (prevalece)

### 13.1. O objetivo, nas palavras do projeto

> Prever, a partir do EEG: **qual mão** (direita/esquerda); a **velocidade xyz do
> dorso da mão** ao longo do tempo, que integrada dá a trajetória; a **pose final
> do hold-lift** (xyz + roll/pitch/yaw); e a **abertura/fechamento do atuador**.
> A pose final é âncora: a integral da velocidade tem de "bater" com ela.
> Variar a pegada e o ponto onde o objeto é colocado na mesa serve para ter um
> dataset rico em trajetórias e poses diferentes. Na MI, a pessoa imagina
> exatamente o que acabou de executar. Duas mãos, para controlar um braço
> robótico de forma ampla.

Fonte da discussão anterior: DeepSeek Harness, sessão
`C:\\Users\\Usuario\\.dsh\\sessions\\--C-mestradopy--\\session-4b09cbf0…`, mensagens de
23/11 (protocolo 4+4+4+2, "7 dimensões", freeze da cabeça de mão direita no
WAY) e 24/11 (orçamento de parâmetros do multi-head, comparação com o E2T).
Nada disso estava escrito em `docs/`; fica registrado aqui.

### 13.2. Alvos

| Alvo | Dim. | Resolução | Rótulo na ME | Na MI |
|---|---|---|---|---|
| Lateralidade | 2 (E/D) + repouso opcional | por trial | instrução | instrução (rótulo verdadeiro) |
| Velocidade do dorso | 3 | por token (100 ms) | derivada Savitzky-Golay da posição (par aux) | ME do mesmo trial (rótulo fraco) |
| Pose final hold-lift: posição | 3 | por trial | média no hold | ME do mesmo trial (fraco) |
| Pose final: orientação | 3 (RPY no relatório; 6D + geodésica no treino) | por trial | média no hold | ME do mesmo trial (fraco) |
| Abertura do atuador | 1 | por trial (e por token, opcional) | distância polegar–indicador dos landmarks, normalizada 0–1 por sujeito | ME do mesmo trial (fraco) |

Total por mão: 3 (v) + 3 + 3 + 1 = as "7 dimensões" de pose + 3 de velocidade.
Orientação é **treinada em 6D com perda geodésica** e só convertida para RPY na
saída (DECISOES 10/11: nunca MSE em Euler; RPY tem singularidade em pitch ±90°,
que a garrafa de cabeça para baixo pode atingir).

Não são alvos: objeto (garrafa/bola), tipo de pegada, ponto de colocação. Ficam
como **metadados** para estratificar o split e analisar o erro.

### 13.3. Arquitetura

```text
EEG 32 ch → pré-proc. mínimo (seção 3.2) → janela 2 s @100 Hz
   ↓
ENCODER compartilhado (duas opções, escolhidas pelo gate G1 no WAY):
   E-a  EEGNet 32ch "médio" ≈ 11–14 mil parâmetros     (proposta do DeepSeek)
   E-b  Sinc 2 caminhos (lento + envelope μ/β) + Transformer 2 camadas
        ≈ 30–40 mil parâmetros                           (seção 3 deste doc)
   ↓ h_t (tokens de 100 ms)              ↓ pooling por atenção sobre a fase → z_trial
   │                                     │
   ├─ cabeça LAT: lateralidade ◀─────────┤
   │                                     │
   │   ┌──────── por mão (2 conjuntos de cabeças lineares, escolhidos por LAT) ───────┐
   ├──▶│ V_mão : v̂_t ∈ R³ por token (causal)                                         │
   │   │ P_mão : p̂_hold ∈ R³,  r̂6D ∈ R⁶,  â ∈ [0,1]   (de z_trial)               │
   │   └──────────────────────────────────────────────────────────────────────────────┘
   ↓
FUSÃO (sem parâmetros): trajetória ancorada
   p̃(t) = p0 + ∫₀ᵗ v̂ dτ  +  w(t) · [ p̂_hold − (p0 + ∫₀ᵀ v̂ dτ) ]
   w(t) = 0 antes do onset → 1 no início do hold (rampa) ; ou suavizador de Kalman
   com p̂_hold como observação no tempo do hold
```

- **Cabeças por mão + lateralidade:** a cabeça LAT escolhe qual conjunto de
  cabeças de pose usar (no treino, usa-se a mão verdadeira; na avaliação,
  reportam-se as duas versões: mão verdadeira e mão predita). No WAY só existe
  mão direita: treina-se apenas o conjunto "direita" e a cabeça LAT fica
  desligada (é o "freeze da head de mão direita" discutido com o DeepSeek).
  Alternativa a testar: espelhar a cinemática da mão esquerda (x → −x) para
  compartilhar uma única cabeça; o EEG **não** é espelhado.
- **Cabeças lineares** por padrão (o custo é ~1–3 mil parâmetros; DeepSeek 24/11).
  MLP-16 só se a linear subajustar.
- **Orçamento:** total 15–45 mil, dentro do teto de ~20–35 mil que o DeepSeek
  calculou para 5 × 250 trials quando o encoder é E-a; E-b só se ganhar no G1.

### 13.4. Perdas

```text
L = λ_lat·CE(lateralidade)
  + λ_v  ·[ MSE(v̂, v) + (1 − PCC_trial(v̂, v)) ]        # por token, só fase ME
  + λ_p  ·Huber(p̂_hold, p_hold)                          # deslocamento relativo ao repouso
  + λ_R  ·geodésica(R̂, R_hold)
  + λ_a  ·Huber(â, a_hold)
  + λ_k  ·|| (p0 + ∫₀ᵀ v̂ dτ) − p̂_hold ||²               # CONSISTÊNCIA velocidade ↔ pose final
  + λ_s  ·suavidade(v̂)
```

Pesos iniciais: λ_lat 0,5; λ_v 1; λ_p 1; λ_R 1; λ_a 0,5; λ_k 0,2; λ_s 0,05.

A consistência faz o papel que o Güths descreveu: uma estimativa "bate" com a
outra. Duas observações para não se enganar:
- ela só ajuda se as duas cabeças errarem de forma diferente; se ambas
  aprenderem a média, a consistência é satisfeita trivialmente. Por isso cada
  cabeça mantém sua perda própria e λ_k é menor;
- usar o **p̂_hold previsto** (não o verdadeiro) na fusão, inclusive na avaliação.

### 13.5. Trial e janelas (protocolo 4x4x4x2 já vigente)

```text
ME 4 s (reach → grasp → lift → hold)  |  4 s soltar e descansar  |  MI 4 s  |  2 s
```

- V: tokens da ME inteira (velocidade medida); na MI, tokens da MI inteira com o
  rótulo fraco da ME **alinhado pelo onset** (e, em análise, por DTW, porque a MI
  pode ser mais lenta).
- P: pooling sobre as janelas da fase (MIL, seção 3.5).
- A pausa de 4 s entre ME e MI é também a janela do **controle de carryover**
  (seção 12.4, continua valendo): decodificar a pose da ME a partir da pausa; se
  der tão bem quanto a MI, a MI não está trazendo informação própria.

### 13.6. Avaliação

| O que | Métrica | Baseline sem EEG ao lado |
|---|---|---|
| Lateralidade | acurácia balanceada | acaso; FBCSP+LDA |
| Pose final | RMSE (mm), geodésico mediano/p95 (°), erro de abertura; PCC/R² **entre trials** | média do treino **por mão**; média por mão × objeto (para mostrar quanto vem só do objeto) |
| Velocidade | PCC por trial; PCC depois de subtrair a velocidade média da mão | velocidade média alinhada ao cue (template, seção 1.2) |
| Trajetória ancorada | erro de posição ao longo do trial (mm), erro no endpoint | template + endpoint médio |
| Consistência | ‖p0 + ∫v̂ − p̂_hold‖ | — |

- Baseline neural obrigatório: **FBCSP + Ridge** para a pose final e a
  velocidade (proposta do DeepSeek, mantida); a rede só conta se o superar.
- Split, aninhamento, permutação e controles de artefato: seção 6, sem mudança.
  Estratificar os blocos por mão e por objeto/pegada (metadados).
- Variação de pegada e de colocação: a **dispersão do endpoint e da rotação**
  entre trials precisa ser medida e reportada por sujeito. É ela que dá sentido
  ao PCC entre trials (no WAY essa dispersão é quase nula, seção 1).

### 13.7. Gates no WAY-EEG-GAL (atualizados)

| Gate | O que | Critério |
|---|---|---|
| E1 | template na métrica do SAND | confirma a seção 1.2 |
| G1a | E-a vs E-b vs FBCSP+Ridge: velocidade (PCC por trial, também após subtrair a média) | rede ≥ FBCSP+Ridge |
| G1b | idem para deslocamento no hold, orientação (Ae4/Ar4/Az4) e abertura P2–P3 | rede ≥ Ridge (0,234 / 0,275 / 0,213) |
| G1c | consistência: λ_k > 0 melhora o endpoint da trajetória integrada vs λ_k = 0 | sim/não, com teste pareado |

O WAY valida engenharia em ME de mão direita. Não valida MI nem mão esquerda.

### 13.8. Diferenças entre as três versões

| Ponto | Rev. 2 (minha, à tarde) | DeepSeek (23–24/11) | **Rev. 3 (consolidada)** |
|---|---|---|---|
| Foco | classe/pegada + resíduo | regressão de pose, começando em xyz | **regressão de pose completa + lateralidade** |
| Classe | mão × objeto + tipo de pegada | só L/R | **só L/R**; objeto/pegada viram metadados |
| Pose final | protótipo de pegada + resíduo | cabeças diretas xyz, RPY, grip | **cabeças diretas por mão**; RPY treinado como 6D |
| Velocidade | auxiliar, peso baixo | cabeça própria | **cabeça principal, integrada e ancorada no hold** |
| Consistência v ↔ pose | perda pequena | mencionada (velocidade integrada) | **perda + fusão explícita na inferência** |
| Mão esquerda | — | não discutido em detalhe | **cabeças por mão escolhidas pela lateralidade** |
| Encoder | Sinc 2 caminhos + Transformer, 30–80 mil | EEGNet médio, ~14 mil | **as duas, decididas no gate G1** |
| Ordem de alvos | tudo de uma vez | xyz primeiro, RPY e abertura depois | **xyz + v primeiro; RPY e abertura entram no mesmo modelo quando o rótulo do par aux estiver validado** |
| EA (alinhamento euclidiano) | núcleo | "não insistir" (falhou entre datasets) | **ablação**; o resultado negativo do DeepSeek é entre datasets, não ME→MI no mesmo sujeito |
| MI | rótulo fraco + controle de carryover | "transfer de pesos ME→MI não funciona" | **mesmo modelo avaliado na MI com rótulo fraco da ME do mesmo trial**, + carryover; o negativo citado pelo DeepSeek é do 2b→piloto, outro problema |
| Métrica | entre trials + resíduo | PCC > 0,5 e melhora sobre a média | **entre trials, por sujeito, contra média por mão e FBCSP+Ridge** |

O que ficou da rev. 2: carryover (12.4), riscos de variedade de pegada (12.5) e
registro da pegada como metadado. O que saiu: cabeças G e S, mistura de
protótipos como alvo principal.

