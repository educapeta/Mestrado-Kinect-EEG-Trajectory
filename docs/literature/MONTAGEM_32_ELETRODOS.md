# Montagem dos 32 eletrodos (g.Nautilus): proposta — 02/12/2026

**Status:** PROPOSTA (aguarda o Güths e os orientadores). Ver `docs/DECISOES.md`.
**Origem:** notas do piloto de 02/12 ("21 do 10-20 e os outros concentrados na
região central, depois de olhar a literatura").

## 1. O que a literatura da biblioteca usa

Conferido nos PDFs de `docs/biblioteca/` (texto da seção de aquisição):

| Estudo | Canais | Distribuição | Referência / terra | Impedância |
|---|---|---|---|---|
| Dreyer 2023 (MI, 87 sujeitos) | 27 ativos | **todos centrais**: Fz, FCz, Cz, CPz, Pz, C1–C6, FC1–FC6, CP1–CP6, F3, F4, P3, P4 | ref. lóbulo esquerdo; **GND em FPz** | — |
| Kwon 2026, E2T (trajetória ME→MI) | 64 | 10-20 completo | ref. **FCz**; **GND em FPz** | < 10 kΩ |
| Korik 2019 (trajetória 3D imaginada) | 30 EEG + 2 EOG, g.tec ativo | (32 sensores ativos) | ref. lóbulo esquerdo; **GND em AFz** | — |
| Luciw 2014, WAY-EEG-GAL | 32 | cabeça inteira | — | — |
| Cai 2026, IACKD (SAND) | 32 Neuroscan | cabeça inteira | — | — |

Leitura: quem estuda **MI/trajetória** com poucos canais concentra a montagem na
faixa sensório-motora (Dreyer, 27 de 27 centrais). Já os datasets de pose de
mão com 32 canais (WAY-EEG-GAL, IACKD) usam a cabeça inteira. Isso serve para
comparar com os datasets e para remover artefatos (olhos/músculo). A sua ideia
(10-20 básico + o resto no centro) fica entre as duas, e é defensável.

## 2. Montagem atual no código

`NAUTILUS32_LABELS` (padrão do g.Nautilus 32, cabeça inteira): FP1, FP2, AF3,
AF4, F7, F3, Fz, F4, F8, FC5, FC1, FC2, FC6, T7, C3, Cz, C4, CP5, CP1, CP2, CP6,
P7, P3, Pz, P4, P8, PO7, PO3, PO4, PO8, O1, O2. São **12 canais em
frontal/occipital** (AF3/4, F7/8, PO7/3/4/8, O1/2, FP1/2) e **nenhum** em
FCz, CPz, C1/C2, C5/C6, FC3/FC4 e CP3/CP4, justamente na faixa da mão.

## 3. Proposta (19 do 10-20 + 13 centrais = 32)

- **19 do 10-20** (as "21" clássicas são estas 19 do escalpo + A1/A2 nas
  orelhas, que no g.Nautilus viram referência): Fp1, Fp2, F7, F3, Fz, F4, F8,
  T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2.
- **13 centrais (10-10)**: FC3, FC1, FCz, FC2, FC4, C5, C1, C2, C6, CP3, CP1,
  CP2, CP4.

Resultado: 16 eletrodos na faixa FC–C–CP (contra 11 hoje; contagem corrigida em 02/12 à tarde), com Fp1/Fp2
mantidos para piscadas (EOG substituto), T7/T8 para músculo temporal e O1/O2
para alfa visual. Os FC/CP 5–6 ficam de fora, e são a troca natural se
preferirem lateral a FCz/CPz.

Se a touca não tiver os furos 10-10 nessas posições, a alternativa mínima é
trocar AF3/AF4/PO3/PO4 → FC3/FC4/CP3/CP4 (mesma touca, 4 eletrodos movidos).

**Código:** nenhuma mudança é necessária. Depois de montar, rodar o paradigma
com os rótulos na ORDEM DOS CANAIS do amplificador (Ch01…Ch32), por exemplo:

```powershell
--rotulos-canais "Fp1,Fp2,F7,F3,Fz,F4,F8,FC3,FC1,FCz,FC2,FC4,T7,C5,C3,C1,Cz,C2,C4,C6,T8,CP3,CP1,CP2,CP4,P7,P3,Pz,P4,P8,O1,O2"
```

(conferir a ordem física dos cabos antes; os rótulos vão para o painel de
impedância e para o JSON).

## 4. Terra (GND), referência e gel

- A literatura acima põe o **GND em FPz** (Dreyer, E2T) ou **AFz** (Korik,
  g.tec). A **referência** fica no lóbulo da orelha (Dreyer, Korik) ou em FCz
  (E2T). Os dois jeitos são padrão; o que importa é registrar no JSON da sessão
  e não mudar entre participantes.
- **Gel vs pasta:** o que foi falado na bancada (configurar no software se o
  eletrodo é com gel ou com pasta) **não aparece nos artigos**. Precisa ser
  conferido no manual do g.Nautilus / g.NEEDaccess. Isso não está verificado
  aqui.
- Impedância: E2T trabalhou com < 10 kΩ; o painel do paradigma usa 50 kΩ como
  "bom". Para a sessão real, vale baixar o alvo (ex.: ≤ 20–30 kΩ) se o gel
  novo permitir. Esse número é decisão de vocês.

## 5. Canal a canal: E2T, MTRT e WAY-EEG-GAL (02/12/2026, tarde)

- **WAY-EEG-GAL**: lista lida dos próprios `.mat` do projeto
  (`data/raw/Datasets/WAY-EEG-GAL`): Fp1, Fp2, F7, F3, Fz, F4, F8, FC5, FC1,
  FC2, FC6, T7, C3, Cz, C4, T8, TP9, CP5, CP1, CP2, CP6, TP10, P7, P3, Pz, P4,
  P8, PO9, O1, Oz, O2, PO10 (actiCap 32, cabeça inteira; ref/GND não estão no
  artigo).
- **E2T (Kwon 2026)**: 64 canais "10-20", ref FCz, GND FPz, < 10 kΩ. **O artigo
  não lista os canais.**
- **MTRT (Wang 2023)**: 59 EEG de um Neuracle de 64 (mais 4 EOG e 1 ECG),
  "10-20", < 5 kΩ, 9 canais ruidosos removidos. Os canais também não são
  listados, e o dataset é próprio (língua de sinais, cinemática por Kinect a
  30 Hz). Não é o WAY-EEG-GAL.

E2T e MTRT gravaram a cabeça inteira com 59–64 canais. Uma touca padrão de 64
canais 10-10 contém todas as posições das propostas A e B (é uma suposição: os
artigos não trazem a lista). Então nenhuma das montagens "bate" com eles canal a
canal: as duas são **subconjuntos** do que eles gravaram. O WAY-EEG-GAL é a
única comparação exata possível:

| Montagem | Em comum com o WAY-GAL | Em comum com Dreyer 2023 | Faixa FC–C–CP | Diferenças com o WAY-GAL |
|---|---|---|---|---|
| Atual (touca g.Nautilus) | 26/32 | 17 | 11 | tem AF3/4, PO3/4/7/8; falta T8, Oz, TP9/10, PO9/10 |
| Proposta A (manhã) | 23/32 | 22 | 16 | tem FC3/4, FCz, C1/2, C5/6, CP3/4; falta FC5/6, CP5/6, Oz, TP9/10, PO9/10 |
| **Proposta B (recomendada)** | **27/32** | **22** | **16** | tem FC3/4, FCz, C1/2; falta Oz, TP9/10, PO9/10 |

**Proposta B** = 19 do 10-20 + FC5, FC3, FC1, FCz, FC2, FC4, FC6, C1, C2, CP5,
CP1, CP2, CP6. Ela mantém a mesma densidade central da A e fica mais perto do
WAY-EEG-GAL (27 canais em comum, contra 26 da touca atual e 23 da A). Isso
ajuda a reaproveitar modelos e testes por canal feitos no WAY-GAL. Ela troca
C5/C6 e CP3/CP4 por FC5/FC6 e CP5/CP6. As 5 que só a B tem (FC3, FC4, FCz, C1,
C2) cobrem a mão/pré-motor/SMA, que faltam no WAY-GAL e na touca atual. TP9/10
e PO9/10 do WAY-GAL são posições de borda (mastoide/occipital baixo), de pouco
valor para mão.

```powershell
--rotulos-canais "Fp1,Fp2,F7,F3,Fz,F4,F8,FC5,FC3,FC1,FCz,FC2,FC4,FC6,T7,C3,C1,Cz,C2,C4,T8,CP5,CP1,CP2,CP6,P7,P3,Pz,P4,P8,O1,O2"
```
(a ordem tem de seguir os cabos Ch01…Ch32 de verdade.)

## 6. Realocação na touca ATUAL (02/12/2026, noite) — recomendação

O mapa confirmado da touca (`touca/MAPA_ELETRODOS_TOUCA_VIDEO_20261202.md`) é o
padrão g.tec 32, **exceto Ch16 = C4 e Ch17 = Cz** (conferido na touca pelo Güths
em 02/12): Fp1, Fp2, AF3, AF4, F7, F3, Fz, F4, F8, FC5, FC1, FC2, FC6, T7,
C3, C4, Cz, T8, CP5, CP1, CP2, CP6, P7, P3, Pz, P4, P8, PO7, PO3, PO4, PO8, Oz.
Ele tem **26 canais em comum com o WAY-EEG-GAL**. Os 6 que **não** existem no
WAY-GAL são AF3, AF4, PO7, PO3, PO4 e PO8: são exatamente os candidatos a
realocar, porque movê-los não custa nenhum canal de comparabilidade.

| Ch | Hoje | Vai para | Por que dá para tirar |
|---|---|---|---|
| 3 | AF3 | **FC3** | Fp1 e F7 continuam cobrindo piscada e movimento ocular |
| 4 | AF4 | **FC4** | idem, com Fp2 e F8 |
| 28 | PO7 | **FCz** | alfa occipital segue em Oz, P7, P8 |
| 29 | PO3 | **C1** | idem; ganha a área da mão esquerda/medial |
| 30 | PO4 | **C2** | idem, lado direito |
| 31 | PO8 | **CPz** | mantém a simetria (sobra só Oz atrás); CPz é usado por Dreyer 2023 |

Resultado: **26/32 em comum com o WAY-EEG-GAL** (igual a hoje), Fp1/Fp2/F7/F8
para artefato ocular, T7/T8 para músculo temporal e Oz/P7/P8/Pz para alfa. A
faixa FC–C–CP passa de 11 para **17 eletrodos**: FC5, FC3, FC1, FCz, FC2,
FC4, FC6, C3, C1, Cz, C2, C4, CP5, CP1, CPz, CP2 e CP6.

Se quiser mover só 5, a troca que sai é PO8 → CPz. Mas aí sobra um PO8 sozinho
atrás, assimétrico, e eu prefiro mover os 6.

O que se perde: a cobertura parieto-occipital lateral (PO3/4/7/8), útil para
alfa visual e atenção lateralizada. Para a tese de pose da mão e ME→MI, o ganho
na faixa sensório-motora vale mais. **Conferir antes:** se os cabos dos
eletrodos PO alcançam FCz/C1/C2 (no g.Nautilus o amplificador fica atrás, e os
cabos traseiros podem ser curtos). Se não alcançarem, troque os destinos entre
si (por exemplo, AF3 → FCz e PO7 → FC3) mantendo a mesma lista final.

Depois de realocar, a sessão usa:

```powershell
--rotulos-canais "Fp1,Fp2,FC3,FC4,F7,F3,Fz,F4,F8,FC5,FC1,FC2,FC6,T7,C3,C4,Cz,T8,CP5,CP1,CP2,CP6,P7,P3,Pz,P4,P8,FCz,C1,C2,CPz,Oz"
```

Nota: o código tinha `NAUTILUS32_LABELS` sem T8 e terminando em O1/O2, ou seja,
os nomes do Ch18 em diante estavam deslocados. Foi corrigido em 02/12 para o
mapa confirmado, com C4 = Ch16 e Cz = Ch17 (`--canais-ativos C3,Cz,C4` agora
resolve para os canais 15, 17 e 16).

## 7. Pendências

1. Escolher a montagem (proposta acima, a mínima, ou manter a atual).
2. Conferir GND/REF físicos do g.Nautilus e a opção gel/pasta no manual.
3. Registrar a montagem final em `docs/DECISOES.md` e passar
   `--rotulos-canais` + `--montagem` no comando da sessão.
