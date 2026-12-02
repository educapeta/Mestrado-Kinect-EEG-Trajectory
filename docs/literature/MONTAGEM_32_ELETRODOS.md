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

Resultado: 21 eletrodos na faixa FC–C–CP (contra 13 hoje), com Fp1/Fp2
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

## 5. Pendências

1. Escolher a montagem (proposta acima, a mínima, ou manter a atual).
2. Conferir GND/REF físicos do g.Nautilus e a opção gel/pasta no manual.
3. Registrar a montagem final em `docs/DECISOES.md` e passar
   `--rotulos-canais` + `--montagem` no comando da sessão.
