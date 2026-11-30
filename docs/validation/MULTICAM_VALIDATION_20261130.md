# Validação multicam como substituto do Kinect

**Data:** 30/11/2026  
**Fonte de verdade disponível:** fita métrica (deslocamento A→B = 0,500 m)

## 1. O que já foi medido

Reanálise do CSV do protocolo de 0,5 m de 26/11/2026
(`outputs/visao/protocolo_0p5m_traj.csv`):

| métrica | par aux0/aux1 | Kinect |
|---|---:|---:|
| deslocamento A→B | 0,4821 m | 0,4901 m |
| erro absoluto vs fita | **1,79 cm** | **0,99 cm** |
| drift retorno A | 1,55 cm | 0,74 cm |
| trajeto de ida | 0,4853 m | 0,5603 m |
| trajeto de volta | 0,5358 m | 0,5978 m |
| CV robusto de rigidez | **2,20%** | 12,13% |
| erro par × Kinect | 42,0 mm (mediana; p90 46,5) | — |

Leitura:

- o **Kinect** errou menos o deslocamento absoluto neste teste;
- o **par** teve trajetória muito mais estável/rigida e comprimento de ida
  próximo do deslocamento real;
- o erro par×Kinect de 42 mm é sistemático; Kinect não é verdade absoluta.

Conclusão parcial: o par é uma fonte viável para trajetória/velocidade, mas
**ainda não superou o Kinect em erro absoluto** neste único ensaio de 0,5 m.

## 2. Refinamento ATHENA medido agora

Smoke `teste_sync3` (par aux0/aux1, 8 s, `every=2`):

| métrica | valor |
|---|---:|
| pares escritos | 95/124 (76,6%) |
| mãos aux0 / aux1 | 98 / 119 |
| triangulações | 95/95 |
| reprojeção mediana aux0/aux1 | 2,007 / 1,741 px |
| cobertura de junções (mediana) | 93,7% |
| rejeições de lateralidade | 3 |
| swaps de lateralidade | 0 |

Teste offline regressivo: **73/73 checks**.

## 3. O que ainda falta para “substituir o Kinect”

1. **Repetir o protocolo A→B 3–5 vezes** com as mesmas marcas e mão direita,
   reportando média/desvio do erro e drift.
2. **Medir o par já com o gate ATHENA novo**, não só o CSV antigo.
3. **Referência independente de pose completa** (não só deslocamento):
   alvo calibrado, robô ou Vicon; fita métrica só valida posição A→B.
4. **Orientação e grip:** ainda não validados.
5. Definir o critério de aceitação:
   - erro de deslocamento ≤ 2 cm;
   - CV robusto de rigidez < 5%;
   - cobertura ≥ 90%;
   - reprojeção mediana < 10 px;
   - lateralidade sem swaps;
   - jitter menor que o Kinect.

## 4. Próximo experimento recomendado

Rodar o protocolo de 0,5 m **com o pipeline novo** (aux0/aux1 + gate ATHENA),
gravar as duas auxiliares e processar offline, comparando:

```text
par novo  vs  Kinect  vs  fita métrica
```

Sem esse ensaio, a resposta honesta é: o multicam já é a fonte primária no
código e tem boa estabilidade, mas **ainda não há evidência suficiente para
afirmar que substitui o Kinect em exatidão absoluta**.
