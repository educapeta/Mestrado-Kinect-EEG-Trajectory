# Protocolo A→B de 0,5 m — validação multicam

**Objetivo:** validar o par aux0/aux1 **com o gate ATHENA novo** contra uma
referência física fixa, sem depender só do Kinect.

## 1. Preparar a mesa

1. Marque **A** e **B** com fita crepe.
2. Meça com régua/fita: **A↔B = 50,0 cm**.
3. Use o mesmo ponto da mão (centro da palma/punho) para tocar A e B.
4. Prefira um deslocamento dentro da sobreposição das duas auxiliares.
5. Mantenha a **mão direita** em cena; a esquerda fica fora do quadro.
6. Não mova as câmeras nem a calibração entre A e B.

## 2. Executar o comparador

```powershell
cd C:\mestradopy
$env:PYTHONPATH="C:\mestradopy;C:\mestradopy\src\mestradopy;C:\mestradopy\src\mestradopy\core;C:\mestradopy\src\mestradopy\tools;C:\mestradopy\src\mestradopy\vision"

.\.venv\Scripts\python.exe src\mestradopy\tools\compara_pair_kinect_online.py `
  --aux 0 1 `
  --protocolo-0p5m `
  --preparacao-sec 5 `
  --lado-mao right `
  --pareamento geometrico `
  --trajetoria-csv outputs\visao\protocolo_0p5m_novo_run1.csv `
  --csv outputs\visao\comparacao_0p5m_novo_run1.csv
```

O gate ATHENA fica **ligado por padrão**. Para comparar sem ele, acrescente
`--sem-athena`.

## 3. O que fazer durante a execução

O banner e os bipes guiam os 35 s:

| tempo | fase | ação |
|---:|---|---|
| −5–0 s | preparação | mão em **A**, parada |
| 0–5 s | A_parado | continue em **A** |
| 5–15 s | ida_0p5m | mova devagar **A → B** |
| 15–20 s | B_parado | fique em **B** |
| 20–30 s | volta_0p5m | volte devagar **B → A** |
| 30–35 s | A_retorno | fique em **A** |

Regras:

- mova a mão, não o corpo;
- não balance o tronco;
- mantenha a palma visível para as duas auxiliares;
- não use a mão esquerda para nada;
- cada repetição deve usar **as mesmas marcas A e B**.

## 4. Repetir

Faça **3–5 repetições**, uma por execução, trocando só o nome dos arquivos:

```powershell
--trajetoria-csv outputs\visao\protocolo_0p5m_novo_run2.csv
--csv            outputs\visao\comparacao_0p5m_novo_run2.csv
```

> **Correção de 30/11:** as execuções antigas podiam gravar **dois pares no
> mesmo frame** quando o `--lado-mao right` era forçado: o comparador renomeava
> todos os pares para `right`, inclusive um par falso/da outra mão. Os CSVs
> novos têm `n_det_aux0`, `n_det_aux1` e `n_casadas` para diagnosticar isso, e
> o comparador agora grava **um único par por frame**.

## 5. Analisar

```powershell
.\.venv\Scripts\python.exe src\mestradopy\tools\analisa_protocolo_0p5m.py `
  outputs\visao\protocolo_0p5m_novo_run1.csv `
  --lado right `
  --saida outputs\visao\analise_0p5m_run1
```

Métricas reportadas:

- deslocamento A→B medido pelo par e pelo Kinect;
- erro absoluto contra 50,0 cm;
- drift de retorno a A;
- comprimento de ida/volta;
- erro par×Kinect.

## 6. Critério de aceitação

| métrica | alvo |
|---|---:|
| erro de deslocamento do par vs fita | ≤ 2 cm |
| CV robusto de rigidez do par | < 5% |
| cobertura dos 21 landmarks | ≥ 90% |
| reprojeção mediana aux0/aux1 | < 10 px |
| swaps de lateralidade | 0 |

Se o par ficar dentro de ~2 cm em todas as repetições, ele pode ser tratado
como ground truth principal; o Kinect continua como fallback/referência.
