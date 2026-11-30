# HandMvNet — checkpoints liberados (30/11/2026)

## 1. O que mudou

A issue [#4](https://github.com/pyxploiter/HandMvNet/issues/4#issuecomment-7283993094)
foi respondida pelo autor e os checkpoints agora estão públicos no
[Hugging Face](https://huggingface.co/pyxploiter/HandMvNet), com **licença MIT
para os pesos**.

| dataset | vistas | tamanho |
|---|---:|---:|
| DexYCB-MV | 8 | 86,2 MB |
| HO3D-MV | 5 | 86,2 MB |
| MVHand | 4 | 86,2 MB |

O repositório GitHub continua sem arquivo `LICENSE`; a licença MIT é declarada
no model card do Hugging Face.

## 2. Teste feito

Baixei o checkpoint **MVHand** para
`external/HandMvNet/weights/mvhand_epoch94.ckpt` (ignorado pelo git) e rodei o
smoke test sintético do nosso adaptador com **3 vistas** (Kinect + aux0 + aux1):

```powershell
.\.venv\Scripts\python.exe src\mestradopy\tools\handmvnet_infer.py synthetic `
  --checkpoint external\HandMvNet\weights\mvhand_epoch94.ckpt `
  --views 3 --adapt-num-views --triangulation
```

Resultado:

| métrica | valor |
|---|---:|
| junções válidas | 21/21 |
| erro 3D médio vs GT sintético | **121,31 mm** |
| erro 3D mediano | 123,47 mm |
| erro 3D p90 | 169,76 mm |
| reprojeção mediana Kinect | 164,19 px |
| reprojeção mediana aux0 | 183,8 px |
| reprojeção mediana aux1 | 164,61 px |
| latência | **15,8 s** |

O próprio adaptador avisou:

> reprojeção mediana 164,2 px na vista raiz > 2x o gate (20,0 px): possível
> domínio diferente do treino do checkpoint

## 3. Interpretação

O checkpoint **carrega e roda**, mas:

- foi treinado com **4 vistas**; nosso rig tem **3**; a adaptação
  `adapt_num_views=True` é experimental;
- o domínio de treino (MVHand) não é o nosso Kinect + webcams;
- o erro sintético de **121 mm** é muito maior que a triangulação geométrica;
- a latência de **15,8 s** não serve para ground truth online.

Conclusão: **não promover o HandMvNet a fonte primária** do ground truth nesta
aquisição. O par aux0/aux1 continua sendo a fonte primária; Kinect+auxiliar e
depth são fallback; HandMvNet fica como comparação offline / trabalho futuro.

## 4. O que seria necessário para usar

1. **4 vistas reais** ou retreinar/adaptar o modelo para 3 vistas;
2. fine-tuning com dados do nosso rig (não usar o checkpoint zero-shot como
   ground truth);
3. medir erro contra deslocamento conhecido e contra o par geométrico;
4. avaliar latência em GPU/XPU e no pior caso de oclusão;
5. registrar licença MIT dos pesos e as licenças dos datasets de treino.

## 5. Arquivos

- `src/mestradopy/vision/handmvnet_adapter.py` — status e mensagens atualizados;
- `src/mestradopy/tools/handmvnet_infer.py` — smoke test;
- `docs/guias/HANDMVNET_INTEGRACAO.md` — integração original (com nota de
  atualização).
