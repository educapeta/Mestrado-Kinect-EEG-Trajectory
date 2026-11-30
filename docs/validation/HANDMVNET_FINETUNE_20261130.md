# HandMvNet — fine-tune piloto (30/11/2026)

**Status:** piloto de adaptação, **não** validação científica.

## 1. Dados

Datasets filtrados da captura de 30/11/2026:

| lado | treino | val | labels |
|---|---:|---:|---|
| direita | 42 | 11 | pseudo-3D |
| esquerda | 39 | 10 | pseudo-3D |

- 3 vistas: Kinect RGB + aux0 + aux1;
- frames JPEG 1280×720;
- split **temporal** (últimas amostras = val), sem embaralhar frames vizinhos;
- labels 3D = triangulação MediaPipe multi-view; **não há ground truth
  independente**.

## 2. Configuração do fine-tune

- checkpoint: `external/HandMvNet/weights/mvhand_epoch94.ckpt` (MVHand, 4 vistas);
- adaptação para **3 vistas** (`adapt_num_views=True`; experimental);
- backbone congelado;
- batch 2, AdamW, lr 1e-4, weight decay 0.05;
- 100 passos no **Intel XPU** (`torch 2.14.0+xpu`; sem CUDA/NVIDIA);
- loss: heatmap + 2D crop + 3D relativo ao punho.

## 3. Resultados

Métrica: MPJPE relativo ao punho, contra o **pseudo-label** de validação.

### Mão direita

| condição | val_mpjpe_mm |
|---|---:|
| checkpoint zero-shot | 94,35 |
| melhor fine-tune (epoch 2) | **69,71** |
| final (epoch 5) | 75,21 |

### Mão esquerda

| condição | val_mpjpe_mm |
|---|---:|
| checkpoint zero-shot | 161,69 |
| melhor fine-tune (epoch 5) | **49,50** |

O modelo **converge e reduz o erro contra o pseudo-label**, especialmente na
mão esquerda. Não é possível afirmar melhora contra o movimento real: o alvo
de validação é o mesmo tipo de triangulação usado para gerar os labels.

## 4. Limitações

- 11 e 10 amostras de validação: incerteza enorme;
- pseudo-label com outliers e ruído;
- uma sessão por lado, uma pessoa;
- backbone congelado e apenas 100 passos;
- checkpoint público treinado em outro domínio (MVHand, 4 vistas).

## 5. Conclusão

O pipeline de fine-tune **funciona** e há sinal de adaptação ao nosso domínio.
Ainda **não** é resultado para a tese. Próximos passos:

1. mais sessões (500–1.000 amostras limpas);
2. referência 3D independente (alvo calibrado/robô/Vicon);
3. split por sessão, não só temporal dentro da mesma sessão;
4. comparar modelo fine-tuned × par geométrico no mesmo conjunto;
5. só então descongelar mais camadas.

## 6. Arquivos

- treino: `src/mestradopy/tools/handmvnet_train.py`;
- filtro: `src/mestradopy/tools/handmvnet_filter_dataset.py`;
- checkpoints: `outputs/visao/handmvnet_finetune_*_20261130_100/`;
- datasets: `F:\handmvnet\dataset_filtrado_*_20261130\`.
