# Biblioteca da tese — índice

Cópia organizada dos artigos do projeto Citavi `Mestrado_BCI.ctv6`
(`C:\Users\Usuario\OneDrive\Desktop\Mestrado_Projeto\Citavi\Mestrado_BCI`), filtrada
pela relevância para a tese: **decodificação contínua da pose da mão a partir de EEG**
(SAND-Pose, baseline Ridge no WAY-EEG-GAL, execução motora como seeding para MI).

- Os originais continuam no Citavi; aqui há **cópias** renomeadas como `Autor Ano_assunto.pdf`.
- Os PDFs **não são versionados** no git (direitos autorais; regra no `.gitignore`).
  Versionados: este índice e `catalogo.json` (mesmos dados, legível por máquina).
- Gerado em 01/12/2026 a partir de 124 referências do Citavi. Resumos baseados nos
  abstracts e na primeira página de cada PDF, não na leitura integral.

## Níveis de relevância

| Nível | Significado | Copiado? |
|---|---|---|
| ★★★ núcleo | define arquitetura, dataset, ground truth ou protocolo de avaliação da tese | sim |
| ★★ suporte | fundamenta escolhas (neurofisiologia ME/MI, artefatos, baselines de MI, aquisição) | sim |
| ★ contexto | citação pontual ou pouca relação | não (fica no Citavi) |

## Pastas

| Pasta | Conteúdo |
|---|---|
| `01_decodificacao_continua/` | SAND, E2T, M3T, MTRT, Tang, Korik, revisão de trajetória |
| `02_datasets/` | WAY-EEG-GAL, IACKD, Dreyer 2023, BCI Competition IV 2a/2b, Berlin |
| `03_ground_truth_movimento/` | câmeras markerless, câmera de profundidade + IMU, Kinect + IMU |
| `04_metodologia_dl_eeg/` | particionamento sem vazamento, pré-processamento para DL, poucos dados, métricas |
| `05_artefatos_eeg/` | remoção de artefato de movimento, ocular e muscular |
| `06_neurofisiologia_me_mi/` | ERD/ERS, sobreposição execução x imagética |
| `07_classificacao_mi/` | FBCNet, CSP regularizado, MI de punho (tarefa secundária) |
| `08_aquisicao_sistemas/` | EEG seco, BCI2000, dissertação UFSC de baixo custo |
| `09_revisoes_bci/` | revisões gerais para a introdução |

## Lacunas e cuidados

1. **Split do SAND/M3T:** ambos reportam r≈0,9 no WAY-EEG-GAL com validação cruzada por
   trials. Antes de comparar com o Ridge, conferir se o split é por sujeito/série; ver
   Del Pup 2025 (`04_metodologia_dl_eeg/`) sobre vazamento.
2. **Sem PDF:** Kang et al. 2024 (ICA não melhora DL) está no Citavi sem anexo.
3. **Metadados errados no Citavi** (corrigidos só neste índice): Jaruchokphuriwaj 2024
   aparece como "Area efficient... carry select adder"; Hashimoto & Rothwell 1999 aparece
   com autor "pm026"; `nrn3962.pdf` está ligado a "Maturana 1960" mas é outro artigo.
4. **PDF solto:** `s41597-023-02445-z.pdf` (Dreyer 2023) estava na pasta de anexos sem
   referência no Citavi; foi incluído.
5. **Já existentes em `docs/literature/`:** SAND, E2T, MTRT, Mulla 2025, Jaruchokphuriwaj
   2024 e o relatório Elicit também estão lá (literatura da fusão Kinect/MediaPipe/IMU).
   Esta biblioteca não substitui aquela pasta.
6. **Faltando na biblioteca** (vale buscar): EEGNet (Lawhern 2018), ShallowConvNet/DeepConvNet
   (Schirrmeister 2017), decodificação linear de trajetória por potenciais de baixa
   frequência (Bradberry 2010; Úbeda 2017; Kobler 2018/2020), e o artigo da MediaPipe Hands
   (já em `docs/literature/`).


## Visão rápida (núcleo ★★★)

| Pasta | Arquivo | Em uma linha |
|---|---|---|
| 01 | [Fu2026_SAND_spectral_attention_hand_kinematics](01_decodificacao_continua/Fu2026_SAND_spectral_attention_hand_kinematics.pdf) | Base direta da SAND-Pose. |
| 01 | [Kwon2026_E2T_EEG_to_trajectory_transformer](01_decodificacao_continua/Kwon2026_E2T_EEG_to_trajectory_transformer.pdf) | O artigo mais próximo da hipótese da tese (ME como seeding para MI). |
| 01 | [Zhu2026_M3T_attention_multiscale_trajectory](01_decodificacao_continua/Zhu2026_M3T_attention_multiscale_trajectory.pdf) | Segundo trabalho no WAY-EEG-GAL com código disponível: útil para reproduzir pré-processamento e split e comparar com SAND. |
| 01 | [Wang2023_MTRT_motion_trajectory_transformer](01_decodificacao_continua/Wang2023_MTRT_motion_trajectory_transformer.pdf) | Mostra como impor restrições cinemáticas (comprimento de segmentos) na saída da rede, ideia diretamente aplicável à pose da mão (cadeia de juntas) na SAND-Pose. |
| 01 | [Tang2024_continuous_hand_grasp_reconstruction](01_decodificacao_continua/Tang2024_continuous_hand_grasp_reconstruction.pdf) | Único da biblioteca que decodifica abertura da mão (juntas dos dedos), componente da pose alvo (abertura da garra). |
| 01 | [Korik2019_decoding_imagined_3D_arm_trajectories](01_decodificacao_continua/Korik2019_decoding_imagined_3D_arm_trajectories.pdf) | Precedente linear de trajetória a partir de MI e evidência honesta de que o offline não se transfere fácil para o online. |
| 01 | [Wang2023_review_motion_trajectory_reconstruction](01_decodificacao_continua/Wang2023_review_motion_trajectory_reconstruction.pdf) | Mapa do estado da arte para o capítulo de revisão e para justificar as escolhas de métrica e de baseline linear. |
| 02 | [Luciw2014_WAY_EEG_GAL_dataset](02_datasets/Luciw2014_WAY_EEG_GAL_dataset.pdf) | Dataset do baseline Ridge e do pré-treino da SAND-Pose. |
| 02 | [Cai2026_IACKD_intention_action_hand_kinematics_dataset](02_datasets/Cai2026_IACKD_intention_action_hand_kinematics_dataset.pdf) | Segundo dataset público com EEG + cinemática contínua da mão (mesmo grupo do SAND). |
| 03 | [Mulla2025_two_cameras_markerless_hand_tracking](03_ground_truth_movimento/Mulla2025_two_cameras_markerless_hand_tracking.pdf) | Justifica o setup de ground truth com poucas câmeras e dá métricas de erro para comparar com o nosso Kinect/MediaPipe/estéreo. |
| 03 | [Jaruchokphuriwaj2024_hand_pose_depth_camera_IMU](03_ground_truth_movimento/Jaruchokphuriwaj2024_hand_pose_depth_camera_IMU.pdf) | Precedente direto da fusão câmera de profundidade + IMU para posição e orientação da mão (pose = xyz + R). |
| 03 | [Chang2015_Kinect_IMU_orientation_calibration](03_ground_truth_movimento/Chang2015_Kinect_IMU_orientation_calibration.pdf) | Aplicável à calibração da IMU no antebraço/mão contra o esqueleto do Kinect no nosso protocolo de coleta. |
| 04 | [DelPup2025_data_partitioning_EEG_deep_learning](04_metodologia_dl_eeg/DelPup2025_data_partitioning_EEG_deep_learning.pdf) | Guia para o split do WAY-EEG-GAL e dos dados próprios (por sujeito/sessão, aninhado). |
| 04 | [DelPup2024_role_of_EEG_preprocessing_deep_learning](04_metodologia_dl_eeg/DelPup2024_role_of_EEG_preprocessing_deep_learning.pdf) | Justifica um pré-processamento enxuto antes da rede e a comparação controlada de pipelines. |
| 04 | Kang2024_ICA_artifact_removal_does_not_improve_DL (sem PDF) | Argumento para não depender de ICA no pipeline online/embarcado. |
| 05 | [Kibrislioglu2026_Motion_Net_motion_artifact_removal](05_artefatos_eeg/Kibrislioglu2026_Motion_Net_motion_artifact_removal.pdf) | Diretamente relevante porque a execução motora (seeding) gera artefato de movimento no EEG. |
| 06 | [McFarland2000_mu_beta_topographies_MI_vs_ME](06_neurofisiologia_me_mi/McFarland2000_mu_beta_topographies_MI_vs_ME.pdf) | Evidência central da hipótese ME→MI: execução e imagética compartilham padrões espaciais de ritmo sensório-motor. |
| 06 | [Ehrsson2003_imagery_body_part_specific_motor_cortex](06_neurofisiologia_me_mi/Ehrsson2003_imagery_body_part_specific_motor_cortex.pdf) | Base neuroanatômica da sobreposição ME/MI usada na hipótese de transferência. |

## 01_decodificacao_continua — Decodificação contínua de trajetória/pose (arquitetura da rede)

### ★★★ Fu2026_SAND_spectral_attention_hand_kinematics

- **Referência:** Fu; Fang; Xu et al. (2026). SAND: Spectral-Attention Neural Decoding of Hand Kinematics from Low-Frequency EEG Dynamics. IEEE transactions on bio-medical engineering. doi:10.1109/TBME.2026.3694935
- **Arquivo:** [`01_decodificacao_continua/Fu2026_SAND_spectral_attention_hand_kinematics.pdf`](01_decodificacao_continua/Fu2026_SAND_spectral_attention_hand_kinematics.pdf)
- **Resumo:** SAND: rede de dois ramos (embedding espectral no domínio da frequência + ramo temporal com Transformer) para reconstruir trajetória 2D/3D da mão a partir de EEG de baixa frequência. No WAY-EEG-GAL (5-fold) chega a Pearson r de 0,96/0,95/0,93 em x/y/z, 0,07 a 0,13 acima dos baselines; validado também em dataset próprio 2D (r 0,90/0,96) e com DTW.
- **Relevância para a tese:** Base direta da SAND-Pose. Define a arquitetura de referência, o dataset (WAY-EEG-GAL), a faixa de frequência (baixa) e a métrica (Pearson por eixo) que o baseline Ridge precisa reproduzir. Atenção: o 5-fold pode ser intra-sujeito/por trial; checar vazamento (ver Del Pup 2025).

### ★★★ Kwon2026_E2T_EEG_to_trajectory_transformer

- **Referência:** Kwon; Jeong; Lee (2026). E2T: EEG-to-Trajectory Transformer for Motor Imagery-Based Fully-DoF Motion Prediction. IEEE transactions on neural systems and rehabilitation engineering : a publication of the IEEE Engineering in Medicine and Biology Society. doi:10.1109/TNSRE.2026.3683431
- **Arquivo:** [`01_decodificacao_continua/Kwon2026_E2T_EEG_to_trajectory_transformer.pdf`](01_decodificacao_continua/Kwon2026_E2T_EEG_to_trajectory_transformer.pdf)
- **Resumo:** E2T: filtros convolucionais Sinc adaptativos em frequência + encoder temporal Transformer + ensemble para prever trajetória 3D contínua do membro superior. Paradigma próprio em que cada trial tem execução motora (ME) seguida de imagética (MI) em quatro direções 3D. r médio 0,77 (ME) e 0,71 (MI); generaliza para tarefas MI não vistas com calibração reduzida.
- **Relevância para a tese:** O artigo mais próximo da hipótese da tese (ME como seeding para MI). Desenho ME→MI no mesmo trial, comparação ME x MI com a mesma métrica e argumento de calibração reduzida. Referência para o protocolo piloto e para o ramo Sinc da arquitetura multiescala.

### ★★★ Zhu2026_M3T_attention_multiscale_trajectory

- **Referência:** Zhu; Jiang; Huang et al. (2026). M3T-attention: a multi-level multi-scale temporal attention transformer for EEG hand movement trajectory decoding. Cognitive neurodynamics. doi:10.1007/s11571-025-10403-1
- **Arquivo:** [`01_decodificacao_continua/Zhu2026_M3T_attention_multiscale_trajectory.pdf`](01_decodificacao_continua/Zhu2026_M3T_attention_multiscale_trajectory.pdf)
- **Resumo:** M3T-Attention: Transformer com atenção temporal multinível e multiescala, fusão por atenção cruzada entre escalas; mapeia EEG 0,5 a 12 Hz para posição, velocidade e aceleração 3D do punho. Treinado no WAY-EEG-GAL: PCC 0,88/0,88/0,87 (x/y/z). Código aberto (github.com/jjspp/M3T_Attention).
- **Relevância para a tese:** Segundo trabalho no WAY-EEG-GAL com código disponível: útil para reproduzir pré-processamento e split e comparar com SAND. Reforça a banda baixa (<12 Hz) e mostra que prever velocidade/aceleração junto com a posição é viável.

### ★★★ Wang2023_MTRT_motion_trajectory_transformer

- **Referência:** Wang; Li; Gong et al. (2023). MTRT: Motion Trajectory Reconstruction Transformer for EEG-Based BCI Decoding. IEEE transactions on neural systems and rehabilitation engineering : a publication of the IEEE Engineering in Medicine and Biology Society. doi:10.1109/TNSRE.2023.3275172
- **Arquivo:** [`01_decodificacao_continua/Wang2023_MTRT_motion_trajectory_transformer.pdf`](01_decodificacao_continua/Wang2023_MTRT_motion_trajectory_transformer.pdf)
- **Resumo:** MTRT: Transformer que reconstrói a trajetória de ombro, cotovelo e punho a partir de EEG, usando a geometria óssea do membro (comprimentos dos segmentos) como restrição de reconstrução. Dataset próprio de 20 sujeitos com movimentos da língua de sinais chinesa e EEG sincronizado com pontos articulares.
- **Relevância para a tese:** Mostra como impor restrições cinemáticas (comprimento de segmentos) na saída da rede, ideia diretamente aplicável à pose da mão (cadeia de juntas) na SAND-Pose. Também é precedente de ground truth por pontos articulares (câmera), como no nosso setup Kinect/MediaPipe.

### ★★★ Tang2024_continuous_hand_grasp_reconstruction

- **Referência:** Tang; Robinson; Fu et al. (2024). Reconstruction of Continuous Hand Grasp Movement from EEG Using Deep Learning. Annual International Conference of the IEEE Engineering in Medicine and Biology Society. IEEE Engineering in Medicine and Biology Society. Annual International Conference. doi:10.1109/EMBC53108.2024.10781850
- **Arquivo:** [`01_decodificacao_continua/Tang2024_continuous_hand_grasp_reconstruction.pdf`](01_decodificacao_continua/Tang2024_continuous_hand_grasp_reconstruction.pdf)
- **Resumo:** Reconstrução contínua de 8 ângulos de juntas dos dedos durante abrir/fechar a mão, com EEG de 20 sujeitos. Melhor modelo: CNN com atenção, r médio 0,63. Propõe métrica post-hoc de detecção de ciclos de preensão (83,5% detectados) e usa XAI para topografia.
- **Relevância para a tese:** Único da biblioteca que decodifica abertura da mão (juntas dos dedos), componente da pose alvo (abertura da garra). Dá uma ordem de grandeza realista (r≈0,6) e a ideia de métrica por evento (ciclo de preensão) além da correlação.

### ★★★ Korik2019_decoding_imagined_3D_arm_trajectories

- **Referência:** Korik; Sosnik; Siddique et al. (2019). Decoding Imagined 3D Arm Movement Trajectories From EEG to Control Two Virtual Arms-A Pilot Study. Frontiers in neurorobotics. doi:10.3389/fnbot.2019.00094
- **Arquivo:** [`01_decodificacao_continua/Korik2019_decoding_imagined_3D_arm_trajectories.pdf`](01_decodificacao_continua/Korik2019_decoding_imagined_3D_arm_trajectories.pdf)
- **Resumo:** Decodificação de trajetórias 3D imaginadas do braço (MI) com regressão linear múltipla sobre PSD de mu, beta e gama baixa, para controlar dois braços virtuais online. Offline a classificação do alvo pela trajetória foi acima do acaso (45% vs 33%); online ficou no nível do acaso. Compara com FBCSP.
- **Relevância para a tese:** Precedente linear de trajetória a partir de MI e evidência honesta de que o offline não se transfere fácil para o online. Bom para a discussão de limitações e para justificar o baseline linear (Ridge).

### ★★★ Wang2023_review_motion_trajectory_reconstruction

- **Referência:** Wang; Cao; Zhou et al. (2023). A comprehensive review on motion trajectory reconstruction for EEG-based brain-computer interface. Frontiers in neuroscience. doi:10.3389/fnins.2023.1086472
- **Arquivo:** [`01_decodificacao_continua/Wang2023_review_motion_trajectory_reconstruction.pdf`](01_decodificacao_continua/Wang2023_review_motion_trajectory_reconstruction.pdf)
- **Resumo:** Revisão de reconstrução de trajetória de membros por EEG: diferenças ME x MI, espaços 2D/3D, paradigmas, pré-processamento, seleção de atributos, decodificadores (lineares, Kalman, deep learning) e métricas de avaliação; problemas em aberto.
- **Relevância para a tese:** Mapa do estado da arte para o capítulo de revisão e para justificar as escolhas de métrica e de baseline linear.


## 02_datasets — Datasets

### ★★★ Luciw2014_WAY_EEG_GAL_dataset

- **Referência:** Luciw; Jarocka; Edin (2014). Multi-channel EEG recordings during 3,936 grasp and lift trials with varying weight and friction. Scientific data. doi:10.1038/sdata.2014.47
- **Arquivo:** [`02_datasets/Luciw2014_WAY_EEG_GAL_dataset.pdf`](02_datasets/Luciw2014_WAY_EEG_GAL_dataset.pdf)
- **Resumo:** Descrição do WAY-EEG-GAL: 12 participantes, 3.936 trials de alcançar-pegar-levantar um objeto com peso e atrito variáveis. EEG 32 canais, EMG de 5 músculos, posição 3D da mão e do objeto, forças/torques, 16 eventos e 18 medidas de comportamento por trial.
- **Relevância para a tese:** Dataset do baseline Ridge e do pré-treino da SAND-Pose. Referência obrigatória para a descrição de dados, eventos (ex.: LiftOff) e para definir as janelas.

### ★★★ Cai2026_IACKD_intention_action_hand_kinematics_dataset

- **Referência:** Cai; Fu; Wang et al. (2026). Intention-Action Conflict EEG-Hand Kinematics Dataset for Unimanual Control under Congruent and Incongruent Conditions. Scientific data. doi:10.1038/s41597-026-07146-x
- **Arquivo:** [`02_datasets/Cai2026_IACKD_intention_action_hand_kinematics_dataset.pdf`](02_datasets/Cai2026_IACKD_intention_action_hand_kinematics_dataset.pdf)
- **Resumo:** IACKD: 15 participantes, 7.040 trials de controle unimanual com condições congruente/incongruente entre intenção e ação. EEG Neuroscan 32 canais a 1024 Hz e trajetória 3D da mão com Leap Motion a 170 Hz, alinhados (resíduo <30 ms em >99% dos trials), com scripts de pré-processamento.
- **Relevância para a tese:** Segundo dataset público com EEG + cinemática contínua da mão (mesmo grupo do SAND). Candidato a validação cruzada de dataset e exemplo de como documentar sincronização EEG-tracking.

### ★★ Dreyer2023_large_EEG_database_MI_users_profile

- **Referência:** Dreyer, P.; Roc, A.; Pillette, L.; Rimbert, S.; Lotte, F. (2023). A large EEG database with users' profile information for motor imagery brain-computer interface research. Scientific Data. doi:10.1038/s41597-023-02445-z
- **Arquivo:** [`02_datasets/Dreyer2023_large_EEG_database_MI_users_profile.pdf`](02_datasets/Dreyer2023_large_EEG_database_MI_users_profile.pdf)
- **Resumo:** Base de EEG de 87 participantes em MI mão direita/esquerda (240 trials por sessão, >20.800 trials), com perfil demográfico, de personalidade e cognitivo, e códigos OpenViBE.
- **Relevância para a tese:** Fonte grande para pré-treino/validação da tarefa secundária de classificação MI e para discutir variabilidade entre usuários. (PDF estava na pasta do Citavi sem referência ligada.)

### ★★ Brunner2008_BCI_Competition_IV_2a

- **Referência:** Brunner (2008). BCI Competition Dataset 2A 2008.
- **Arquivo:** [`02_datasets/Brunner2008_BCI_Competition_IV_2a.pdf`](02_datasets/Brunner2008_BCI_Competition_IV_2a.pdf)
- **Resumo:** Descrição do BCI Competition IV 2a (Graz): 9 sujeitos, 4 classes de MI (mão esquerda, direita, pés, língua), 22 canais EEG + 3 EOG, duas sessões.
- **Relevância para a tese:** Benchmark padrão para a tarefa secundária de classificação MI (EEGNet já rodado no projeto).

### ★★ Leeb2008_BCI_Competition_IV_2b

- **Referência:** Brunner (s.d.). BCI Competition 2008 2B.
- **Arquivo:** [`02_datasets/Leeb2008_BCI_Competition_IV_2b.pdf`](02_datasets/Leeb2008_BCI_Competition_IV_2b.pdf)
- **Resumo:** Descrição do BCI Competition IV 2b (Graz): 9 sujeitos, MI mão esquerda x direita, 3 canais bipolares (C3, Cz, C4), 5 sessões com e sem feedback.
- **Relevância para a tese:** Benchmark de MI com poucos canais, útil se o hardware final tiver montagem reduzida.

### ★★ Blankertz2007_Berlin_BCI_dataset

- **Referência:** Blankertz; Dornhege; Krauledat et al. (2007). The non-invasive Berlin Brain-Computer Interface: fast acquisition of effective performance in untrained subjects dataset 1A. NeuroImage. doi:10.1016/j.neuroimage.2007.01.051
- **Arquivo:** [`02_datasets/Blankertz2007_Berlin_BCI_dataset.pdf`](02_datasets/Blankertz2007_Berlin_BCI_dataset.pdf)
- **Resumo:** Berlin BCI: aquisição rápida de desempenho em usuários não treinados com CSP + classificador linear, a partir de calibração curta.
- **Relevância para a tese:** Referência clássica de calibração curta e da abordagem "máquina aprende" em vez de treinar o usuário; também origem do dataset 1a.

### ★ Goldberger2000_PhysioNet

- **Referência:**  (s.d.). PhysioBank, PhysioToolkit, and PhysioNet.
- **Arquivo:** não copiado (original no Citavi: `goldberger-et-al-2000-physiobank-physiotoolkit-and-physionet.pdf`)
- **Resumo:** Artigo de referência do PhysioBank/PhysioToolkit/PhysioNet.
- **Relevância para a tese:** Citação obrigatória se usar datasets do PhysioNet (ex.: EEG Motor Movement/Imagery).


## 03_ground_truth_movimento — Ground truth de movimento (câmera, Kinect, IMU)

### ★★★ Mulla2025_two_cameras_markerless_hand_tracking

- **Referência:** Mulla; Majoni; Tilley et al. (2025). Two cameras can be as good as four for markerless hand tracking during simple finger movements. Journal of biomechanics. doi:10.1016/j.jbiomech.2025.112534
- **Arquivo:** [`03_ground_truth_movimento/Mulla2025_two_cameras_markerless_hand_tracking.pdf`](03_ground_truth_movimento/Mulla2025_two_cameras_markerless_hand_tracking.pdf)
- **Resumo:** Combina pipelines markerless abertos (MediaPipe + triangulação) para rastrear dedos e compara 2 x 4 câmeras contra referência: duas câmeras bem posicionadas bastam para movimentos simples dos dedos.
- **Relevância para a tese:** Justifica o setup de ground truth com poucas câmeras e dá métricas de erro para comparar com o nosso Kinect/MediaPipe/estéreo.

### ★★★ Jaruchokphuriwaj2024_hand_pose_depth_camera_IMU

- **Referência:** Jaruchokphuriwaj, T.; Varagul, J. (2024). Accurate hand pose estimation using depth camera and IMU. International Journal of Mechanical and Production Engineering 12(7), 20-23.
- **Arquivo:** [`03_ground_truth_movimento/Jaruchokphuriwaj2024_hand_pose_depth_camera_IMU.pdf`](03_ground_truth_movimento/Jaruchokphuriwaj2024_hand_pose_depth_camera_IMU.pdf)
- **Resumo:** Estimativa de pose da mão com câmera de profundidade (RealSense D435) + IMU (Witmotion JY61P); MediaPipe para pontos da mão. Erro médio de posição 2,33 mm; erros de ângulo yaw 0,057°, roll 0,45°, pitch 0,34°.
- **Relevância para a tese:** Precedente direto da fusão câmera de profundidade + IMU para posição e orientação da mão (pose = xyz + R). Hardware diferente do nosso (não é Kinect v2). Obs.: no Citavi o título está errado ("Area efficient... carry select adder").

### ★★★ Chang2015_Kinect_IMU_orientation_calibration

- **Referência:** Chang, H.-I.; Desai, V.; Santana, O. et al. (2015). Opportunistic calibration of sensor orientation using the Kinect and inertial measurement unit sensor fusion. Proc. Conference on Wireless Health (ACM). doi:10.1145/2811780.2811927
- **Arquivo:** [`03_ground_truth_movimento/Chang2015_Kinect_IMU_orientation_calibration.pdf`](03_ground_truth_movimento/Chang2015_Kinect_IMU_orientation_calibration.pdf)
- **Resumo:** Calibração oportunista da orientação de IMUs mal posicionados usando fusão com o Kinect, sem posturas de calibração dedicadas.
- **Relevância para a tese:** Aplicável à calibração da IMU no antebraço/mão contra o esqueleto do Kinect no nosso protocolo de coleta.

### ★★ Zheng2026_ML_improve_Kinect_motion_capture

- **Referência:** Zheng; Wildt; Zhang et al. (2026). A machine learning approach to improve Kinect-based motion capture in manual material handling. Expert Systems with Applications. doi:10.1016/j.eswa.2026.132917
- **Arquivo:** [`03_ground_truth_movimento/Zheng2026_ML_improve_Kinect_motion_capture.pdf`](03_ground_truth_movimento/Zheng2026_ML_improve_Kinect_motion_capture.pdf)
- **Resumo:** Usa Azure Kinect com aprendizado de máquina para corrigir erros de oclusão e melhorar a precisão de captura de movimento markerless em manuseio de cargas, com arquitetura em três camadas (setup, modelo, avaliação).
- **Relevância para a tese:** Mostra limitações do Kinect (oclusão) e correção por ML; útil para discutir a qualidade do ground truth Kinect.

### ★★ Minh2019_motion_tracking_glove_IMU

- **Referência:** Minh; Katushin; Pumwa (2019). Motion tracking glove for augmented reality and virtual reality. Paladyn, Journal of Behavioral Robotics. doi:10.1515/pjbr-2019-0012
- **Arquivo:** [`03_ground_truth_movimento/Minh2019_motion_tracking_glove_IMU.pdf`](03_ground_truth_movimento/Minh2019_motion_tracking_glove_IMU.pdf)
- **Resumo:** Luva de baixo custo (<100) só com IMUs para rastrear mão/braço em tempo real e animar um braço robótico 3D.
- **Relevância para a tese:** Alternativa/complemento de ground truth por IMU para orientação e dedos.


## 04_metodologia_dl_eeg — Metodologia de ML/DL em EEG (split, pré-processamento, poucos dados, métricas)

### ★★★ DelPup2025_data_partitioning_EEG_deep_learning

- **Referência:** Del Pup; Zanola; Tshimanga et al. (2025). The role of data partitioning on the performance of EEG-based deep learning models in supervised cross-subject analysis: A preliminary study. Computers in biology and medicine. doi:10.1016/j.compbiomed.2025.110608
- **Arquivo:** [`04_metodologia_dl_eeg/DelPup2025_data_partitioning_EEG_deep_learning.pdf`](04_metodologia_dl_eeg/DelPup2025_data_partitioning_EEG_deep_learning.pdf)
- **Resumo:** Compara cinco esquemas de validação cruzada em três tarefas e quatro redes (ShallowConvNet, EEGNet, DeepConvNet, ResNet temporal), >100 mil modelos. Validação por sujeito e esquemas aninhados (N-LNSO) evitam vazamento; esquemas não aninhados inflam o desempenho e favorecem modelos grandes.
- **Relevância para a tese:** Guia para o split do WAY-EEG-GAL e dos dados próprios (por sujeito/sessão, aninhado). Essencial para não superestimar a SAND-Pose frente ao Ridge.

### ★★★ DelPup2024_role_of_EEG_preprocessing_deep_learning

- **Referência:** Del Pup; Zanola; Tshimanga et al. (27/11/2024). The more, the better? Evaluating the role of EEG preprocessing for deep  learning applications.
- **Arquivo:** [`04_metodologia_dl_eeg/DelPup2024_role_of_EEG_preprocessing_deep_learning.pdf`](04_metodologia_dl_eeg/DelPup2024_role_of_EEG_preprocessing_deep_learning.pdf)
- **Resumo:** Avalia níveis de pré-processamento (bruto, filtragem mínima, pipelines com remoção automática de artefatos) em seis tarefas e quatro arquiteturas (4.800 treinos). Pré-processamento mínimo costuma bastar; pipelines complexos nem sempre ajudam.
- **Relevância para a tese:** Justifica um pré-processamento enxuto antes da rede e a comparação controlada de pipelines.

### ★★★ Kang2024_ICA_artifact_removal_does_not_improve_DL

- **Referência:** Kang; Chen; Wallraven (2024). I see artifacts: ICA-based EEG artifact removal does not improve deep network decoding across three BCI tasks. Journal of neural engineering. doi:10.1088/1741-2552/ad788e
- **Arquivo:** não copiado (sem PDF no Citavi)
- **Resumo:** Testa Infomax e AMICA com rejeição por ICLabel, MARA ou nenhuma em três datasets e três redes: rejeitar componentes ICA traz ganho no máximo pequeno para a decodificação, com alto custo computacional.
- **Relevância para a tese:** Argumento para não depender de ICA no pipeline online/embarcado. (Sem PDF no Citavi; não copiado.)

### ★★ Gotz2022_training_examples_vs_parameters

- **Referência:** Götz; Göb; Sawant et al. (2022). Number of necessary training examples for Neural Networks with different number of trainable parameters. Journal of pathology informatics. doi:10.1016/j.jpi.2022.100114
- **Arquivo:** [`04_metodologia_dl_eeg/Gotz2022_training_examples_vs_parameters.pdf`](04_metodologia_dl_eeg/Gotz2022_training_examples_vs_parameters.pdf)
- **Resumo:** Relação entre número de parâmetros treináveis de uma CNN e número de exemplos necessários para atingir dada acurácia (imagens histológicas).
- **Relevância para a tese:** Argumento para dimensionar a SAND-Pose ao tamanho do nosso dataset (poucos sujeitos).

### ★★ Brigato2020_close_look_deep_learning_small_data

- **Referência:** Brigato, L.; Iocchi, L. (2020). A close look at deep learning with small data. arXiv:2003.12843 / ICPR 2020.
- **Arquivo:** [`04_metodologia_dl_eeg/Brigato2020_close_look_deep_learning_small_data.pdf`](04_metodologia_dl_eeg/Brigato2020_close_look_deep_learning_small_data.pdf)
- **Resumo:** Experimentos com várias arquiteturas em regime de poucos dados: complexidade do modelo é fator crítico; modelos menores e aumento de dados podem superar o estado da arte nesse regime.
- **Relevância para a tese:** Mesmo uso que Götz 2022: justificar redes compactas e baselines simples.

### ★★ Arpaia2022_metrological_analysis_MI_classification

- **Referência:** Arpaia; Esposito; Natalizio et al. (2022). How to successfully classify EEG in motor imagery BCI: a metrological analysis of the state of the art. Journal of neural engineering. doi:10.1088/1741-2552/ac74e0
- **Arquivo:** [`04_metodologia_dl_eeg/Arpaia2022_metrological_analysis_MI_classification.pdf`](04_metodologia_dl_eeg/Arpaia2022_metrological_analysis_MI_classification.pdf)
- **Resumo:** Revisão metrológica da classificação de MI: acurácia com incerteza, repetibilidade e reprodutibilidade; mostra que muitos resultados não são comparáveis.
- **Relevância para a tese:** Base para reportar métricas com incerteza e estatística entre sujeitos (ver docs/ESTADO_DA_ARTE_ESTATISTICA.md).

### ★★ Lotte2018_review_classification_algorithms_BCI

- **Referência:** Lotte; Bougrain; Cichocki et al. (2018). A review of classification algorithms for EEG-based brain-computer interfaces: a 10 year update. Journal of neural engineering. doi:10.1088/1741-2552/aab2f2
- **Arquivo:** [`04_metodologia_dl_eeg/Lotte2018_review_classification_algorithms_BCI.pdf`](04_metodologia_dl_eeg/Lotte2018_review_classification_algorithms_BCI.pdf)
- **Resumo:** Revisão de 10 anos (2007-2017) de classificadores para BCI-EEG: geometria Riemanniana, transferência, deep learning, tensores, aprendizado adaptativo; recomendações práticas.
- **Relevância para a tese:** Referência de revisão de ML para o capítulo teórico e para a tarefa de classificação MI.

### ★★ Wierzgala2018_signal_processing_MI_BCI_meta_analysis

- **Referência:** Wierzgała; Zapała; Wojcik et al. (2018). Most Popular Signal Processing Methods in Motor-Imagery BCI: A Review and Meta-Analysis. Frontiers in neuroinformatics. doi:10.3389/fninf.2018.00078
- **Arquivo:** [`04_metodologia_dl_eeg/Wierzgala2018_signal_processing_MI_BCI_meta_analysis.pdf`](04_metodologia_dl_eeg/Wierzgala2018_signal_processing_MI_BCI_meta_analysis.pdf)
- **Resumo:** Revisão e meta-análise de 131 artigos de MI-BCI (1997-2017): métodos de pré-processamento, extração de atributos e classificação mais usados.
- **Relevância para a tese:** Fonte para justificar escolhas clássicas (filtros, CSP, LDA/SVM) do baseline.

### ★★ Bashashati2007_survey_signal_processing_BCI

- **Referência:** Bashashati; Fatourechi; Ward et al. (2007). A survey of signal processing algorithms in brain-computer interfaces based on electrical brain signals. Journal of neural engineering. doi:10.1088/1741-2560/4/2/R03
- **Arquivo:** [`04_metodologia_dl_eeg/Bashashati2007_survey_signal_processing_BCI.pdf`](04_metodologia_dl_eeg/Bashashati2007_survey_signal_processing_BCI.pdf)
- **Resumo:** Levantamento de todos os métodos de processamento de sinais em BCIs por sinais elétricos publicados até 2006.
- **Relevância para a tese:** Referência histórica de processamento de sinais para o capítulo teórico.

### ★ Hand2012_assessing_classification_performance

- **Referência:** Hand (2012). Assessing the Performance of Classification Methods. International Statistical Review. doi:10.1111/j.1751-5823.2012.00183.x
- **Arquivo:** não copiado (original no Citavi: `hand2012.pdf`)
- **Resumo:** Discussão de métricas de desempenho de classificadores e suas armadilhas.
- **Relevância para a tese:** Apoio para métricas da tarefa secundária de classificação.

### ★ Cohen1960_kappa_coefficient

- **Referência:** Cohen (1960). A Coefficient of Agreement for Nominal Scales.
- **Arquivo:** não copiado (original no Citavi: `cohen1960.pdf`)
- **Resumo:** Artigo original do coeficiente kappa.
- **Relevância para a tese:** Citação do kappa usado no BCI Competition IV 2a.


## 05_artefatos_eeg — Artefatos de EEG (movimento, ocular, muscular)

### ★★★ Kibrislioglu2026_Motion_Net_motion_artifact_removal

- **Referência:** Kibrislioglu; Laleg-Kirati (2026). Motion Artifact Removal from EEG Signals Using the Motion-Net Deep Learning Algorithm. Biomedical Signal Processing and Control. doi:10.1016/j.bspc.2025.108877
- **Arquivo:** [`05_artefatos_eeg/Kibrislioglu2026_Motion_Net_motion_artifact_removal.pdf`](05_artefatos_eeg/Kibrislioglu2026_Motion_Net_motion_artifact_removal.pdf)
- **Resumo:** Motion-Net: CNN (U-Net) por sujeito com atributos de grafo de visibilidade para remover artefato de movimento em EEG móvel, treinada com referências reais. Redução média de artefato 86%, ganho de SNR de 20 dB.
- **Relevância para a tese:** Diretamente relevante porque a execução motora (seeding) gera artefato de movimento no EEG. Referência para o tratamento de artefato nos trials de ME.

### ★★ Chuang2025_ART_artifact_removal_transformer

- **Referência:** Chuang; Chang; Huang et al. (2025). Augmenting brain-computer interfaces with ART: An artifact removal transformer for reconstructing multichannel EEG signals. NeuroImage. doi:10.1016/j.neuroimage.2025.121123
- **Arquivo:** [`05_artefatos_eeg/Chuang2025_ART_artifact_removal_transformer.pdf`](05_artefatos_eeg/Chuang2025_ART_artifact_removal_transformer.pdf)
- **Resumo:** ART: Transformer de ponta a ponta para remover vários tipos de artefato em EEG multicanal, treinado com pares ruidoso-limpo gerados por ICA; melhora a decodificação de BCI.
- **Relevância para a tese:** Opção de denoising multicanal com Transformer, compatível com a família de arquiteturas da tese.

### ★★ Chuang2022_IC_U_Net_denoising_autoencoder

- **Referência:** Chuang; Chang; Huang et al. (2022). IC-U-Net: A U-Net-based Denoising Autoencoder Using Mixtures of Independent Components for Automatic EEG Artifact Removal. NeuroImage. doi:10.1016/j.neuroimage.2022.119586
- **Arquivo:** [`05_artefatos_eeg/Chuang2022_IC_U_Net_denoising_autoencoder.pdf`](05_artefatos_eeg/Chuang2022_IC_U_Net_denoising_autoencoder.pdf)
- **Resumo:** IC-U-Net: autoencoder U-Net treinado com misturas de componentes ICA cerebrais e não cerebrais, com ensemble de perdas, para remoção automática de artefatos.
- **Relevância para a tese:** Precursor do ART; alternativa de denoising aprendido.

### ★★ Zhang2021_EEGdenoiseNet_benchmark

- **Referência:** Zhang; Zhao; Wei et al. (2021). EEGdenoiseNet: a benchmark dataset for deep learning solutions of EEG denoising. Journal of neural engineering. doi:10.1088/1741-2552/ac2bf8
- **Arquivo:** [`05_artefatos_eeg/Zhang2021_EEGdenoiseNet_benchmark.pdf`](05_artefatos_eeg/Zhang2021_EEGdenoiseNet_benchmark.pdf)
- **Resumo:** EEGdenoiseNet: dataset benchmark para denoising com deep learning (4.514 segmentos limpos, 3.400 de EOG, 5.598 de EMG) e baselines.
- **Relevância para a tese:** Benchmark para testar qualquer módulo de denoising antes de usar nos dados próprios.

### ★★ Yu2022_DeepSeparator_embedding_decomposition

- **Referência:** Yu; Li; Lou et al. (2022). Embedding decomposition for artifacts removal in EEG signals. Journal of neural engineering. doi:10.1088/1741-2552/ac63eb
- **Arquivo:** [`05_artefatos_eeg/Yu2022_DeepSeparator_embedding_decomposition.pdf`](05_artefatos_eeg/Yu2022_DeepSeparator_embedding_decomposition.pdf)
- **Resumo:** DeepSeparator: encoder-decompositor-decoder que separa sinal neural e artefato no espaço de embedding e reconstrói o EEG limpo.
- **Relevância para a tese:** Arquitetura de denoising aprendido; referência para comparação.

### ★★ Jiang2025_CLEnet_attention_artifact_removal

- **Referência:** Jiang; Tong; Wu et al. (2025). A novel EEG artifact removal algorithm based on an advanced attention mechanism. Scientific reports. doi:10.1038/s41598-025-98653-1
- **Arquivo:** [`05_artefatos_eeg/Jiang2025_CLEnet_attention_artifact_removal.pdf`](05_artefatos_eeg/Jiang2025_CLEnet_attention_artifact_removal.pdf)
- **Resumo:** CLEnet: CNN + LSTM com atenção para remover artefatos conhecidos e desconhecidos em EEG multicanal.
- **Relevância para a tese:** Mais uma alternativa de denoising com atenção, para a revisão.

### ★★ Alkhoury2025_ARMBR_blink_artifact_removal

- **Referência:** Alkhoury; Scanavini; Louviot et al. (2025). Artifact-reference multivariate backward regression (ARMBR): a novel method for EEG blink artifact removal with minimal data requirements. Journal of neural engineering. doi:10.1088/1741-2552/ade566
- **Arquivo:** [`05_artefatos_eeg/Alkhoury2025_ARMBR_blink_artifact_removal.pdf`](05_artefatos_eeg/Alkhoury2025_ARMBR_blink_artifact_removal.pdf)
- **Resumo:** ARMBR: remoção leve de piscadas por regressão multivariada retrógrada com referência de artefato, exigindo poucos dados de treino; comparado a SSP, regressão, ICA.
- **Relevância para a tese:** Remoção de piscadas leve e adequada a pipeline online/embarcado.

### ★★ Azhar2024_CNN_ocular_myogenic_artifact_removal

- **Referência:** Azhar; Shafique; Amjad (2024). A Convolutional Neural Network for the Removal of Simultaneous Ocular and Myogenic Artifacts from EEG Signals. Electronics. doi:10.3390/electronics13224576
- **Arquivo:** [`05_artefatos_eeg/Azhar2024_CNN_ocular_myogenic_artifact_removal.pdf`](05_artefatos_eeg/Azhar2024_CNN_ocular_myogenic_artifact_removal.pdf)
- **Resumo:** CNN para remover simultaneamente artefatos oculares e miogênicos do EEG.
- **Relevância para a tese:** EMG facial/de pescoço é esperado durante a execução; referência de remoção conjunta.

### ★★ Nahmias2021_signal_quality_ocular_motion_artifacts

- **Referência:** Nahmias; Kontson (2021). Quantifying Signal Quality From Unimodal and Multimodal Sources: Application to EEG With Ocular and Motion Artifacts. Frontiers in neuroscience. doi:10.3389/fnins.2021.566004
- **Arquivo:** [`05_artefatos_eeg/Nahmias2021_signal_quality_ocular_motion_artifacts.pdf`](05_artefatos_eeg/Nahmias2021_signal_quality_ocular_motion_artifacts.pdf)
- **Resumo:** Métodos bayesianos e de deep learning para pontuar a qualidade do sinal EEG com artefatos oculares e de movimento, usando fontes uni e multimodais.
- **Relevância para a tese:** Útil para um índice de qualidade por trial (rejeição/peso) nos dados próprios com movimento.

### ★★ Soghoyan2021_ALICE_IC_labeling_toolbox

- **Referência:** Soghoyan; Ledovsky; Nekrashevich et al. (2021). A Toolbox and Crowdsourcing Platform for Automatic Labeling of Independent Components in Electroencephalography. Frontiers in neuroinformatics. doi:10.3389/fninf.2021.720229
- **Arquivo:** [`05_artefatos_eeg/Soghoyan2021_ALICE_IC_labeling_toolbox.pdf`](05_artefatos_eeg/Soghoyan2021_ALICE_IC_labeling_toolbox.pdf)
- **Resumo:** ALICE: toolbox e plataforma de crowdsourcing para rotular componentes independentes do EEG; mostra baixa concordância entre especialistas.
- **Relevância para a tese:** Apoio caso o projeto use ICA para análise offline.

### ★★ Lopes2021_automatic_artifact_removal_deep_CNN

- **Referência:** Lopes; Leal; Medeiros et al. (2021). Automatic Electroencephalogram Artifact Removal Using Deep Convolutional Neural Networks. IEEE Access. doi:10.1109/ACCESS.2021.3125728
- **Arquivo:** [`05_artefatos_eeg/Lopes2021_automatic_artifact_removal_deep_CNN.pdf`](05_artefatos_eeg/Lopes2021_automatic_artifact_removal_deep_CNN.pdf)
- **Resumo:** CNN profunda para remoção automática de artefatos em EEG de longa duração (base EPILEPSIAE).
- **Relevância para a tese:** Referência de denoising por CNN para a revisão.

### ★ Chiu2022_cardiogenic_artifact_single_channel

- **Referência:** Chiu; Huwiler; Ferster et al. (2022). Get rid of the beat in mobile EEG applications: A framework towards automated cardiogenic artifact detection and removal in single-channel EEG. Biomedical Signal Processing and Control. doi:10.1016/j.bspc.2021.103220
- **Arquivo:** não copiado (original no Citavi: `1-s2.0-S174680942100817X-main.pdf`)
- **Resumo:** Detecção e remoção automática de artefato cardiogênico em EEG móvel de canal único.
- **Relevância para a tese:** Contexto de EEG móvel.

### ★ Diachenko2022_CNN_guided_manual_annotation

- **Referência:** Diachenko; Houtman; Juarez-Martinez et al. (2022). Improved Manual Annotation of EEG Signals through Convolutional Neural Network Guidance. eNeuro. doi:10.1523/ENEURO.0160-22.2022
- **Arquivo:** não copiado (original no Citavi: `ENEURO.0160-22.2022.full.pdf`)
- **Resumo:** CNN para guiar e acelerar a anotação manual de artefatos em EEG.
- **Relevância para a tese:** Contexto.

### ★ Tamburro2022_neonatal_flat_line_artifacts

- **Referência:** Tamburro; Jansen; Lemmens et al. (2022). Automated detection and removal of flat line segments and large amplitude fluctuations in neonatal electroencephalography. PeerJ. doi:10.7717/peerj.13734
- **Arquivo:** não copiado (original no Citavi: `peerj-13734.pdf`)
- **Resumo:** Detecção por limiar de linha plana e grandes flutuações em EEG neonatal.
- **Relevância para a tese:** Pouca relação.

### ★ Alreshidi2023_pilot_mental_state_EEG

- **Referência:** Alreshidi; Moulitsas; Jenkins (2023). Multimodal Approach for Pilot Mental State Detection Based on EEG. Sensors (Basel, Switzerland). doi:10.3390/s23177350
- **Arquivo:** não copiado (original no Citavi: `sensors-23-07350.pdf`)
- **Resumo:** Pipeline automático de pré-processamento + Riemann + ensemble para estado mental de pilotos.
- **Relevância para a tese:** Pouca relação.

### ★ Auger2022_HAPPE_evaluation

- **Referência:** Auger; Berry-Kravis; Ethridge (2022). Independent evaluation of the harvard automated processing pipeline for Electroencephalography 1.0 using multi-site EEG data from children with Fragile X Syndrome. Journal of neuroscience methods. doi:10.1016/j.jneumeth.2022.109501
- **Arquivo:** não copiado (original no Citavi: `1-s2.0-S0165027022000280-main.pdf`)
- **Resumo:** Avaliação independente do pipeline HAPPE em crianças com X frágil.
- **Relevância para a tese:** Pouca relação.

### ★ McIntosh2021_BCG_artifact_EEG_fMRI

- **Referência:** McIntosh; Yao; Hong et al. (2021). Ballistocardiogram Artifact Reduction in Simultaneous EEG-fMRI Using Deep Learning. IEEE transactions on bio-medical engineering. doi:10.1109/TBME.2020.3004548
- **Arquivo:** não copiado (original no Citavi: `Ballistocardiogram_Artifact_Reduction_in_Simultaneous_EEG-fMRI_Using_Deep_Learning.pdf`)
- **Resumo:** Redução de artefato balistocardiográfico em EEG-fMRI com deep learning.
- **Relevância para a tese:** Pouca relação.


## 06_neurofisiologia_me_mi — Neurofisiologia de execução e imagética motora

### ★★★ McFarland2000_mu_beta_topographies_MI_vs_ME

- **Referência:** McFarland, D. J.; Miner, L. A.; Vaughan, T. M.; Wolpaw, J. R. (2000). Mu and beta rhythm topographies during motor imagery and actual movements. Brain Topography 12(3), 177-186.
- **Arquivo:** [`06_neurofisiologia_me_mi/McFarland2000_mu_beta_topographies_MI_vs_ME.pdf`](06_neurofisiologia_me_mi/McFarland2000_mu_beta_topographies_MI_vs_ME.pdf)
- **Resumo:** Compara topografias de mu (8-12 Hz) e beta (18-25 Hz) entre movimento real e imaginado da mão: padrões semelhantes, MI com menor amplitude.
- **Relevância para a tese:** Evidência central da hipótese ME→MI: execução e imagética compartilham padrões espaciais de ritmo sensório-motor.

### ★★★ Ehrsson2003_imagery_body_part_specific_motor_cortex

- **Referência:** Ehrsson; Geyer; Naito (2003). Imagery of voluntary movement of fingers, toes, and tongue activates corresponding body-part-specific motor representations. Journal of neurophysiology. doi:10.1152/jn.01113.2002
- **Arquivo:** [`06_neurofisiologia_me_mi/Ehrsson2003_imagery_body_part_specific_motor_cortex.pdf`](06_neurofisiologia_me_mi/Ehrsson2003_imagery_body_part_specific_motor_cortex.pdf)
- **Resumo:** fMRI: imaginar mover dedos, artelhos ou língua ativa as representações somatotópicas correspondentes no córtex motor, sobrepostas às da execução.
- **Relevância para a tese:** Base neuroanatômica da sobreposição ME/MI usada na hipótese de transferência.

### ★★ Stinear2006_kinesthetic_vs_visual_MI

- **Referência:** Stinear; Byblow; Steyvers et al. (2006). Kinesthetic, but not visual, motor imagery modulates corticomotor excitability. Experimental brain research. doi:10.1007/s00221-005-0078-y
- **Arquivo:** [`06_neurofisiologia_me_mi/Stinear2006_kinesthetic_vs_visual_MI.pdf`](06_neurofisiologia_me_mi/Stinear2006_kinesthetic_vs_visual_MI.pdf)
- **Resumo:** TMS: só a imagética cinestésica (não a visual) aumenta a excitabilidade corticomotora.
- **Relevância para a tese:** Justifica instruir MI cinestésica no protocolo piloto.

### ★★ Hashimoto1999_corticospinal_excitability_MI

- **Referência:** Hashimoto, R.; Rothwell, J. C. (1999). Dynamic changes in corticospinal excitability during motor imagery. Experimental Brain Research 125, 75-81.
- **Arquivo:** [`06_neurofisiologia_me_mi/Hashimoto1999_corticospinal_excitability_MI.pdf`](06_neurofisiologia_me_mi/Hashimoto1999_corticospinal_excitability_MI.pdf)
- **Resumo:** TMS durante MI rítmica de punho: a excitabilidade corticoespinhal acompanha dinamicamente a fase imaginada do movimento.
- **Relevância para a tese:** Suporte para MI com componente temporal (trajetória), não só estado.

### ★★ Pfurtscheller1997_MI_activates_primary_sensorimotor

- **Referência:** Pfurtscheller, G.; Neuper, C. (1997). Motor imagery activates primary sensorimotor area in humans. Neuroscience Letters 239, 65-68.
- **Arquivo:** [`06_neurofisiologia_me_mi/Pfurtscheller1997_MI_activates_primary_sensorimotor.pdf`](06_neurofisiologia_me_mi/Pfurtscheller1997_MI_activates_primary_sensorimotor.pdf)
- **Resumo:** EEG denso: MI produz ERD de mu/beta sobre a área sensório-motora primária, semelhante ao movimento.
- **Relevância para a tese:** Clássico de ERD em MI para o capítulo teórico.

### ★★ Pfurtscheller2006_mu_rhythm_ERD_single_trial_MI

- **Referência:** Pfurtscheller; Brunner; Schlögl et al. (2006). Mu rhythm (de)synchronization and EEG single-trial classification of different motor imagery tasks. NeuroImage. doi:10.1016/j.neuroimage.2005.12.003
- **Arquivo:** [`06_neurofisiologia_me_mi/Pfurtscheller2006_mu_rhythm_ERD_single_trial_MI.pdf`](06_neurofisiologia_me_mi/Pfurtscheller2006_mu_rhythm_ERD_single_trial_MI.pdf)
- **Resumo:** Reatividade de mu em MI de mão, pé e língua (60 canais, 9 sujeitos): ERD na área da mão em MI de mão e ERS em MI de pé/língua; classificação single-trial.
- **Relevância para a tese:** Fundamento de ERD/ERS para a tarefa de classificação MI.

### ★★ Pfurtscheller1999_ERD_ERS_basic_principles

- **Referência:** Pfurtscheller; Da Lopes Silva (1999). Event-related EEG/MEG synchronization and desynchronization: basic principles.
- **Arquivo:** [`06_neurofisiologia_me_mi/Pfurtscheller1999_ERD_ERS_basic_principles.pdf`](06_neurofisiologia_me_mi/Pfurtscheller1999_ERD_ERS_basic_principles.pdf)
- **Resumo:** Princípios básicos de ERD/ERS em EEG/MEG: definição, cálculo e interpretação.
- **Relevância para a tese:** Referência metodológica obrigatória para ERD/ERS.

### ★★ Neuper2001_event_related_dynamics_cortical_rhythms

- **Referência:** Neuper, C.; Pfurtscheller, G. (2001). Event-related dynamics of cortical rhythms: frequency-specific features and functional correlates. International Journal of Psychophysiology 43, 41-58.
- **Arquivo:** [`06_neurofisiologia_me_mi/Neuper2001_event_related_dynamics_cortical_rhythms.pdf`](06_neurofisiologia_me_mi/Neuper2001_event_related_dynamics_cortical_rhythms.pdf)
- **Resumo:** Dinâmica relacionada a eventos de alfa e beta: características por frequência e correlatos funcionais, incluindo rebote beta pós-movimento.
- **Relevância para a tese:** Base para interpretar ERD/ERS e rebote beta nos dados de ME/MI.

### ★★ Pfurtscheller2006_future_prospects_ERD_ERS_BCI

- **Referência:** Pfurtscheller; Neuper (2006). Future prospects of ERD/ERS in the context of brain-computer interface (BCI) developments. Progress in brain research. doi:10.1016/S0079-6123(06)59028-4
- **Arquivo:** [`06_neurofisiologia_me_mi/Pfurtscheller2006_future_prospects_ERD_ERS_BCI.pdf`](06_neurofisiologia_me_mi/Pfurtscheller2006_future_prospects_ERD_ERS_BCI.pdf)
- **Resumo:** Perspectivas do uso de ERD/ERS em BCI.
- **Relevância para a tese:** Capítulo teórico.

### ★★ Churchland2012_neural_population_dynamics_reaching

- **Referência:** Churchland; Cunningham; Kaufman et al. (2012). Neural population dynamics during reaching. Nature. doi:10.1038/nature11129
- **Arquivo:** [`06_neurofisiologia_me_mi/Churchland2012_neural_population_dynamics_reaching.pdf`](06_neurofisiologia_me_mi/Churchland2012_neural_population_dynamics_reaching.pdf)
- **Resumo:** Dinâmica rotacional da população neural no córtex motor durante alcance (registros invasivos em macacos).
- **Relevância para a tese:** Base conceitual para tratar a decodificação de trajetória como problema dinâmico (modelos temporais/estado).

### ★ Pfurtscheller1979_ERD_voluntary_movement

- **Referência:** Pfurtscheller (1979). Evaluation of event-related desynchronization (ERD) preceding and following voluntary self-paced movement.
- **Arquivo:** não copiado (original no Citavi: `pfurtscheller1979.pdf`)
- **Resumo:** Avaliação original de ERD antes e depois de movimentos voluntários.
- **Relevância para a tese:** Citação histórica.

### ★ Jackson2003_mental_practice_MI_reorganization

- **Referência:** Jackson; Lafleur; Malouin et al. (2003). Functional cerebral reorganization following motor sequence learning through mental practice with motor imagery. NeuroImage. doi:10.1016/S1053-8119(03)00369-0
- **Arquivo:** não copiado (original no Citavi: `1-s2.0-S1053811903003690-main.pdf`)
- **Resumo:** PET: prática mental com MI reorganiza áreas de forma semelhante à prática física.
- **Relevância para a tese:** Contexto ME/MI.


## 07_classificacao_mi — Classificação de MI (tarefa secundária/baseline)

### ★★ Mane2021_FBCNet_multiview_CNN

- **Referência:** Mane, R.; Chew, E.; Chua, K. et al. (2021). FBCNet: a multi-view convolutional neural network for brain-computer interface. arXiv:2104.01233.
- **Arquivo:** [`07_classificacao_mi/Mane2021_FBCNet_multiview_CNN.pdf`](07_classificacao_mi/Mane2021_FBCNet_multiview_CNN.pdf)
- **Resumo:** FBCNet: CNN multivisão com filtros por banda (filter bank) e camada de variância, desenhada para MI com poucos dados.
- **Relevância para a tese:** Baseline forte de classificação MI e inspiração para o ramo espectral (filter bank).

### ★★ Faghfouri2025_wrist_BCI_actual_imagined_movements

- **Referência:** Faghfouri; Shalchyan (2025). Toward Practical Wrist BCIs: Multi-Class EEG Classification of Actual and Imagined Movements. IEEE Access. doi:10.1109/ACCESS.2025.3630223
- **Arquivo:** [`07_classificacao_mi/Faghfouri2025_wrist_BCI_actual_imagined_movements.pdf`](07_classificacao_mi/Faghfouri2025_wrist_BCI_actual_imagined_movements.pdf)
- **Resumo:** Classificação de quatro movimentos de punho (flexão, extensão, desvio radial e ulnar) em ME e MI com 16 canais e CSP/FBCSP + SVM/KNN: ~88% binário, ~52% em 4 classes; MI comparável a ME graças ao desenho sequencial ME→MI.
- **Relevância para a tese:** Evidência recente de que ME antes de MI no mesmo trial melhora a MI (priming), apoiando o seeding por execução.

### ★★ Pfeffer2026_transformer_hybrid_BCI_illiteracy

- **Referência:** Pfeffer; Wong; Ling (2026). Transformer-based hybrid systems to combat BCI illiteracy. Computers in biology and medicine. doi:10.1016/j.compbiomed.2025.111378
- **Arquivo:** [`07_classificacao_mi/Pfeffer2026_transformer_hybrid_BCI_illiteracy.pdf`](07_classificacao_mi/Pfeffer2026_transformer_hybrid_BCI_illiteracy.pdf)
- **Resumo:** Arquiteturas híbridas CNN + Transformer com bloco de ruído estocástico para MI binária e multiclasse, focando usuários com baixo desempenho (BCI illiteracy).
- **Relevância para a tese:** Referência de híbridos CNN-Transformer em MI e da questão de usuários com baixo desempenho.

### ★★ Zhang2023_MF_CNN_single_upper_limb_MI

- **Referência:** Zhang; Chen; Xu et al. (2023). Recognition of single upper limb motor imagery tasks from EEG using multi-branch fusion convolutional neural network. Frontiers in neuroscience. doi:10.3389/fnins.2023.1129049
- **Arquivo:** [`07_classificacao_mi/Zhang2023_MF_CNN_single_upper_limb_MI.pdf`](07_classificacao_mi/Zhang2023_MF_CNN_single_upper_limb_MI.pdf)
- **Resumo:** MF-CNN multirramo que funde EEG bruto e mapas tempo-frequência para MI de tarefas de um mesmo membro superior.
- **Relevância para a tese:** Precedente de MI intra-membro e de fusão de ramos temporal + espectral.

### ★★ Lee2019_CWT_CNN_motor_imagery

- **Referência:** Lee; Choi (2019). Application of Continuous Wavelet Transform and Convolutional Neural Network in Decoding Motor Imagery Brain-Computer Interface. Entropy. doi:10.3390/e21121199
- **Arquivo:** [`07_classificacao_mi/Lee2019_CWT_CNN_motor_imagery.pdf`](07_classificacao_mi/Lee2019_CWT_CNN_motor_imagery.pdf)
- **Resumo:** Transformada wavelet contínua + CNN para classificar MI.
- **Relevância para a tese:** Representação tempo-frequência como entrada.

### ★★ Zhu2019_separated_channel_CNN_training_free_MI

- **Referência:** Zhu; Li; Li et al. (2019). Separated channel convolutional neural network to realize the training free motor imagery BCI systems. Biomedical Signal Processing and Control. doi:10.1016/j.bspc.2018.12.027
- **Arquivo:** [`07_classificacao_mi/Zhu2019_separated_channel_CNN_training_free_MI.pdf`](07_classificacao_mi/Zhu2019_separated_channel_CNN_training_free_MI.pdf)
- **Resumo:** CNN com canais separados para MI sem treino por sujeito (cross-subject).
- **Relevância para a tese:** Generalização entre sujeitos.

### ★★ Lotte2011_regularized_CSP

- **Referência:** Lotte; Guan (2011). Regularizing common spatial patterns to improve BCI designs: unified theory and new algorithms. IEEE transactions on bio-medical engineering. doi:10.1109/TBME.2010.2082539
- **Arquivo:** [`07_classificacao_mi/Lotte2011_regularized_CSP.pdf`](07_classificacao_mi/Lotte2011_regularized_CSP.pdf)
- **Resumo:** Framework unificado de CSP regularizado e quatro novos algoritmos RCSP; comparação de 11 variantes.
- **Relevância para a tese:** Baseline clássico (CSP) para a tarefa MI com poucos dados.

### ★★ Meng2021_gaze_fixation_MI_BCI

- **Referência:** Meng; Wu; Li et al. (2021). Effects of Gaze Fixation on the Performance of a Motor Imagery-Based Brain-Computer Interface. Frontiers in human neuroscience. doi:10.3389/fnhum.2021.773603
- **Arquivo:** [`07_classificacao_mi/Meng2021_gaze_fixation_MI_BCI.pdf`](07_classificacao_mi/Meng2021_gaze_fixation_MI_BCI.pdf)
- **Resumo:** Efeito da posição de fixação do olhar (congruente/incongruente) no desempenho de MI-BCI.
- **Relevância para a tese:** Cuidado de protocolo: controlar fixação visual na coleta de MI.

### ★ Ramu2023_vibrotactile_digit_MI

- **Referência:** Ramu; Lakshminarayanan (2023). Enhanced motor imagery of digits within the same hand via vibrotactile stimulation. Frontiers in neuroscience. doi:10.3389/fnins.2023.1152563
- **Arquivo:** não copiado (original no Citavi: `fnins-17-1152563.pdf`)
- **Resumo:** Estímulo vibrotátil antes da MI de dedos melhora ERD e classificação.
- **Relevância para a tese:** Contexto.

### ★ PaezAmaro2022_EEG_MI_classification_ML

- **Referência:** Páez-Amaro; Moreno-Barbosa; Hernández-López et al. (2022). EEG motor imagery classification using machine learning techniques. Revista Mexicana de Física. doi:10.31349/RevMexFis.68.041102
- **Arquivo:** não copiado (original no Citavi: `19599.pdf`)
- **Resumo:** Classificação de MI com técnicas de ML clássicas.
- **Relevância para a tese:** Contexto.

### ★ Trakoolwilaiwan2018_CNN_fNIRS_motor_execution

- **Referência:** Trakoolwilaiwan; Behboodi; Lee et al. (2018). Convolutional neural network for high-accuracy functional near-infrared spectroscopy in a brain-computer interface: three-class classification of rest, right-, and left-hand motor execution. Neurophotonics. doi:10.1117/1.NPh.5.1.011008
- **Arquivo:** não copiado (original no Citavi: `011008_1.pdf`)
- **Resumo:** CNN para fNIRS-BCI (repouso, mão direita, esquerda).
- **Relevância para a tese:** Outra modalidade; pouca relação.


## 08_aquisicao_sistemas — Aquisição de EEG e sistemas de BCI

### ★★ Sultana2025_dry_EEG_out_of_lab_MI

- **Referência:** Sultana; Matran-Fernandez; Halder et al. (2025). An out-of-the-lab evaluation of dry EEG technology on a large-scale motor imagery brain-computer interface dataset. Journal of neural engineering. doi:10.1088/1741-2552/ae2e8a
- **Arquivo:** [`08_aquisicao_sistemas/Sultana2025_dry_EEG_out_of_lab_MI.pdf`](08_aquisicao_sistemas/Sultana2025_dry_EEG_out_of_lab_MI.pdf)
- **Resumo:** Avalia EEG seco fora do laboratório (530 participantes) contra EEG úmido: robusto em ruído moderado, mas mais artefato muscular em condições dinâmicas.
- **Relevância para a tese:** Relevante para a escolha de eletrodos (g.Nautilus) e para esperar artefato muscular durante execução.

### ★★ Duarte2017_UFSC_low_cost_BCI_AR_Drone

- **Referência:** Duarte, R. M. (2017). Low cost Brain Computer Interface system for AR.Drone control. Dissertação de mestrado, PPGEAS/UFSC.
- **Arquivo:** [`08_aquisicao_sistemas/Duarte2017_UFSC_low_cost_BCI_AR_Drone.pdf`](08_aquisicao_sistemas/Duarte2017_UFSC_low_cost_BCI_AR_Drone.pdf)
- **Resumo:** Dissertação UFSC (PPGEAS): BCI de baixo custo para controlar um AR.Drone.
- **Relevância para a tese:** Precedente local do programa; útil para formato e para hardware de baixo custo.

### ★★ Schalk2004_BCI2000

- **Referência:** Schalk; McFarland; Hinterberger et al. (2004). BCI2000: a general-purpose brain-computer interface (BCI) system. IEEE transactions on bio-medical engineering. doi:10.1109/TBME.2004.827072
- **Arquivo:** [`08_aquisicao_sistemas/Schalk2004_BCI2000.pdf`](08_aquisicao_sistemas/Schalk2004_BCI2000.pdf)
- **Resumo:** BCI2000: sistema de propósito geral para pesquisa em BCI (aquisição, processamento, aplicação).
- **Relevância para a tese:** Referência de arquitetura de software de aquisição/online.

### ★ Kim2015_low_cost_hybrid_EEG_eye_tracking

- **Referência:** Kim; Kim; Jo (2015). Quantitative evaluation of a low-cost noninvasive hybrid interface based on EEG and eye movement. IEEE transactions on neural systems and rehabilitation engineering : a publication of the IEEE Engineering in Medicine and Biology Society. doi:10.1109/TNSRE.2014.2365834
- **Arquivo:** não copiado (original no Citavi: `kim2015.pdf`)
- **Resumo:** Interface híbrida de baixo custo EEG + rastreamento ocular avaliada pela lei de Fitts.
- **Relevância para a tese:** Contexto de avaliação de controle contínuo.

### ★ Dillen2024_BCI_AR_usability_protocol

- **Referência:** Dillen; Omidi; Díaz et al. (2024). Evaluating the real-world usability of BCI control systems with augmented reality: a user study protocol. Frontiers in human neuroscience. doi:10.3389/fnhum.2024.1448584
- **Arquivo:** não copiado (original no Citavi: `fnhum-18-1448584.pdf`)
- **Resumo:** Protocolo de avaliação de usabilidade de BCI-MI com realidade aumentada.
- **Relevância para a tese:** Contexto.


## 09_revisoes_bci — Revisões gerais de BCI (introdução)

### ★★ Wolpaw2002_BCI_communication_control

- **Referência:** Wolpaw, J. R.; Birbaumer, N.; McFarland, D. J.; Pfurtscheller, G.; Vaughan, T. M. (2002). Brain-computer interfaces for communication and control. Clinical Neurophysiology 113, 767-791.
- **Arquivo:** [`09_revisoes_bci/Wolpaw2002_BCI_communication_control.pdf`](09_revisoes_bci/Wolpaw2002_BCI_communication_control.pdf)
- **Resumo:** Revisão clássica de BCI para comunicação e controle.
- **Relevância para a tese:** Citação base da introdução.

### ★★ NicolasAlonso2012_BCI_review

- **Referência:** Nicolas-Alonso; Gomez-Gil (2012). Brain computer interfaces, a review. Sensors (Basel, Switzerland). doi:10.3390/s120201211
- **Arquivo:** [`09_revisoes_bci/NicolasAlonso2012_BCI_review.pdf`](09_revisoes_bci/NicolasAlonso2012_BCI_review.pdf)
- **Resumo:** Revisão das etapas de um BCI: aquisição, pré-processamento, extração de atributos, classificação, interface de controle.
- **Relevância para a tese:** Introdução e capítulo teórico.

### ★★ He2015_noninvasive_BCI_sensorimotor_rhythms

- **Referência:** He; Baxter; Edelman et al. (2015). Noninvasive Brain-Computer Interfaces Based on Sensorimotor Rhythms. Proceedings of the IEEE. Institute of Electrical and Electronics Engineers. doi:10.1109/jproc.2015.2407272
- **Arquivo:** [`09_revisoes_bci/He2015_noninvasive_BCI_sensorimotor_rhythms.pdf`](09_revisoes_bci/He2015_noninvasive_BCI_sensorimotor_rhythms.pdf)
- **Resumo:** Revisão de BCIs não invasivos por ritmos sensório-motores, incluindo controle contínuo de dispositivos e mapeamento para fonte cortical.
- **Relevância para a tese:** Introdução e justificativa de SMR.

### ★ Saito2023_review_noninvasive_BCI_clinical

- **Referência:** Saito; Kamagata; Akashi et al. (2023). Review of Performance Improvement of a Noninvasive Brain-computer Interface in Communication and Motor Control for Clinical Applications. Juntendo Iji zasshi = Juntendo medical journal. doi:10.14789/jmj.JMJ23-0011-R
- **Arquivo:** não copiado (original no Citavi: `2188-2126-69-4-0319.pdf`)
- **Resumo:** Revisão de melhoria de desempenho de BCI não invasivo em aplicações clínicas.
- **Relevância para a tese:** Introdução.

### ★ Elicit_report_EEG_control_prosthetic_limbs

- **Referência:** Relatório Elicit (s.d.). EEG-based control of prosthetic limbs.
- **Arquivo:** não copiado (original no Citavi: `Elicit - EEG-Based Control of Prosthetic Limbs - Report.pdf`)
- **Resumo:** Relatório gerado no Elicit sobre acurácia e usabilidade de BCI-EEG para controle de prótese de membro superior.
- **Relevância para a tese:** Não é fonte primária; usar só para localizar artigos.


## Fora da biblioteca (contexto de introdução, não copiados)

Ficam só no Citavi. São úteis para a introdução/motivação (próteses, dor do membro fantasma, BCI clínico, histórico), mas não para arquitetura, aquisição ou ground truth.

| Tema | Referência | PDF no Citavi |
|---|---|---|
| Prótese/interface periférica invasiva | Davis; Wark; Hutchinson et al. (2016). Restoring motor control and sensory feedback in people with upper extremity amputations using arrays of 96 microelectrodes implanted in the median and ulnar nerves. Journal of neural engineering. doi:10.1088/1741-2560/13/3/036001 | `davis2016.pdf` |
| RPNI (periférico invasivo) | Vu; Vaskov; Irwin et al. (2020). A regenerative peripheral nerve interface allows real-time control of an artificial hand in upper limb amputees. Science translational medicine. doi:10.1126/scitranslmed.aay2857 | `nihms-1589229.pdf` |
| Prótese com feedback (invasivo) | Wendelken; Page; Davis et al. (2017). Restoration of motor control and proprioceptive and cutaneous sensation in humans with prior upper-limb amputation via multiple Utah Slanted Electrode Arrays (USEAs) implanted in residual peripheral arm nerves. Journal of neuroengineering and rehabilitation. doi:10.1186/s12984-017-0320-4 | `s12984-017-0320-4.pdf` |
| Prótese com feedback térmico | Muheim; Iberite; Akouissi et al. (2024). A sensory-motor hand prosthesis with integrated thermal feedback. Med (New York, N.Y.). doi:10.1016/j.medj.2023.12.006 | `1-s2.0-S266663402300404X-main.pdf` |
| Histórico (doutrina neuronal; metadado do Citavi errado) | MATURANA; LETTVIN; MCCULLOCH et al. (1960). From the neuron doctrine to neural networks. The Journal of general physiology. doi:10.1085/jgp.43.6.129 | `nrn3962.pdf` |
| Livro-texto (Purves) | Purves (2008). Neuroscience. | `Neurociências (Purves, Dale et al.) (Z-Library).pdf` |
| Cirurgia RPNI / dor | Best; Cederna; Kung (2024). Regenerative Peripheral Nerve Interface (RPNI) Surgery for Mitigation of Neuroma and Postamputation Pain. JBJS essential surgical techniques. doi:10.2106/JBJS.ST.23.00009 | `jxt-14-e23.00009.pdf` |
| Dor e reorganização de M1 | Galvis; Siepmann; Tamayo et al. (2025). A Dissociation Between Primary Motor Cortex Reorganization and Correlation with Pain Intensity in Phantom Limb Pain: A Systematic Review of fMRI Studies. International journal of general medicine. doi:10.2147/IJGM.S526262 | `ijgm-18-4601.pdf` |
| Modelagem neural multiescala | Chang; Chen; Yeh et al. (2024). Neurobiologically realistic neural network enables cross-scale modeling of neural dynamics. Scientific reports. doi:10.1038/s41598-024-54593-w | `s41598-024-54593-w.pdf` |
| Cérebro bayesiano | Knill; Pouget (2004). The Bayesian brain: the role of uncertainty in neural coding and computation. Trends in neurosciences. doi:10.1016/j.tins.2004.10.007 | `knill2004 (2).pdf` |
| Abandono de próteses | Biddiss; Chau (2007). Upper-limb prosthetics: critical factors in device abandonment. American journal of physical medicine & rehabilitation. doi:10.1097/PHM.0b013e3181587f6c | `biddiss2007upperlimbprosthetics.pdf` |
| Ondas EEG (StatPearls) |  (2025). Normal EEG Waveforms - StatPearls - NCBI Bookshelf. | `Normal EEG Waveforms - StatPearls - NCBI Bookshelf.pdf` |
| Mecanismos das ondas cerebrais | Da Lopes Silva (1991). Neural mechanisms underlying brain waves: from neural membranes to networks. | `lopesdasilva1991.pdf` |
| Interface cérebro-cérebro | Jiang; Stocco; Losey et al. (2019). BrainNet: A Multi-Person Brain-to-Brain Interface for Direct Collaboration Between Brains. Scientific reports. doi:10.1038/s41598-019-41895-7 | `s41598-019-41895-7.pdf` |
| Potenciais corticais lentos | Kübler; Neumann; Kaiser et al. (2001). Brain-computer communication: self-regulation of slow cortical potentials for verbal communication. Archives of physical medicine and rehabilitation. doi:10.1053/apmr.2001.26621 | `10.1053@apmr.2001.26621.pdf` |
| Histórico BCI (1993) |  (1993). Brain-computer interface - a new communication device for handicapped persons. | `pfurtscheller1993.pdf` |
| Framework de design de BCI | Mason; Birch (2003). A general framework for brain-computer interface design. IEEE transactions on neural systems and rehabilitation engineering : a publication of the IEEE Engineering in Medicine and Biology Society. doi:10.1109/TNSRE.2003.810426 | `mason2003.pdf` |
| BCI para comunicação | Birbaumer (2006). Breaking the silence: brain-computer interfaces (BCI) for communication and motor control. Psychophysiology. doi:10.1111/j.1469-8986.2006.00456.x | `Psychophysiology - 2006 - Birbaumer - Breaking the silence  Brain computer interfaces  BCI  for communication and motor.pdf` |
| Revisão sinais corticais para neuropróteses | IEEE (s.d.). Applications of cortical signals to neuroprosthetic control: a critical review - Rehabilitation Engineering, IEEE Transactions on. | `lauer2000.pdf` |
| 1º encontro internacional de BCI | IEEE (2000). Brain-computer interface technology: a review of the first international meeting - Rehabilitation Engineering, IEEE Transactions on. | `Brain-Computer Interface Technology.pdf` |
| Neuropróteses de membro | Raspopovic (2020). Advancing limb neural prostheses. Science (New York, N.Y.). doi:10.1126/science.abb1073 | `raspopovic2020.pdf` |
| Neuroprótese EEG (Graz) | Müller-Putz; Scherer; Pfurtscheller et al. (2005). EEG-based neuroprosthesis control: a step towards clinical practice. Neuroscience letters. doi:10.1016/j.neulet.2005.03.021 | `10.1016@j.neulet.2005.03.021.pdf` |
| ML para RPNI | Wang; Cubillos; Kung et al. (2025). Machine learning for Regenerative Peripheral Nerve Interface-based prosthetic control: current applications and clinical translation. Artificial Intelligence Surgery. doi:10.20517/ais.2025.03 | `ais5003_down.pdf` |
| Abandono de próteses | Biddiss; Chau (2007). Upper limb prosthesis use and abandonment: a survey of the last 25 years. Prosthetics and orthotics international. doi:10.1080/03093640600994581 | `biddiss-chau-2007-upper-limb-prosthesis-use-and-abandonment-a-survey-of-the-last-25-years.pdf` |
| RPNI longo prazo | Vu; Vaskov; Lee et al. (2023). Long-term upper-extremity prosthetic control using regenerative peripheral nerve interfaces and implanted EMG electrodes. Journal of neural engineering. doi:10.1088/1741-2552/accb0c | `jne_20_2_026039.pdf` |
| Tese sensação em próteses | Michael Gonzalez, Alex Bismuth, Christina Lee, Cynthia A. Chestek, Deanna H. Gates (s.d.). Closing the Loop: How Sensation Impacts Prosthetic Function and Control. | `magonzo_1.pdf` |
| Reinervação muscular dirigida | Kuiken; Li; Lock et al. (2009). Targeted muscle reinnervation for real-time myoelectric control of multifunction artificial arms. JAMA. doi:10.1001/jama.2009.116 | `nihms-261535.pdf` |
| Estratégias neurais por EMG | Farina; Merletti; Enoka (2004). The extraction of neural strategies from the surface EMG. Journal of applied physiology (Bethesda, Md. : 1985). doi:10.1152/japplphysiol.01070.2003 | `farina-et-al-2004-the-extraction-of-neural-strategies-from-the-surface-emg.pdf` |
| EEG em segurança do trabalho | Elmousalami; Hui; Aye (2025). Electroencephalography (EEG) for psychological hazards and mental health in construction safety automation: Algorithmic Systematic Review (ASR). Automation in Construction. doi:10.1016/j.autcon.2025.106346 | `main.pdf` |
| EEG e MEG (revisão) | Da Lopes Silva (2013). EEG and MEG: relevance to neuroscience. Neuron. doi:10.1016/j.neuron.2013.10.017 | `1-s2.0-S0896627313009203-main.pdf` |
| Sincronização alfa | Palva; Palva (2011). Functional roles of alpha-band phase synchronization in local and large-scale cortical networks. Frontiers in psychology. doi:10.3389/fpsyg.2011.00204 | `fpsyg-02-00204.pdf` |
| EEG do sono | Roseanne Armitage*a, Robert Hoffmannb, Thomas Fitch”, Christine MorelC (1995). A comparison of period amplitude and power spectral analysis of sleep EEG in normal adults and depressed outpatients. | `armitage1995.pdf` |
| BCI por verificação de resposta | Wolpaw; Ramoser; McFarland et al. (1998). EEG-based communication: improved accuracy by response verification. IEEE transactions on rehabilitation engineering : a publication of the IEEE Engineering in Medicine and Biology Society. doi:10.1109/86.712231 | `EEG-based_communication_improved_accuracy_by_response_verification.pdf` |
| Ensaio ReHand-BCI (AVC) | Cantillo-Negrete; Rodríguez-García; Carrillo-Mora et al. (2025). The ReHand-BCI trial: a randomized controlled trial of a brain-computer interface for upper extremity stroke neurorehabilitation. Frontiers in neuroscience. doi:10.3389/fnins.2025.1579988 | `fnins-19-1579988.pdf` |
| Sensação referida em próteses | Gonzalez; Bismuth; Lee et al. (2022). Artificial referred sensation in upper and lower limb prosthesis users: a systematic review. Journal of neural engineering. doi:10.1088/1741-2552/ac8c38 | `nihms-1835205.pdf` |
| BCI para locked-in | Andrea Kübler (s.d.). Brain-Computer Communication: Unlocking the Locked In. | `2001-17499-004.pdf` |
| Nicolelis 2001 | Nicolelis (2001). ACTIONS form thoughts. | `35053191.pdf` |
| BMI + locomoção em paraplegia | Nicolelis; Alho; Donati et al. (2022). Training with noninvasive brain-machine interface, tactile feedback, and locomotion to enhance neurological recovery in individuals with complete paraplegia: a randomized pilot study. Scientific reports. doi:10.1038/s41598-022-24864-5 | `s41598-022-24864-5.pdf` |
| Dor do membro fantasma | Flor (2002). Phantom-limb pain: characteristics, causes, and treatment. The Lancet. Neurology. doi:10.1016/s1474-4422(02)00074-1 | `PIIS1474442202000741.pdf` |
| Dor residual e neuromas | List; Klieverik; Martin et al. (2025). Prevalence of residual limb pain and neuromas after upper extremity amputation: a systematic review and meta-analysis. The Journal of hand surgery, European volume. doi:10.1177/17531934251345368 | `10.1177_17531934251345368.pdf` |
| BCI e dor fantasma | Yanagisawa; Fukuma; Seymour et al. (2020). BCI training to move a virtual hand reduces phantom limb pain: A randomized crossover trial. Neurology. doi:10.1212/WNL.0000000000009858 | `NEUROLOGY2019028597.pdf` |
| EMG para próteses | Parajuli; Sreenivasan; Bifulco et al. (2019). Real-Time EMG Based Pattern Recognition Control for Hand Prostheses: A Review on Existing Methods, Challenges and Future Implementation. Sensors (Basel, Switzerland). doi:10.3390/s19204596 | `sensors-19-04596.pdf` |
| Livro (Neuroanatomia funcional) |  (s.d.). Neuroanatomia Funcional (z-lib.org). | `Neuroanatomia Funcional (z-lib.org).pdf` |
| Córtex somatossensorial e emoção | Kropf; Syan; Minuzzi et al. (2019). From anatomy to function: the role of the somatosensory cortex in emotional regulation. Revista brasileira de psiquiatria (Sao Paulo, Brazil : 1999). doi:10.1590/1516-4446-2018-0183 | `bjp-41-03-261.pdf` |
