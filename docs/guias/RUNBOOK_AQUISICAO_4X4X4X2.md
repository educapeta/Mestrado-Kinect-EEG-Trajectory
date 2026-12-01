# Runbook — aquisição 4x4x4x2 (ME 4 s + pausa 4 s + MI 4 s + pausa 2 s)

**Versão:** 27/11/2026  
**Protocolo:** `2.2-pose-4x4x4x2`  
**Classes:** 4 = 2 objetos × 2 mãos (códigos 811–814).

## 1. Trial

```text
0–4 s    ME: cue no onset; alcance/preensão/hold; bipe GRAVE no fim (4 s)
4–8 s    pausa: solta o objeto e descansa a mão
8–12 s   MI: bipe agudo; imagina o mesmo movimento; bipe GRAVE no fim
12–14 s  pausa: relaxa antes do próximo trial
```

Desde 01/12/2026: baseline = **olhos abertos 2 min → olhos fechados 2 min**
(sem repouso ativo; `--repouso-ativo 60` religa). Depois do ESPAÇO que
encerra a pausa entre blocos, e depois de cancelar um trial (C), entra uma
contagem **5-4-3-2-1** para o participante voltar à postura neutra
(`--contagem-retomada 0` desliga). `--sem-bipe-fim` tira os bipes graves.
Montagem parcial: `--canais-ativos C3,Cz,C4` faz o painel de impedância
considerar só esses eletrodos (C3 = Ch15, Cz = Ch16, C4 = Ch17 na touca de 32).

Marcadores:

| código | evento |
|---:|---|
| 768 | início do trial |
| 769 / 770 | cue mão esquerda / direita |
| 778 / 779 | início / fim da ME |
| 780 / 781 | início / fim da MI |
| 782 / 783 | início / fim da pausa pós-MI |
| 794 | início da pausa pós-ME (4 s) |
| 811–814 | condição (objeto × mão) |

Condições:

- 811: garrafa + mão direita;
- 812: garrafa + mão esquerda;
- 813: bola + mão direita;
- 814: bola + mão esquerda.

A garrafa fica à direita da mesa e a bola à esquerda. O símbolo da mão diz
**qual mão usar**, não o lado do objeto.

## 2. Antes de começar

1. Fechar gRecorder/GtecSuite.
2. Ligar/checar Kinect, aux0 e aux1.
3. Rodar o preflight:

```powershell
cd C:\mestradopy
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\verificar_preflight_aquisicao.ps1 -Sessao 1
```

Critérios:

- `RAIZ_OK`;
- `PREFLIGHT_AQUISICAO_OK`;
- aux0/aux1 utilizáveis;
- Kinect RGB entregando frames;
- planejamento: 100 trials/sessão, 4 blocos de 25, trial de 14 s.

Se o preflight falhar, **não iniciar a sessão**.

## 3. Iniciar a aquisição

```powershell
cd C:\mestradopy
$env:PYTHONPATH="C:\mestradopy;C:\mestradopy\src\mestradopy;C:\mestradopy\src\mestradopy\core;C:\mestradopy\src\mestradopy\tools;C:\mestradopy\src\mestradopy\eeg;C:\mestradopy\src\mestradopy\vision"

.\.venv\Scripts\python.exe src\mestradopy\core\eeg_motor_paradigm.py `
  --source gnautilus `
  --sessao 1 `
  --participante S01 `
  --aux-cameras 0,1 `
  --gravar-videos `
  --video-fps 10 `
  --pausa-bloco-sec 0
```

`--gravar-videos` salva `kinect_rgb.mp4`, `aux0.mp4`, `aux1.mp4` e
`timestamps_*.csv` em uma pasta ao lado do CSV de EEG. `--pausa-bloco-sec 0`
deixa a pausa **indeterminada**: a tela espera o **ESPAÇO** para iniciar o
próximo bloco, sem contagem.

> **Atenção (teste de 01/12):** não use `--sem-preparacao` na sessão real.
> Espere no console as linhas `[tracking] camera ...` das duas auxiliares e
> `[athena] gate ...` antes de apertar ESPAÇO. Na fumaça sem preparação, as
> auxiliares abriram atrasadas e o primeiro trial ficou só com o Kinect.

## 3.1. Reprocessar o groundtruth depois

A pasta de vídeos já sai no formato lido pelo processador offline:

```powershell
.\.venv\Scripts\python.exe src\mestradopy\tools\handmvnet_video_process.py `
  --session "outputs\eeg\<pasta_do_csv>_videos" `
  --mode pair `
  --out "outputs\visao\processado_<sessao>"
```

Para usar o Kinect como terceira vista, acrescente:

```powershell
--mode three `
--kinect-video "outputs\eeg\<pasta_do_csv>_videos\kinect_rgb.mp4" `
--kinect-timestamps "outputs\eeg\<pasta_do_csv>_videos\timestamps_kinect_rgb.csv"
```

## 3.2. Sincronização EEG ↔ vídeo ↔ IMU

Depois dos baselines, o paradigma faz **3 palmas** guiadas por BIPE:

- cada BIPE emite o marcador **785** no EEG;
- a palma aparece no Kinect e nas duas auxiliares;
- o IMU da mão registra um pico de aceleração.

O `--video-fps` é só o FPS nominal do arquivo: a gravação ocorre no ritmo do
tracking (pode ser menor que 10 Hz). Para o offset fino, use o IMU
(30 Hz no CSV de movimento); o vídeo serve de conferência visual.

Analisar:

```powershell
.\.venv\Scripts\python.exe src\mestradopy\tools\analisa_sincronia_palma.py `
  --events "outputs\eeg\<sessao>_eventos.json" `
  --motion "outputs\eeg\<sessao>_movimento.csv" `
  --videos-dir "outputs\eeg\<sessao>_videos" `
  --saida "outputs\visao\<sessao>_sync"
```

Para desligar a fase de palmas: `--sem-sync-palma`.

## 3.2. Duração

Com `--pausa-bloco-sec 0`, as pausas entre blocos duram o que o participante
precisar (até apertar **ESPAÇO**). O tempo ativo fica em torno de **30 min**
(trials + baseline + prática); com preparação, instruções e questionário, a
visita inteira fica em **45–55 min** (mais se o participante usar pausas
longas).

Não usar `--sem-kinect` nem `--sem-janela-tracking`: o ground truth depende do
Kinect + aux0/aux1. O gate **ATHENA** sobe por padrão; se o modelo de Pose não
carregar, o tracking continua com o pareamento geométrico antigo. Para desligar
de propósito em um teste, use `--sem-athena`.

Durante:

- ESPAÇO pula a espera/pausa atual;
- C cancela o trial atual (marca 796);
- ESC aborta a sessão;
- não conversar/mexer durante a MI.

## 4. O que conferir na tela/console

- 4 classes equilibradas: 25 trials por classe;
- trial de 14 s;
- na pausa pós-ME aparece **PAUSA** (não animação, por padrão);
- na MI aparece **AGORA IMAGINE** e toca o bipe;
- a janela de tracking/Kinect deve mostrar a mão e os landmarks;
- a primeira linha `[groundtruth] par aux 0+1 (reproj ...)` confirma que o par
  aux0/aux1 virou a fonte primária;
- o CSV de movimento deve conter `KT_x_m`, `KT_y_m`, `KT_z_m`,
  `KT_hand`, `KT_src`, `KT_onset`;
- `KT_src=1` = triangulado (par ou Kinect+aux); `KT_src=2` = depth do Kinect;
- se `KT_src=2` dominar na ME, as auxiliares não estão sendo aceitas: checar
  enquadramento/luz/calibração antes de continuar;
- os marcadores 778/779/780/781/782/783 e 811–814 devem aparecer no JSON.

## 5. Depois da sessão

Conferir:

- [ ] 100 trials no JSON;
- [ ] 25 trials por classe;
- [ ] 4 blocos completos;
- [ ] todos os trials com `KT_*` válido no trecho de ME;
- [ ] marcadores 778/779/780/781/782/783;
- [ ] arquivos CSV + JSON + log salvos em `outputs/eeg/` e vídeos em `F:`;
- [ ] anotar fadiga, estratégia e intercorrências no histórico.

## 6. Se algo falhar

| sintoma | ação |
|---|---|
| Kinect sem RGB | fechar Kinect Studio; rodar `preview_kinect.py`; checar cabo USB 3.0/fonte |
| aux0/aux1 com RMS alto | recalibrar; não iniciar |
| mão fora do enquadramento | ajustar câmeras; usar `--aux-cameras 0,1` |
| link EEG caiu | verificar g.Nautilus; a sessão pode ser abortada com ESC |
| trial errado | C cancela; não tentar “consertar” no meio da MI |

## 7. Arquivos de referência

- código: `src/mestradopy/core/eeg_motor_paradigm.py`
- preflight: `scripts/verificar_preflight_aquisicao.ps1`
- calibrações: `configs/calibracao/`
- análise do piloto: `docs/validation/ERD_ERS_MI_ONSET_20261127.md`
