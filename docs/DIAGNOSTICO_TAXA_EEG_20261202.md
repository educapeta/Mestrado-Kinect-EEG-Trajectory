# Diagnóstico da taxa de EEG do piloto 02/12 (PILOTO01)

Autor: Claude · 02/12/2026 · branch `claude/taxa-eeg-0212`
Máquina das medições: EDUARDO-PC (i9-9900KF, Windows 10, plano de energia
"Equilibrado").

## Conclusão

- **O piloto perdeu cerca de três quartos do EEG.** Não é erro só da coluna
  `Time`, nem 128 Hz, nem apenas atraso.
- **Causa no software (reproduzida com a fonte sintética, não com o
  amplificador):** dois defeitos juntos faziam o consumo de EEG ficar muito
  abaixo de 500 Hz:
  1. `hotkeys.py`: o laço do vigia de teclas usava `wait()` num `Event` já
     setado, que retorna na hora; a thread girava sem dormir (0,7–0,9 núcleo);
  2. `sys.setswitchinterval(0.0005)` em `main()` (commit `b8d1d73`, 01/12
     17:59, posto para a fila UDP dos IMUs).
- Cronologia compatível: a sessão de 01/12 15:17 (500,0 Hz) rodou com o
  defeito 1 mas **sem** o 2; o piloto de 02/12 rodou com os dois.
- **O que não está provado:** o mesmo efeito no g.Nautilus real (não estava em
  uso nas medições). A taxa do piloto (116) é menor que a do gerador na
  configuração completa (163); atribuir a diferença ao custo maior do driver
  real é inferência. Falta o teste de 2 min na bancada (fim deste documento).

## Evidência nos dados do piloto (somente leitura)

| Observação | Valor |
|---|---|
| Linhas do CSV / duração dos vídeos | 272.612 / 2.349 s ≈ 116 linhas/s |
| Taxa entre eventos (`sample_index` × `monotonic_s`) | 116,95 linhas/s |
| Linha de rede | 0,12012 ciclo/linha = 60 Hz **se** as linhas são a 500 Hz |
| Alfa de olhos fechados (84× o de olhos abertos) | 0,02002 ciclo/linha = 10,0 Hz a 500 Hz |

Logo o aparelho não estava em 128 Hz: dentro de um trecho as linhas são
vizinhas a 500 Hz.

**Também não é atraso contínuo** (hipótese do briefing inicial, de que o CSV
conteria os primeiros 545 s de EEG real): o bloco de alfa está nas linhas
66.213–80.403; no vídeo do Kinect (MediaPipe face landmarker) os olhos só ficam
fechados de 4151,75 a 4273,58 s (`monotonic`), o que casa com as linhas dos
marcadores 276/277/785; no instante para onde o atraso contínuo levaria o bloco
(3720–3750 s) os olhos estavam abertos.

**O EEG entrou em pedaços:**

- 78 saltos instantâneos em modo comum (emendas) ao longo do arquivo;
- os intervalos de relógio entre emendas são múltiplos inteiros de ~13,0 s
  (12,3–13,35 s localmente);
- cada ciclo tem ~1.500–1.600 linhas ≈ 3,2 s de dado contíguo;
- modelo `t_real(linha) = relógio(início do ciclo) + δ + (linha − início)/500`:
  com δ = −0,06 s, **30 de 37 piscadas do EEG casam com piscadas do vídeo em
  até 0,15 s (81%)**; nos deslocamentos fora do pico, no máximo 10 e em média
  3,7.

Leitura: a cada ~13 s o dado é novo; os primeiros ~3,2 s são consumidos e ~9,8 s
se perdem. Compatível com um buffer de ~10 s antes do g.Pype que enche e é
descartado (o mecanismo exato do buffer é inferência).

Detector das emendas (CSV em µV corrigidos, ver "unidades"):

```python
D = np.diff(Y, axis=0); a = np.median(np.abs(D), axis=1)      # Y: (n, 32)
emendas = [i + 1 for i in range(2, len(a) - 2)
           if a[i] > 60 and max(a[i-2], a[i-1], a[i+1], a[i+2]) < 0.25 * a[i]]
```

### Consequências para a análise

- Os marcadores estão na linha coerente com o relógio, mas o **EEG daquela
  linha pode ter sido adquirido até ~10 s antes**.
- **As análises FBCSP desta sessão são inválidas** (tanto com fs = 500 quanto
  com fs = 116: ME/MI ≈ acaso). Não contam como resultado negativo sobre
  esquerda/direita: as janelas em geral não contêm o EEG do trial.
- Recuperação parcial é possível em princípio: eventos que caem nos primeiros
  ~3,2 s de um ciclo têm `linha = início + (t − relógio(início))·500`. **Não
  implementado**; antes é preciso contar quantas janelas ME/MI sobram.

## Medições com a fonte sintética (`--source generator`, 500 Hz, 32 canais)

Paradigma real, taxa pelo contador do `RecordingMuxer` contra
`time.monotonic()`, 20–40 s após aquecimento. IMU = pacotes UDP simulados a
68 Hz nas portas 4210 e 4211 (loopback, não é o Wi-Fi do ESP32). "Raw" =
subprocesso de vídeo com as câmeras reais.

| Cenário | Como o piloto rodou (defeito 1 + 0,0005) | Só defeito 1 corrigido (0,0005) | Só intervalo padrão (defeito 1, 0,005) | Os dois corrigidos |
|---|---|---|---|---|
| (a) só pipeline | **188 e 198 Hz** | 500 (thread da fonte 94% ocupada) | 500 | 500 (28%) |
| (b) + Kinect/TrackingThread | **175** | – | – | 500 (24%) |
| (c) + IMU 2 portas | **187** | – | – | 500 (28%) |
| (d) + `--aquisicao-raw` (aux0/aux1) | **198** | – | – | 500 (25%) |
| (e) tudo (Kinect + janela + raw 3 vistas + IMU) | **163** | **387** | – | 500 (26%) |
| código final deste branch, (e), 120 s | | | | **500,1 Hz**; janela 5 s 494–503; atraso −0,02 s; 0 alertas; IMU 68 Hz por lado, maior lacuna 0,09 s |

Entre parênteses: fração do tempo que a thread da fonte passa ocupada (folga).

- Nenhum componente isolado explica a queda: ela já existe no pipeline sozinho
  (disputa pelo GIL entre a thread da fonte, o vigia de teclas girando e o
  escopo Qt). Kinect e IMU pioram pouco; o vídeo raw (subprocesso) não pesa.
- **Corrigir só um dos dois não basta** na configuração completa (387 Hz).
- `frame_size` (cenário a, com `RecordingMuxer` adaptado): com os dois defeitos,
  8/16/25 já davam 500 Hz (ocupação 29/15/7%); com os dois corrigidos, 16 → 4%.
  No g.Nautilus real o driver só aceita 1 ou o NumberOfScans recomendado para a
  taxa (não consultado, aparelho não usado).
- Observado nas duas configurações em (e): `AcquireFrame` COMError no fluxo de
  profundidade e Kinect RGB a 15 fps (ambiente à noite; o Kinect v2 cai para
  15 fps com pouca luz – não verificado). Sem relação com a taxa de EEG, mas
  vale olhar na bancada.
- Os vídeos gravados nessas medições foram apagados.

## O que foi alterado

| Arquivo | Mudança |
|---|---|
| `core/hotkeys.py` | laço dorme de verdade entre varreduras |
| `core/eeg_motor_paradigm.py` | removido o `setswitchinterval(0.0005)` fixo (`--switchinterval`, padrão 0); monitor de taxa no muxer e no `LinkWatchdog`; faixa de alarme na tela do paradigma; aviso na janela do Kinect (antes o "LINK EEG PERDIDO" não aparecia no modo raw); marcadores **895** (taxa baixa) e **894** (voltou); bloco `taxa_efetiva` no `*_eventos.json`; por evento `atraso_eeg_s`, `taxa_janela_hz`, `sample_index_emissao`; `frame_size > 1` aceito como opção (padrão continua 1) |
| `core/eeg_rate_monitor.py` (novo) | taxa em janela de 5 s e acumulada; AVISO < 95%, ALERTA < 90%, histerese de 2% e 5 s estáveis para melhorar; sidecar `<csv>_tempo.csv` a cada 50 amostras com flush de 1 s; veredito OK / ATENCAO / REPROVADA |
| `tools/reconstruir_tempo_eeg.py` (novo) | copia o CSV com `Time` refeito pelo sidecar ou pelo `*_eventos.json`; não altera o original |
| `tests/test_eeg_rate_monitor.py` (novo) | 10 testes (unitários, hotkeys, alarme, ferramenta, integração com gerador e carga de CPU: 501 → 240 Hz com ALERTA e marcador 895; `frame_size` 16) |

`atraso_s` = relógio decorrido − amostras/fs (**positivo = faltam amostras**;
sinal invertido em relação à fórmula do briefing, para o nome fazer sentido).

`RecordingCsvWriter._write_block` **não é chamado** (`gp.CsvWriter` é uma
chain): o CSV sai como `Time, Ch01..ChNN` com `Time` nominal. Não foi "ligado"
porque mudaria os nomes das colunas que os leitores usam; ficou documentado na
classe.

## Testes que já existiam

17 rodados (`tests/manual`, paradigma e vizinhos): 13 passam. 4 falham **igual
no commit base** `fdd8703`: `test_cue_estimulos`, `test_paradigm_aux_pair`,
`test_paradigm_melhorias` e `test_estrutura_raiz` (este só por rodar num
worktree: o arquivo `.git`).

## Outros achados (não alterados; decidir)

1. **Unidades do EEG.** No piloto, valor do CSV = µV × 1,3411e-4 (=
   2250000/2²⁴/1000): `CountsToMicrovolts` converte counts→µV um dado que o
   `gtec_gds` aparentemente já entrega em µV. Dividindo por esse fator os
   números ficam fisiológicos (piscadas ~226 µV, alfa ~20 µV). Confirmar no
   g.Recorder; `--sem-escala-uv` já desliga a conversão. Padrão não mudado.
2. **Eventos adiados por colisão** na mesma amostra só entram quando o hold do
   anterior acaba e podem ficar segundos atrasados na coluna `Marker` (vistos em
   782/783/789/794/811). O JSON agora traz `sample_index_emissao`; a coluna
   `Marker` não mudou.
3. Outro agente tem mudanças **não commitadas** em `C:\mestradopy`
   (`eeg_motor_paradigm.py`: `--operador`, `--pasta-sessoes`; runbook; teste).
   O merge deste branch vai tocar o mesmo arquivo.

## Verificar na bancada antes da próxima sessão

1. g.Recorder/GDS: taxa configurada 500 Hz; olhar o contador de amostras; ver se
   a amplitude lá bate com o CSV (item "unidades").
2. Teste de 2 min com o comando do runbook (`--aquisicao-raw`, IMUs ligados):
   no console `fs=500Hz(OK)`; no fim `TAXA EEG -> OK`; nenhum 895 no JSON; sem
   faixa vermelha/laranja na tela.
3. Gerenciador de Tarefas durante o teste: CPU do Python do paradigma, outros
   processos pesados (OneDrive, antivírus, outro agente rodando testes).
4. Link do g.Nautilus (distância, USB do rádio, bateria).
5. Se ainda alarmar: tentar `--frame-size` com o NumberOfScans recomendado
   (o erro do driver informa o valor), e plano de energia "Alto desempenho".
6. IMUs com o ESP32 real: conferir taxa/lacunas, porque o ajuste de GIL que
   saiu tinha sido posto por causa deles.
