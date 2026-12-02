# Diagnóstico da taxa de EEG do piloto 02/12 — PARCIAL

**Status:** interrompido por limite de uso. **Nenhuma taxa foi medida, nenhum
código foi alterado. Causa raiz NÃO provada.**

## Dados de partida (vindos do briefing, não reverificados aqui)

- Piloto 02/12: ~116 linhas/s em vez de 500; linha de 60 Hz indica EEG
  amostrado a 500 Hz e linhas contíguas (pipeline atrasado em relação ao
  aparelho). Sessão de 01/12 (S01_151734): 500,0 Hz.

## Verificado no código

1. `sys.setswitchinterval(0.0005)` **já está** em `main()`
   (`eeg_motor_paradigm.py:7632`). Entrou no commit `b8d1d73` (01/12 17:59),
   depois da sessão de 500 Hz (01/12 15:17) e antes do piloto (02/12 10:58).
   Pelas datas, o piloto rodou com ele e a sessão de 01/12 sem ele.
   **Hipótese principal a testar primeiro** (comparar 0,005 x 0,0005). O mesmo
   commit trouxe `--aquisicao-raw`, log e vigia dos IMUs.
2. O callback do g.Nautilus chama `self.cycle()` de forma síncrona na thread de
   aquisição (`gpype/backend/sources/g_nautilus.py:353-376`,
   `gtec_gds/g_nautilus.py:388-391,523-525`).
3. O nó `Sync` não usa contador do aparelho: numera contando amostras, então
   não detecta perda.
4. `enable_counter` **substitui o canal 1** pelo contador; `link_quality` e
   `validation_indicator` **acrescentam canais** (o muxer/CSV mudariam).
5. `frame_size` no aparelho real: só 1 ou o NumberOfScans recomendado para a
   taxa (`gtec_gds/g_nautilus.py:206-215`); 8/16/25 podem ser recusados.
6. Coluna `Time` é nominal: `file_writer.py:269-272` calcula
   `índice / sampling_rate`. O cabeçalho do CSV do piloto
   (`Time, Ch01..Ch33`) mostra que `RecordingCsvWriter._write_block` não é
   usado (a classe é uma chain; quem escreve é o nó interno).
7. `RecordingMuxer` dá `sample_index` no momento do processamento: com atraso,
   o marcador cai em amostra adquirida antes do evento.

## Onde estão os dados

As gravações foram movidas por outro processo em 02/12 ~16:52 para
`C:\mestradopy\data\gravacoes\<sessao>\` (piloto:
`20261202_105831_piloto01_julie_s1_op_eduardo\eeg.csv`). Só leitura aqui.

## Falta fazer

- Medir a taxa por cenário com `--source generator` (pipeline; +Kinect; +IMU;
  +raw; tudo; switchinterval 0,005 x 0,0005; frame_size).
- `core/eeg_rate_monitor.py`, integração (alarme, marcador, sidecar
  `_tempo.csv`, bloco `taxa_efetiva`), script de reescrita do `Time`,
  mitigação, testes, `ESTADO_ATUAL.md`, `DECISOES.md`, histórico.
