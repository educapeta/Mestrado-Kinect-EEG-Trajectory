@AGENTS.md

# Notas específicas do Claude

- As regras comuns a todos os agentes estão no `AGENTS.md` (importado acima).
  Não duplicar regras aqui; mudar no `AGENTS.md`.
- Branch de trabalho: `claude/<tarefa>`.
- Nas entradas do `docs/guias/HISTORICO_ITERACOES.txt`, usar a tag `[Claude]`.
- O leitor de arquivos remoto do Claude recusa arquivos com hardlink. O log
  canônico é `docs/guias/HISTORICO_ITERACOES.txt`; se ele voltar a ter
  hardlink com a raiz, pedir ao usuário para remover o atalho da raiz.
