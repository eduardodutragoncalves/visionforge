# Implementação da aba Ingest

A branch local `feature/ingest-redesign` foi criada a partir de `3b54479`, com as mudanças anteriores do workspace preservadas. A proposta guiada é a base desta entrega. A captura da aba anterior e as propostas estão no pacote visual apresentado na etapa de design.

| ID | Escopo | Prioridade | Estado | Estratégia e critério |
| --- | --- | --- | --- | --- |
| ING-F00-COM-01 | Auditoria e baseline | P0 | DONE | Mapear a aba Ingest de ProjectDataset, a preferência por projeto, os seletores Electron, o importador rotulado, os contratos Engine e as funções de pré-anotação e validação. Registrar branch e cópia anterior dos arquivos sobrepostos. |
| ING-F01-COM-01 | Composição guiada | P0 | DONE | Reusar shell e tokens Workspace. Colocar entradas de mídia, arquivo rotulado e catálogo em fontes distintas. Mostrar totais e histórico reais, com painel de atividade responsivo. |
| ING-F02-COM-01 | Fila local e IPC | P0 | DONE | Acumular imagens, vídeos e pasta para revisão, selecionar em lote por diálogo ou arraste e encaminhar aos endpoints atuais. Preservar resultados parciais e expor erros por tipo ou item. |
| ING-F03-COM-01 | Arquivo rotulado e catálogo | P0 | DONE | Reusar busca, cache por projeto e credenciais. Separar seleção, inspeção, download, mapeamento e importação confirmada. Preservar mapeamento e reconfirmação do arquivo. |
| ING-F04-COM-01 | Estados e acessibilidade | P0 | DONE | Reusar progresso do Engine quando disponível e exibir fase e tempo nos demais casos. Manter foco, navegação por teclado, falhas recuperáveis e movimento reduzido. |
| ING-F05-COM-01 | Validação e pré-anotação | P0 | DONE | Manter o comportamento existente, oferecer feedback junto às ferramentas e verificar entrada por Projects e retorno de Labeling. |
| ING-F06-LNX-01 | Linux | P0 | DONE | Typecheck, lint, Engine descartável, Chromium e Electron x64. Verificar arraste, importação mista, catalogação e mapeamento, progresso, total atualizado e layout. |
| ING-F06-WIN-01 | Windows | P1 | BLOCKED | Host Windows indisponível. Validar picker, arraste, nomes com Unicode e DPI no host correspondente. |
| ING-F06-MAC-01 | macOS | P1 | BLOCKED | Hosts macOS indisponíveis. Validar seletores, arraste, permissões e Retina nas arquiteturas suportadas. |
| ING-F07-COM-01 | Revisão local | P0 | DONE | Registrar resultados, capturas, escopo pendente e instruções de revisão. Preservar os projetos de uso. |

A ingestão de mídia usa `/dataset/ingest/files`, `/directories` e `/videos` e devolve contagens e avisos no final. O download de catálogo prepara o arquivo. A inspeção devolve a assinatura utilizada na gravação, que usa o mapeamento de classes. O progresso da importação rotulada e da validação é correlacionado por projeto e ID. A extração de mídia e o download do catálogo usam fase e tempo decorrido. Validação e pré-anotação permanecem nas ações existentes. A prevenção de regressões deve cobrir respostas atrasadas, projeto trocado, seleção cancelada, itens rejeitados e confirmação explícita de gravação.

Rollback por arquivo novo e por hunk nas alterações compartilhadas. A cópia anterior dos arquivos sobrepostos e o estado Git estão no diretório indicado por `/tmp/visionforge-ingest-audit-path` neste ambiente. Mantenha o workspace real intacto em testes que gravem dados.

Os comandos executados, as evidências e as pendências de validação estão no [relatório local](validation.md).
