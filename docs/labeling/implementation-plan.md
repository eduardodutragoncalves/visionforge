# Implementação da aba Labeling

Branch local `feature/labeling-redesign` a partir de `80e4385`. O checkout contém mudanças anteriores de Projects, Ingest, Engine e deploy. Os arquivos compartilhados foram copiados antes da edição. As duas capturas da aba atual e o protótipo aprovado estão no pacote visual da proposta.

| ID | Escopo | Prioridade | Estado | Estratégia e critério |
| --- | --- | --- | --- | --- |
| LAB-F00-COM-01 | Auditoria e baseline | P0 | DONE | Mapear seleção por página, atalhos, fila de gravação, Canvas, revisão, filtros e preferências. Registrar o checkout e preservar os pontos compartilhados. |
| LAB-F01-COM-01 | Estado e conclusão | P0 | DONE | Separar edições locais confirmadas e pendentes. Contar rotuladas conforme a tarefa. Manter contexto e tratar falhas/reenvio. |
| LAB-F02-COM-01 | Detecção focada e variante de fila | P0 | DONE | Mover o canvas e o inspetor para o centro do fluxo. Manter faixa e fila virtualizadas com preferências por projeto. |
| LAB-F03-COM-01 | Classificação em fila | P0 | DONE | Reorganizar a grade, escopo selecionado, filtros, atribuição e ações de sugestão, preservando a lógica e desfazer. |
| LAB-F04-COM-01 | Editor e acessibilidade | P0 | DONE | Reusar geometria, desenho e resize. Destacar caixa e rótulo ativos no topo e oferecer operações de revisão no painel. |
| LAB-F05-COM-01 | Integração e performance | P0 | DONE | Preservar rotas, modelos, atalho de entrada, filtros e virtualização. Testar estados e regressões em workspace descartável. |
| LAB-F06-LNX-01 | Linux e revisão local | P0 | DONE | Rodar testes, lints, build e Electron Linux. Capturar a tela real, registrar o que permanece pendente e manter a entrega local. |
| LAB-F06-WIN-01 | Windows | P1 | BLOCKED | Validar DPI, atalhos e Canvas no host nativo. |
| LAB-F06-MAC-01 | macOS Intel/Apple Silicon | P1 | BLOCKED | Validar Retina, Cmd, precisão e renderização em hosts nativos. |

O editor atual usa a posição renderizada do elemento de imagem para normalizar coordenadas. A revisão de detecção usa `/images/{id}/review` e recebe a imagem já persistida. A classificação possui fila serial de gravação que sobrepõe alterações locais ao conjunto carregado. A lista e os totais precisam distinguir o estado de edição da confirmação dessa fila. Miniaturas da detecção usam uma janela virtual e a classificação monta a grade em partes.

Rollback via comparação por arquivo e hunk com a cópia apontada por `/tmp/visionforge-labeling-audit-path`. Preserve Ingest e mudanças locais anteriores. Testes mutáveis em Engine e workspace descartáveis.

Os resultados e as pendências de validação estão no [relatório local](validation.md).
