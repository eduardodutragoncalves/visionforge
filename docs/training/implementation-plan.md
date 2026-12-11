# Training · Plano de implementação

Baseline em 11/12/2026, branch de trabalho `feature/labeling-redesign` a partir de `e2e6ad1`. O checkout estava limpo e alinhado a `origin/main`. A proposta aprovada cobre a configuração em `/projects/:projectId/train/setup` e o acompanhamento em `/projects/:projectId/train/live/:runId`.

| ID | Entrega | Estado | Evidência |
| --- | --- | --- | --- |
| TRN-F00-COM-01 | Auditar as rotas, o runner e a persistência | DONE | Baseline da proposta e contratos descritos em `validation.md`. |
| TRN-F01-COM-01 | Configuração guiada e bancada com rascunho comum | DONE | Verificação em navegador e Electron empacotado. |
| TRN-F02-COM-01 | Compatibilidade, versões do dataset, split e parâmetros do modelo | DONE | Validação antes do envio e treino de classificação com versão selecionada. |
| TRN-F03-COM-01 | Capacidades de execução, VRAM por GPU e submissão repetível | DONE | Testes de contrato, retentativa após perda de resposta e treino físico CUDA. |
| TRN-F04-COM-01 | Fila, monitor persistido, cancelamento, parada e recuperação após desconexão | DONE | Playwright, testes de API e processo local real. |
| TRN-F05-COM-01 | Estados visuais, acessibilidade e movimento reduzido | DONE | Formulários rotulados, foco de diálogo, estados visíveis e testes em larguras de desktop. |
| TRN-F06-COM-01 | Limitar leituras de métricas, logs e consultas repetidas | DONE | Leitura limitada no Engine, um poll do monitor e interrupção de requisição antiga. |
| TRN-F07-LNX-01 | Validação no Linux em CPU, CUDA e Electron | DONE | Resultados e capturas listados em `validation.md`. |
| TRN-F07-WIN-01 | Validação nativa de treino e parada no Windows | IMPLEMENTED_UNVERIFIED | Requer execução em Windows com o runtime configurado. |
| TRN-F07-MAC-01 | Validação nativa no macOS, incluindo Metal/MPS | IMPLEMENTED_UNVERIFIED | Requer execução em hardware Apple compatível. |

A implementação mantém as rotas públicas e a persistência existente. A etapa Dataset consulta a compatibilidade do dataset corrente ou da versão selecionada. A bancada e o modo guiado compartilham o envio e o rascunho de sessão. O Engine usa um identificador de submissão por projeto para reconhecer a repetição do mesmo pedido após uma resposta perdida.

Os destinos de treino exibidos correspondem à execução nesta máquina. Conda e Docker aparecem quando o executável é detectado. A parada é oferecida para processos locais e Conda gerenciados pelo Engine. Para Docker, o monitor mostra a orientação de usar os controles do container.

Em caso de rollback, reverta o commit de implementação e reinicie o Desktop e o Engine após a conclusão de trabalhos ativos. Os novos campos de metadados são opcionais nos documentos existentes. Preserve o SQLite e os diretórios de execução que contêm os checkpoints, as métricas e os logs.
