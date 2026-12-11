# Prompt completo para Codex · Redesign de Training do VisionForge

## Objetivo

Reformule a configuração e o acompanhamento dos treinos no VisionForge Desktop. A pessoa deve conseguir saber se o dataset está pronto, conferir o que será executado, escolher o dispositivo, acompanhar a fila e entender o progresso da execução depois de voltar ao projeto ou reabrir o aplicativo.

Use o mesmo sistema visual de Dashboard, Projects, Ingest e Labeling. Os protótipos navegáveis ilustram duas apresentações da configuração e um monitor compartilhado. As contagens, métricas e GPUs nas capturas são exemplos. Use somente os valores e capacidades retornados pelo Engine na implementação.

## F00 · Auditar o fluxo atual

1. Leia as instruções do repositório e registre branch, HEAD, mudanças locais, sistema, versão do Electron, ambiente Python e comandos de teste. Capture a configuração e uma execução lida do histórico. Use workspace descartável para exercitar ações mutáveis.
2. Trace os acessos pelo botão Train nos cards de Projects, pela navegação do projeto e pelas ações de treino nas telas de dataset. Preserve as rotas `/projects/:projectId/train/setup` e `/projects/:projectId/train/live/:runId` e os atalhos existentes.
3. Identifique as opções de dispositivo, ambiente, modelo e destino que o Engine executa de fato em cada combinação suportada. Valide Conda, Docker, RunPod e Colab separadamente da opção local. Dê nomes que descrevam a ação disponível. Uma exportação, quando suportada, deve aparecer como exportação.
4. Mapeie os estados persistidos e a compatibilidade das execuções antigas. Registre, para cada estado, a origem no Engine, campos disponíveis, transições válidas e ações permitidas.
5. Use `docs/training/implementation-plan.md` para acompanhar as atividades com IDs como `TRN-F00-COM-01`, `TRN-F02-COM-01` e `TRN-F07-LNX-01`, responsáveis, status, evidências e regressões preexistentes. Identifique limitações observadas por plataforma.

| Área | Fontes iniciais |
| --- | --- |
| Configuração e histórico | `apps/desktop/src/pages/TrainSetup/index.tsx`. Confira inicialização, `handleStart`, recuperação da configuração, versões, histórico e exclusão. |
| Fila e acompanhamento | `apps/desktop/src/components/training/TrainingQueue.tsx`, `apps/desktop/src/pages/LiveRun/index.tsx`, `TrainingChart`, `GpuCharts` e `LogViewer`. |
| Sincronização do Desktop | `apps/desktop/src/hooks/useEngineConnection.tsx`, `apps/desktop/src/store/trainingStore.ts` e `apps/desktop/src/store/engineStore.ts`. |
| Contratos do Engine | `engine/api/runs.py`, `engine/api/run_actions.py`, `engine/api/endpoints.py`, `engine/orchestrator/core.py` e `engine/services/training_activity.py`. |
| Recursos e dataset | `engine/services/training_devices.py`, `engine/services/hardware.py`, `engine/services/dataset_service.py`, APIs de dataset e componentes de compatibilidade de Ingest. |
| Identidade visual | `apps/desktop/src/index.css`, tema do shell, `pages/projects.css`, componentes de formulário e conjunto de ícones Lucide. |

## F01 · Organizar a configuração

- **Modo guiado.** Estruture Dataset, Model, Compute e Review em uma sequência com retorno, avanço e navegação direta entre etapas. Use texto e ícone para comunicar etapa atual, revisada e inválida. O resumo lateral acompanha a configuração inteira. Mostre o bloqueio junto ao campo e leve o foco ao primeiro requisito pendente ao tentar confirmar.
- **Bancada.** Use os mesmos formulários em painéis abertos para quem ajusta várias opções e repete treinos. Dê acesso imediato ao histórico, à fila e à revisão. A pessoa pode mudar de modo sem perder valores, projeto, seleção de versão ou edição em andamento. Use um único formulário e uma única validação para as duas apresentações.
- **Responsividade.** Use duas colunas quando houver espaço, mantenha o resumo junto ao botão de envio e empilhe em janela estreita. Reutilize os componentes de navegação e ação do aplicativo. Separe a configuração de um run em andamento. Abrir ou acompanhar um treino existente preserva o rascunho de um próximo.
- **Histórico.** Mantenha a busca, ordenação, métricas por tarefa, indicadores de artefatos, atalhos para resultados e cópia de parâmetros em uma nova configuração conforme as ações atuais. Identifique modelo, versão do dataset se aplicável, data, dispositivo quando registrado e resultado. Preserve as confirmações que explicam os artefatos removidos e as restrições de exclusão de runs ativos.

## F02 · Dataset e parâmetros

- Mostre a tarefa do projeto, origem e versão do dataset quando aplicável, classes e quantidade de imagens elegíveis. Reaproveite a verificação de compatibilidade usada em Ingest. O denominador usa as regras do Engine para a tarefa escolhida. Uma imagem de detecção sem caixa válida fica fora do conjunto elegível segundo o contrato atual. Se o dataset exigir preparação, explique o motivo e ofereça a navegação para corrigir em Dataset.
- Diferencie classificação, detecção e outras tarefas somente quando suportadas pelo fluxo real. Preserve a criação, seleção e exclusão de versões de dataset nos fluxos compatíveis. Indique se a execução usa dataset corrente ou versão selecionada. Valide no Engine qualquer mudança concorrente de versão ou projeto.
- Apresente Train, Validation e Test como três porcentagens inteiras entre 0 e 100. Preserve o padrão 80/20/0 e valide soma de 100. Consulte requisitos mínimos do Engine antes de fixar limites adicionais por tarefa. Mostre estimativas de imagens arredondadas como estimativas. Exiba contagens finais somente após a preparação confirmada.
- Mostre o formato consumido pelo framework. Preserve filtros de base models, pesos e versões compatíveis. Mantenha os valores atuais de épocas, tamanho de imagem, batch e opções avançadas. Reutilize a normalização atual de batch em múltiplos de 16, no intervalo de 16 a 2048, onde aplicável. A revisão mostra o valor efetivamente enviado.
- Indique consequências de resolução ou batch maiores com as informações disponíveis de capacidade. Uma heurística de memória é uma estimativa. Mantenha a seleção mesmo após uma falha recuperável e permita editar os parâmetros antes de enviar outro run.

## F03 · Dispositivo e admissão

- Use `/capabilities` para descobrir a seleção permitida pelo runtime. Apresente Automático, CPU, CUDA individual ou múltipla e Apple GPU via Metal/MPS somente quando compatíveis. Mostre o índice e o nome dos dispositivos. Revalide o dispositivo se o Engine reconectar com capacidades diferentes. Identifique separadamente o dispositivo solicitado e o efetivamente reportado pelo worker.
- Para espera por VRAM, reutilize o suporte do Engine a CUDA explícita em execução local Ultralytics. Valide um inteiro positivo em MiB. Explique que **cada GPU selecionada precisa atingir o mínimo**. Use o instantâneo de hardware para prévia e as leituras associadas ao próprio run para explicar a espera. Mostre leitura indisponível quando o vínculo com o dispositivo ou o sensor estiver ausente. Indique a idade da amostra ao perder atualização. A espera por memória tem motivo e fila, sem ETA presumida.
- O painel Review resume dataset, split, modelo, framework, épocas, batch, resolução, runtime, dispositivo e condição de VRAM. Em bancada, a ação Review & queue abre o mesmo conteúdo. Preserve o que puder ser conservado após uma falha de validação.
- Envie a configuração final por `POST /projects/{projectId}/runs`. Preserve `config` e seus campos existentes, como `dataset_version_id`, `gpu_devices`, `gpu_mode`, percentuais de split, formato e `runtime_config`. Envie `min_free_vram_mib` somente quando selecionado e suportado. Mostre “Enviando” durante a requisição e “Na fila” depois que o Engine devolver o `run_id`. Ofereça “Acompanhar run”.
- Proteja contra duplo clique, cliques durante envio e respostas para o projeto anterior. Com resposta incerta, reconcilie execução e fila antes de permitir reenvio. Se o contrato ainda exigir idempotência no servidor para distinguir duas submissões idênticas, implemente a correlação persistida em conjunto com o Engine. Uma falha em outra parte da tela preserva o reconhecimento de uma submissão já aceita.

## F04 · Fila, monitor e retorno a um run

| Situação | Comportamento esperado |
| --- | --- |
| Na fila | Mostre run, estado, posição quando retornada e escopo da fila. A fila do Engine pode incluir outros projetos. Identifique o projeto correspondente em cada item. |
| Aguardando VRAM | Mostre limite e memória livre por GPU. Distinga GPU abaixo do limite, leitura indisponível e amostra desatualizada. |
| Preparando | Indique preparação de dataset, processo ou carregamento de pesos conforme evidência do Engine. Use progresso indeterminado até existir um total real. |
| Treinando | Mostre época atual e total, tempo decorrido desde o início real e métricas observadas. Exiba ETA com pelo menos duas épocas concluídas e tempos válidos, identificada como estimativa. |
| Conexão interrompida | Preserve o último estado confirmado, métricas, posição e hora da atualização. Marque os dados como desatualizados e consulte novamente após reconectar. |
| Solicitação de parada | Bloqueie cliques repetidos para o mesmo run, apresente o pedido em andamento e aguarde confirmação do Engine. Continue aplicando eventos pertinentes até o estado final. |
| Cancelado, interrompido, concluído ou falhou | Mostre o estado efetivamente persistido, timestamps e motivo quando fornecido. Ofereça resultados ou checkpoint quando existentes. Ofereça reaproveitar configuração após falha quando suportado. |
| Sem acesso ou run inexistente | Diferencie Engine indisponível, projeto removido e run ausente. Preserve a navegação de volta e ofereça nova consulta somente quando recuperável. |

- Hidrate ao abrir a rota e após reconectar com `GET /projects/{projectId}/runs/{runId}`, `GET /training/queue` e `GET /training/activity` onde aplicável. O manifesto contém dados persistidos e Activity expõe a última amostra disponível de um run ativo. Verifique quais contratos existentes fornecem histórico, timestamps, métricas e logs. Se for preciso expor uma parte persistida, adicione uma leitura paginada ou limitada ao Engine e preserve a compatibilidade com runs sem esses dados.
- Integre os eventos de `train/started`, `train/metrics`, `train/logs`, `train/completed` e os demais estados encontrados no orquestrador. Correlacione sempre por projeto e run. Proteja a hidratação contra respostas fora de ordem e deduplique amostras e logs com identificadores estáveis quando disponíveis. Combine o histórico com o stream sem retroceder de um estado confirmado por conta de um poll anterior. Um estado terminal do Engine prevalece.
- Use `POST /projects/{projectId}/runs/{runId}/cancel-queued` para um run pendente. Use `POST /runs/{runId}/stop` para solicitar parada ao worker. Se o run iniciar entre o clique e a confirmação de cancelamento, recarregue seu estado e ofereça a ação aplicável. O diálogo nomeia o run e explica o efeito da ação.
- Apresente perda e desempenho em eixos ou gráficos legíveis. Use Accuracy para classificação e mAP50/mAP50–95 para detecção onde houver dados; aceite outros campos realmente emitidos para a tarefa. Mostre o critério de agregação e unidades. Trate zero medido como válido e amostra ausente como indisponível. Campos antigos podem faltar. O passo do gráfico segue a época ou o timestamp real.
- Disponibilize logs com nível e horário quando conhecidos, filtro, cópia e pausa da rolagem automática para inspeção. Preserve a posição de quem rolou para trás ao chegar uma nova linha. Use um buffer limitado e mantenha o histórico acessível de acordo com a persistência do Engine. Evite renderizar linha por linha em grandes rajadas.

## F05 · Feedback, acessibilidade e movimento

| Etapa | Feedback e movimento |
| --- | --- |
| Abrir | Skeleton com o tamanho dos cartões quando a primeira consulta demora. Mostre indisponibilidade e recarregamento com ação contextual. |
| Mudar de etapa ou apresentação | Transição discreta de opacidade de 100 a 180 ms. Preserve valores e posição relevante. Posicione o foco no título ou no primeiro requisito pendente. |
| Editar split e parâmetros | Atualize resumo e barras logo após a edição. Informe os erros junto aos campos, use texto além de cor e preserve a digitação de valores parciais. |
| Confirmar e entrar na fila | Indicador indeterminado durante envio. Mostre confirmação somente depois do identificador aceito. Ao falhar, mantenha os valores e apresente o próximo passo disponível. |
| Esperar e treinar | Use estado textual e ícone. Anime a barra apenas quando uma amostra real avançar. Anuncie mudanças de estado importantes com região ao vivo, evitando anúncios a cada época ou atualização de hardware. |
| Parar ou encerrar | Mostre pedido recebido e depois o resultado confirmado. Ao fechar um diálogo, devolva o foco ao controle de origem ou ao título da próxima tela quando houver navegação. |

Aplique `prefers-reduced-motion`. Use foco visível, navegação por teclado, rótulos explícitos, contraste de texto e controle de zoom. Torne as métricas principais legíveis fora do gráfico. Teste botões indisponíveis com motivo disponível no contexto. Evite informação essencial dependente de hover.

## F06 · Integração e desempenho

- Use os componentes e tokens existentes antes de criar novos. Reutilize o poll de hardware, o contexto do Engine e a conexão WebSocket do aplicativo. Evite um socket por run e consultas duplicadas entre Setup, Monitor e Dashboard. Modele cancelamento de leituras ou descarte de resultados antigos em mudanças rápidas de projeto.
- Controle a frequência de atualização da telemetria e a quantidade de dados em tela. Preserve o gráfico, filtros e rolagem durante eventos do worker. Use os identificadores persistentes para links, ações e restauração da rota. Permita ao usuário voltar para histórico e troca de run sem reiniciar a execução.
- Teste tema, atalhos, DPI, maximização, tamanho mínimo e operação offline do aplicativo desktop. Adapte a seleção de aceleração ao backend verificado. No macOS, memória unificada e VRAM dedicada têm leituras distintas. No Windows e Linux, associe telemetria ao identificador de GPU oferecido pelo runtime quando disponível.

## F07 · Matriz de aceitação

| Caso | Resultado a verificar |
| --- | --- |
| Entrada e rascunho | Abra por Projects, Dataset e navegação do projeto. Alterne modo guiado e bancada em diferentes etapas e conserve todos os valores. Use Voltar e acesso direto ao monitor. |
| Dataset e modelo | Classificação e detecção, versão existente, versão removida, ausência de rótulos, imagens inelegíveis, divisão inválida e compatibilidade de modelo. Compare o payload final ao resumo. |
| Dispositivos | Auto, CPU, uma CUDA, múltiplas CUDA, MPS quando disponível e sensor ausente. Troque o dispositivo durante a configuração. Uma GPU abaixo do limite mantém o run em espera. Um evento de hardware real pode liberar a execução quando todos os mínimos passam. |
| Fila | Duplo clique, resposta de envio perdida, run de outro projeto, posição ausente, cancelamento pendente e corrida entre início e cancelamento. As ações afetam somente o alvo confirmado. |
| Monitor | Abra run ativo diretamente, passe por épocas reais, recarregue, desconecte e reconecte. Teste eventos atrasados, store vazio, métricas zero, GPU indisponível e logs em rajada. |
| Encerramento | Stop solicitado, stop confirmado, falha, conclusão com e sem checkpoint e histórico legado. Compare com o manifesto. |
| Acessibilidade | Teclado, foco de diálogo, movimento reduzido, zoom, mensagens de validação e leitura de dados sem depender de cor. Verifique 1280, 1366 e 1920 px e janela estreita. |
| Regressões | Abra as telas Dashboard, Projects, Ingest, Labeling, Validation e Models. Confirme a navegação, filtros, versão, seleção, histórico e ações de exportação existentes. |

Use fixtures para falhas previsíveis, as APIs reais em workspace descartável para integração e o Electron empacotado para a validação nativa disponível. Registre resultados separando Linux, Windows e macOS, e quando aplicável Intel e Apple Silicon. Rode typecheck, lint, build do Desktop, Ruff e testes relevantes do Engine. Faça pelo menos um run curto em dados descartáveis no ambiente de teste e confira o trajeto configuração → fila → execução → artefatos. Identifique explicitamente quais sistemas e dispositivos ficaram sem teste físico.

## Entrega da implementação

- Entregue as duas apresentações da configuração e o monitor ligados aos dados reais, com decisões de integração descritas no plano.
- Anexe baseline, capturas do fluxo completo, comandos e resultados em `docs/training/validation.md` ou na pasta de evidências acordada. Registre divergências relevantes em relação ao protótipo.
- Informe riscos técnicos concretos, limitações verificadas, arquivos alterados e como reverter a implementação sem remover runs ou dados criados pelo usuário.
