# Prompt completo para Codex — Redesign da aba Ingest do VisionForge

## Objetivo e escopo

Implemente o redesign de **Projects → projeto → Dataset → Ingest**. Use o mesmo shell, tema, componentes e tokens de Projects e Main Dashboard. A pessoa deve identificar a fonte dos dados, revisar o que vai entrar no projeto, acompanhar cada etapa e saber quando o Engine realmente concluiu a operação.

Use as telas anexadas como referência de composição. A **variação guiada** é a base recomendada. Ela mostra uma fonte por vez, com passos próprios e um painel de atividade. A **variação lado a lado** é uma alternativa para quem alterna frequentemente entre mídia local e catálogos. Adote essa segunda composição na aplicação se ela for escolhida na revisão. Os dados e os controles demonstrativos das imagens pertencem ao protótipo. As telas de produção usam dados e ações do Engine.

Implemente no aplicativo existente. Preserve Labeling, Models, Train, as rotas e as preferências de aba por projeto. Mantenha a entrega local em uma branch dedicada, preservando o trabalho anterior. Verifique o estado do Git e os hooks antes de criar commits. A publicação depende de uma autorização explícita posterior.

## P0 — Auditoria e plano de execução

1. Leia as instruções do repositório. Registre branch, HEAD, árvore de trabalho, versões do Electron e Engine, sistema disponível, comandos e baseline do lint e dos testes.
2. Capture a tela Ingest atual em uma janela ampla e uma estreita. Siga uma importação local e um dataset online até a persistência. Mapeie seletores nativos, preferências, permissões, eventos, validação, pré-anotação e compatibilidade de treino.
3. Registre plano, riscos, testes, critérios, evidências e rollback em `docs/ingest/implementation-plan.md`. Divida por fase e plataforma, com IDs como `ING-F00-COM-01`, `ING-F02-COM-01` e `ING-F06-LNX-01`. Acompanhe estados TODO, IN_PROGRESS, IMPLEMENTED_UNVERIFIED, BLOCKED e DONE. Revise o diff e execute os testes pertinentes ao concluir cada fase.

| Parte | Código a verificar no checkout |
| --- | --- |
| Rota, ações e preferências | `apps/desktop/src/pages/ProjectDataset.tsx`, `store/datasetPreferences.ts`, rota `/projects/:projectId/dataset` e atalho **Import Dataset** em `components/projects/`. |
| Seleção local de mídia | `apps/desktop/electron/main.ts`, `preload.ts` e tipagem de `window.ipcRenderer`. Hoje há seletores para imagens, pasta, vídeos e arquivo rotulado. |
| Catálogos, mapeamento e credenciais | `components/dataset/LabeledDatasetImport.tsx`, `ClassMappingDialog.tsx`, `types/datasetCatalog.ts` e `electron/datasetCatalog.ts`. |
| Engine | `engine/api/datasets.py`, `engine/services/dataset_service.py`, `dataset_labeled_import_service.py`, `dataset_detection_formats.py` e testes de importação e API. |
| Design system | `apps/desktop/src/index.css`, `pages/projects.css`, `pages/dashboard.css`, componentes de UI, shell e ícones Lucide. |

## P1 — Layout, linguagem e hierarquia

- Use o título **Ingest**, uma orientação breve e as abas **Ingest** e **Labeling** existentes. Mantenha o contexto do projeto e os controles nativos da janela. Use inglês na interface, conforme o aplicativo, e formatação local para números, datas e tamanhos.
- Apresente **Images**, **Labeled images** e **Imported sources** quando existirem contagens globais confiáveis. Considere as imagens extraídas de vídeo no total sem dupla contagem. Preserve a semântica do Engine. Se o escopo for uma página de imagens, indique o escopo ou use o agregado existente.
- No bloco **Add to project**, ofereça **Images & videos** para mídia sem anotações, **Labeled archive** para arquivo local com anotações e **Online catalogs** para datasets de provedores. Preserve seleção local, pesquisas e downloads ao alternar fontes dentro do mesmo projeto. Reapresente a ação que faz sentido para a etapa atual.
- Em desktop amplo, mantenha **Import activity** e **Imported sources** à direita. Em janela média ou estreita, mova os painéis para baixo e mantenha o status por operação junto à ação correspondente. Faça botões, filtros e nomes longos quebrarem linha. Use rolagem horizontal apenas dentro de regiões específicas quando necessária.
- Ofereça **Dataset validation**, **Training compatibility** e **Pre-annotation** como ferramentas secundárias. Prefira componentes existentes para botões, seleção, diálogos e status. Use os tokens `--workspace-*`, ícones com rótulo, contornos discretos e contraste de foco. Use azul para ação e progresso, verde para conclusão confirmada, âmbar para pendência e vermelho para erro.

## P2 — Importar imagens, vídeos e pastas da máquina

1. **Select files.** Ofereça arrastar e soltar com seleção múltipla e um caminho equivalente por teclado e seletor nativo. Se a seleção combinada ainda exigir mudanças de IPC, mantenha botões separados para mídia e pasta até o caminho unificado estar validado. Encaminhe ZIP ou NDJSON ao fluxo de arquivo rotulado com uma orientação clara. A extensão serve para triagem visual e o Engine confirma o conteúdo.
2. **Review batch.** Mostre nome, tipo e quantidade por grupo. Permita remover itens antes de gravar. Aceite imagens e vídeos no mesmo lote. Informe itens rejeitados sem descartá-los silenciosamente. Mostre o intervalo de extração apenas quando houver vídeo ou pasta que possa conter vídeo. Valide um inteiro positivo e explique que o valor é em quadros.
3. **Import media.** Use confirmação explícita. Reutilize `POST /dataset/ingest/files`, `/directories` e `/videos` no projeto. Preserve resultados bem-sucedidos de cada grupo se parte do lote falhar. Trate duplo clique, reenvio e mudança de contexto. Ao repetir uma operação, envie apenas os itens que ainda precisam ser processados quando isso for determinável.
4. **Resultado.** Use a resposta real para mostrar imagens adicionadas, frames extraídos, fontes e itens ignorados, com os avisos por arquivo ou grupo. Atualize os agregados depois do resultado confirmado. Em caso de zero imagens, mostre o motivo que o serviço retornou e preserve a opção de corrigir o lote.

Obtenha os caminhos pelo IPC ou pelo mecanismo documentado e disponível no Electron do projeto, como `webUtils.getPathForFile` no preload quando aplicável. Valide espaços, Unicode, pastas e extensões em maiúsculas. Caminhos locais da interface precisam ser acessíveis também pelo Engine que efetua a leitura. Em caso de Engine remoto, distinga as duas máquinas e informe as opções disponíveis no produto para essa configuração. Trate o fechamento de um seletor como cancelamento da seleção.

## P3 — Arquivo rotulado local e catálogos online

### Arquivo da máquina

- Separe **Choose archive**, **Inspect archive**, **Review classes** e **Import dataset**. O seletor atual normalmente recebe ZIP ou Ultralytics NDJSON. Use os formatos verificados pelo parser para a tarefa. Em detecção, preserve YOLO, COCO JSON e Pascal VOC XML quando forem aceitos na estrutura do arquivo. Em classificação, preserve ZIP organizado por classe e NDJSON conforme a capacidade existente.
- Após `POST /dataset/labeled-import/preview`, exiba nome, formato confirmado, contagens e classes retornadas. Use o `path` e a `signature` dessa inspeção na confirmação. Se o arquivo mudar, peça uma nova inspeção. Indique falha recuperável, seleção vazia, arquivo inacessível, formato incompatível e pacote sem imagens anotadas.
- No mapeamento, mostre classe de origem, quantidade disponível e destino. Permita selecionar, desmarcar, renomear e mapear mais de uma origem para o mesmo destino. Exija ao menos uma classe válida. Informe que entram imagens com anotações das classes selecionadas. Imagens únicas não podem ser calculadas somando contagens por classe.
- Grave somente após confirmar **Import dataset**. Preserve a regra para a área de rotuladas. Uma imagem precisa ter pelo menos um rótulo real e satisfazer a condição de revisão do tipo de tarefa quando aplicável. Sugestões pendentes não contam como rótulos. Exiba contagens confirmadas e duplicatas ignoradas.

### Catálogos

- Separe provedor, assunto e classes desejadas. Reutilize Kaggle, Ultralytics e Roboflow através da integração e das credenciais existentes. Mantenha paginação e deduplicação. Separe metadados verificados de indicações parciais do catálogo. Se a lista de classes for incompleta, mostre isso junto ao resultado.
- Só apresente tamanho, quantidade de imagens, licença e classes quando a fonte informar. **Format hint** e **Verified format** são estados distintos. Destaque incompatibilidade quando identificada, por exemplo em um dataset somente tabular. Quando faltar token ou acesso, mantenha a pesquisa recuperável e indique Settings de forma contextual. Trate a credencial na camada atual.
- Na ação **Download & inspect**, mostre download e inspeção como etapas ainda anteriores à importação. Após a inspeção, mostre **Downloaded · review required** com **Review classes**. Baixar sozinho não adiciona imagens nem altera os totais do projeto. Mantenha os downloads ao trocar provedor ou pesquisa dentro do projeto. Só marque **Imported** após a resposta da gravação.
- Reutilize as rotas por projeto `POST /dataset/labeled-import/search`, `/download`, `/preview` e `POST /dataset/labeled-import`. Preserve o escopo de catálogo, versão, task e projeto. Trate falhas de rede, limite de provedor, metadados ausentes, duplicatas e erros de inspeção de forma acionável.

## P4 — Progresso, estados e microinterações

Use um modelo comum de apresentação do status, mantendo a fonte real de cada ação. Considere projeto, ID da operação, fonte, fase, início, último evento, unidades, resultado e possibilidade de nova tentativa. Use IDs para descartar respostas e eventos obsoletos ao mudar de projeto. Nunca exiba percentual baseado em relógio. Tempo decorrido é um dado independente.

| Etapa | Estado e conteúdo | Movimento |
| --- | --- | --- |
| Abertura | Carregando, vazio, indisponível e dados anteriores com aviso são estados distintos. Use Retry quando fizer sentido. | Skeleton breve com as proporções finais. Versão estática em movimento reduzido. |
| Fonte e arraste | Reforce a origem selecionada, destaque a área de soltura e indique tipos aceitos. | Mudança de borda e fundo em 120–170 ms. Preserve espaço e foco. |
| Revisão do lote | Itens e avisos por arquivo. Mostre intervalo de quadros apenas quando aplicável. | Entrada discreta do resumo. Remover ou adicionar não deve deslocar o foco para o topo. |
| Pesquisa ou inspeção | Indique provedor ou arquivo e o que está sendo lido. Mantenha estado e pesquisa para recuperação. | Carregamento localizado e transição rápida de conteúdo. |
| Download e extração | Nome da fonte, fase, tempo e dados reais de bytes ou frames quando houver denominador. | Barra indeterminada quando não houver total. Em movimento reduzido mantenha o texto e a barra estática. |
| Mapeamento | Diálogo com foco contido e indicação do número de classes escolhidas. Esc respeita o estado de gravação. | Entrada por opacidade em 140–180 ms. Retorne foco à origem quando o diálogo fechar. |
| Importação rotulada | Use eventos correlacionados por `project_id` e `request_id` em `vf-labeled-import-progress`. `processed`, `total` e `source_total` têm significados distintos. | Transição da barra de até 180 ms. Mostrar itens preparados no estágio de salvamento sem declarar conclusão antes da resposta do Engine. |
| Resultado ou queda de conexão | Mostre sucesso, parcial, zero, duplicado, erro ou estado desconhecido. Preserve a última informação verificada quando o sinal parar. | Confirmação estática com texto e ícone. Sem avanço simulado ou alerta repetido a cada frame. |

Os endpoints atuais de mídia e catálogo podem não emitir contagem contínua. Use progresso indeterminado nesses casos. Se for necessário ampliar o Engine, adicione evento monotônico por fase com unidade e identificador e preserve chamadas existentes. Para cancelamento, exiba apenas ações que o Engine consegue confirmar. Interromper a espera HTTP no renderer não é confirmação de que o Engine parou de escrever.

Use `aria-live` para mudanças relevantes de etapa e resultados. Dê nome às barras e exponha valor e unidade quando conhecidos. Todo fluxo precisa funcionar com teclado. Respeite `prefers-reduced-motion` e mantenha contraste legível em controles, foco e avisos.

## P5 — Preservar validação, compatibilidade e pré-anotação

- Preserve **Validate dataset**, eventos de scan e validação e relatório com válidos, corrompidos e grupos duplicados. Preserve confirmação e regras existentes de resolução de duplicatas e proteção de rótulos. Mantenha **Training compatibility** disponível com os diagnósticos do Engine. Abrir a aba ou validar arquivos não pode iniciar exclusão.
- Em pré-anotação, mostre tarefa, escopo elegível, modelo, confiança e classes quando aplicáveis. Preserve escolha de modelos treinados no próprio projeto, YOLO COCO, Football e modelos de classificação compatíveis. Mantenha estados distintos para download de modelo, geração e revisão das sugestões. Ao revisar, leve à aba Labeling do mesmo projeto. Nenhum download de modelo, treino ou aplicação de sugestão deve ser consequência automática da abertura de Ingest.
- Extraia componentes de apresentação e, quando necessário, hooks com responsabilidades claras. Reutilize as regras, os contratos e o estado já existentes. Se modificar `ClassMappingDialog` ou outro compartilhado, verifique os consumidores externos à aba.

## P6 — Integração, regressão e critérios de aceite

| Caso | Resultado verificável |
| --- | --- |
| Mídia local | Seleção múltipla, lote misto, pasta com imagens e vídeos, cancelamento, ajuste de frames e falha parcial. Uma tentativa repetida preserva trabalho confirmado. |
| Arquivo rotulado | YOLO ZIP, COCO e VOC e formatos de classificação/NDJSON conforme suporte. Testar inválido, trocado após inspeção, repetido e seleção de um subconjunto de classes. Confirmar persistência e cobertura. |
| Catálogo | Busca paginada, ausência de token, zero resultados, metadados parciais e troca de provedor. Download e inspeção deixam os totais iguais. A importação confirmada atualiza as contagens. |
| Conexão e concorrência | Troca de projeto, evento atrasado, refresh concorrente, perda de conexão e erro após preparação. Status e operações isolados por projeto. |
| Regressão | Entradas por Projects e atalho **Import Dataset**, navegação Labeling, configuração de treino, modelos do projeto na pré-anotação, compatibilidade e relatório de validação. |
| Acessibilidade e visual | Teclado, foco do diálogo, barra com ou sem denominador, leitor de tela, movimento reduzido, nomes longos, quebra de layout e escalas. |

No Linux, execute `npm run typecheck`, `npm run lint -w visionforge-desktop`, `npm run lint:engine` e `pytest engine/tests` com o ambiente do projeto. Rode o Electron com `npm run dev` e faça um build Linux local com `vite build` e `electron-builder --linux dir --publish never`, seguindo a configuração de build do checkout. Registre também o resultado do lint direcionado aos arquivos alterados. Avalie 1280 × 720, 1366 × 768, 1920 × 1080 e uma janela ampla. Verifique 125%, 150% e 200% quando possível e identifique escala física, zoom do renderer ou simulação. Teste caminhos com espaços e acentos, pastas aninhadas, extensões maiúsculas e permissões. Use workspaces descartáveis para operações mutáveis. Separe verificação de Engine local, outro host e cenário sem IPC.

No Windows, verifique seletores nativos, letra de unidade, Unicode, permissões, DPI e tipos aceitos. No macOS, verifique Apple Silicon e Intel quando disponíveis, permissões, seletor de vídeos, Retina e volumes sensíveis a maiúsculas. Declare como pendentes as verificações nativas sem ambiente. Diferencie ao relatar testes automatizados, fixtures, integração com serviço real, builds e inspeções físicas.

## P7 — Entrega local

Entregue o código com a tela executável e capturas em estados inicial, progresso, erro, mapeamento e conclusão. Indique branch, mudanças de contrato, comandos testados, resultados, testes preexistentes com erro e pendências por plataforma. Documente execução e rollback reversível por arquivo ou hunk, preservando trabalho de outras tarefas. Peça a validação final do responsável antes de qualquer publicação.

## Referências visuais anexadas

- `00-ingest-atual.png` mostra a aba em execução antes do redesign.
- `01-guiada-midias.png` a `04-guiada-arquivo-rotulado.png` mostram a seleção de fonte, lote, extração e arquivo rotulado local.
- `05-lado-a-lado-catalogos.png` a `07-lado-a-lado-baixado.png` mostram a segunda composição e os estados de catálogo.
- `08-mapeamento-de-classes.png` a `10-importacao-confirmada.png` mostram a confirmação de classes, a gravação e o efeito nos totais.
- `11-lado-a-lado-1280.png` mostra o layout alternativo em uma janela menor.
