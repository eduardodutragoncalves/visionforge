# Prompt completo para Codex — Redesign da aba Labeling do VisionForge

## Objetivo e entrega

Reformule **Projects → projeto → Dataset → Labeling** seguindo o sistema visual já usado em Projects, Main Dashboard e Ingest. Facilite o trabalho repetitivo de rotulagem. A pessoa deve conseguir identificar o que falta, ver e selecionar com precisão o que está na imagem, revisar sugestões de modelo, confirmar a gravação e retomar dali depois.

Use os protótipos e as capturas como referência de composição. As fotos são amostras locais. As filas, anotações demonstrativas e estados dos protótipos servem para testar a interação. A versão de produção usa os dados e as operações do Engine.

Adote a **revisão focada** como padrão de detecção e a **fila de imagens** como padrão de classificação. Trate os dois arranjos como variações da mesma área de trabalho. Se ambos forem úteis para determinada tarefa, permita alternar a apresentação no mesmo projeto, preservando a imagem ativa e o trabalho em andamento. Mantenha a preferência de visualização por projeto e tarefa no mecanismo adotado pelo aplicativo. O seletor de projeto de exemplo e o controle de simulação de falha do protótipo são específicos da demonstração.

Implemente nos pontos de entrada reais da aplicação. Preserve **Ingest**, Projects, Training, Models e a tela de validação de modelos. Use uma branch local, verifique o status e os hooks do Git e preserve alterações anteriores. Entregue uma versão local para revisão. A publicação depende de uma autorização explícita posterior.

## P0 — Auditoria e baseline

1. Leia as instruções do repositório. Registre branch, HEAD, árvore de trabalho, sistema físico, versão do Electron e Engine e os comandos de teste disponíveis.
2. Capture a aba atual em detecção e classificação. Mapeie o fluxo de **Label** em Projects, acesso pela aba Dataset, entrada via **Review suggestions** e retorno para Ingest.
3. Trace os fluxos da seleção até a persistência. Identifique IDs, classes, caixas, revisão, sugestões, status de salvamento, filtros, paginação e atalhos. Diferencie contagem global, resultados filtrados e página carregada.
4. Registre fases, IDs, prioridades, evidências, regressões preexistentes e rollback em `docs/labeling/implementation-plan.md`. Use IDs como `LAB-F00-COM-01`, `LAB-F02-COM-01` e `LAB-F07-LNX-01`. Use TODO, IN_PROGRESS, IMPLEMENTED_UNVERIFIED, BLOCKED e DONE para registrar a execução.

| Área | Fontes a verificar no checkout |
| --- | --- |
| Tela, atalhos e fluxos de revisão | `apps/desktop/src/pages/ProjectDataset.tsx`. Localize `dataset-panel-labeling`, `isLabeledDetectionImage`, `handleSaveDetectionDone`, seleção de classes, navegação de imagens e atalhos. |
| Fila local de gravação | `readPendingSaves`, `writePendingSaves`, `flushPending`, aplicação otimista, desfazer e feedback de erro em ProjectDataset. |
| Preferências, seleção e miniaturas | `apps/desktop/src/store/datasetPreferences.ts`, `components/dataset/useThumbnailRange.ts`, `useThumbnailWindow.ts` e rotas de imagens e miniaturas. |
| Contratos e persistência | `engine/api/datasets.py`, `engine/services/dataset_service.py`, `dataset_autolabel_service.py` e `dataset_autolabel_detection_service.py`. |
| Design system | `apps/desktop/src/index.css`, `pages/projects.css`, `components/dataset/datasetIngest.css`, componentes, tema do shell e ícones Lucide existentes. |

## P1 — Estado e regras de conclusão

- **Detecção.** A imagem só entra em **Labeled** após gravação confirmada, com ao menos uma caixa válida e estado revisado conforme o contrato atual. Uma imagem sem caixas permanece fora de Labeled mesmo se um registro legado trouxer `detection_done`. Se a última caixa for removida, atualize o estado e a contagem seguindo as regras do Engine e da interface. Preserve a ação de marcar como pendente.
- **Classificação.** A imagem vai para **Labeled** quando possuir pelo menos um rótulo real gravado. Preserve a semântica atual de adicionar, remover e desfazer rótulos em uma imagem ou em lote. Diferencie edição otimista, fila pendente e confirmação da gravação.
- **Sugestões.** O filtro **With suggestions** é independente dos rótulos. Um resultado de pré-anotação só passa a ser anotação após a ação de aceitar ou salvar conforme o fluxo real. Sugestões sem classe de destino mostram a pendência e permitem mapeamento. Mostre confiança e modelo quando o serviço fornecer essas informações.
- **Contadores.** A fila exibe total visível e selecionado. O resumo usa totais do Engine apenas quando corresponderem à regra de conclusão da aba. Use uma indicação explícita de página ou lote quando só houver contagem parcial. `labeled_images` agregado pode representar presença de anotações e não o mesmo conjunto de revisadas. Compare o contrato antes de unificar números.
- **Retomada.** Preserve aba, filtros, imagem ativa e caixas em edição enquanto o usuário alterna a visualização. Vincule qualquer estado recuperável ao projeto, tarefa e imagem. Ao abrir outro projeto, recupere apenas preferências pertencentes a ele. Nunca aplique uma resposta atrasada em contexto diferente.

## P2 — Layout e navegação

### Revisão focada para detecção

Use a imagem como ponto central. Acima dela, ofereça seleção, desenho, ações de ajuste da imagem e navegação anterior/próxima. Exiba nome do arquivo e dimensões quando disponíveis. A faixa de miniaturas fornece contexto, posição no filtro e estado de revisão. Use uma marca textual ou com ícone e nome acessível para identificar a imagem rotulada, pendente ou com sugestões.

O painel de anotações fica ao lado da imagem quando houver espaço. Separe caixas reais ou em edição de sugestões. Ao selecionar uma linha, traga sua caixa para o topo do desenho e destaque contorno e rótulo. Use traço contínuo para caixas e tracejado para sugestões, com legenda. Preserve editabilidade, cores de classe, rótulos, alças e posição em imagens com proporções diferentes. Mantenha a seleção após ajustes de zoom, classe ou visibilidade. A área de imagem continua maior que os controles em janelas amplas.

Ofereça **Save & next**, **Skip**, **Mark pending** e revisão de sugestões de acordo com a situação. Mostre o que será salvo e quais sugestões ficaram sem classe. Se o usuário avançar sem caixa válida, a imagem continua pendente. Preserve o comportamento real do atalho S e a navegação do filtro. Quando a última imagem de uma fila for concluída, mostre um resumo da fila.

### Fila de imagens para classificação e revisão em lote

Use uma grade virtualizada ou paginada com miniaturas, estado, rótulos e sugestão quando disponível. Distinga imagem aberta de imagens selecionadas. Ofereça **Select visible** e **Clear selection** com escopo explícito e sem aplicar alterações automaticamente. Preserve seleção em intervalo e as interações já suportadas pela grade.

Mantenha os filtros existentes para rotuladas, pendentes, classes e origem original ou aumentada. Permita revisar sugestões de classificação e aplicar classes à imagem ativa ou a todas as selecionadas como operação explícita. Mostre o total selecionado junto à ação em lote. Preserve desfazer, prévia e ações de sugestão existentes, incluindo rejeição e limpeza. Disponibilize **Data Augmentation** quando o projeto oferecer esse recurso e conserve seus parâmetros e feedback.

### Elementos comuns

- Use o mesmo shell, navegação de projeto e barra Dataset/Ingest/Labeling. Reutilize tokens `--workspace-*`, a tipografia e Lucide da aplicação. Use inglês na interface e formatação de números pelo locale.
- Priorize a área de trabalho. Empilhe ou faça o painel lateral refluír em janelas estreitas. Preserve acesso simultâneo às ações da imagem ativa e à navegação. Use rolagem horizontal só onde fizer sentido, como uma faixa de miniaturas.
- Concentre criação, alteração de cor, seleção e gerenciamento de classes em áreas com intenção clara. Preserve a semântica e a confirmação de ações que mudam dados de todo o projeto. Use uma ação visível para navegar de volta ao Ingest quando a fila estiver vazia.
- Preserve atalhos existentes, incluindo números para classe, setas no contexto de navegação, Esc em prévias, S na revisão e Ctrl/Cmd+Z em classificação. Não intercepte texto, selects, diálogos ou outras rotas. Mantenha descrição e foco coerentes com a ação disponível.

## P3 — Editor, mapeamento e segurança das operações

- Reutilize a lógica de coordenadas normalizadas, hit test, resize, desenho, correção de classe e Canvas do editor. Extraia componentes ou interoperabilidade apenas para melhorar legibilidade e isolamento. Garanta a transformação inversa de imagem, zoom, letterboxing e DPI. Valide a correspondência entre caixa, linha e alvo após filtro, remoção ou alteração de classe.
- Exponha aceitar ou rejeitar uma sugestão individual. Ao aplicar uma sugestão mapeada, use o contrato atual e preserve versão ou timestamp esperado. Ao aceitar várias, mantenha falhas por item ou grupo e os resultados confirmados. Uma sugestão não mapeada fica pendente com ação para selecionar destino. Uma origem diferente do modelo não autoriza excluir caixas manuais.
- Preserve operações de rótulos e caixas por imagem, classificação em lote e revisão combinada no Engine. Reaproveite fila, serialização e reenvio após reconexão. Não reenvie alterações reconhecidas por confirmação anterior. Preserve a imagem ativa e o rascunho em erro recuperável. Use o ID da imagem e a versão disponível em respostas concorrentes.
- Mantenha confirmações existentes para excluir imagens ou alterar classes em todo o dataset. Mostre escopo e quantidade. Confirme ações destrutivas só nos fluxos que já as suportam. Quando a revisão ou a sugestão exigir um modelo do projeto, use as opções e as restrições existentes.

## P4 — Feedback e animações

| Etapa | Feedback e comportamento |
| --- | --- |
| Abrindo fila e miniaturas | Skeleton com proporção final durante carregamento. Separe vazio, filtro sem resultados, mídia inacessível e falha do Engine. Use Retry com estado recuperável. |
| Navegando entre imagens | Troca discreta de opacidade, de 100 a 160 ms, se houver benefício. Mantenha o mesmo tamanho de canvas e preserve a posição da faixa. |
| Selecionando caixa ou classe | Contorno, nome acessível e contraste. A caixa selecionada sobe no desenho sem deslocamento geométrico. |
| Arrastando ou redimensionando | Atualização imediata com ponteiro capturado. Garanta cancelamento seguro e limite a geometria aos pixels da imagem. Evite transições que atrasem o feedback do gesto. |
| Revisando sugestões | Alteração discreta no destaque. Mostre classe e destino, estado aceito ou rejeitado e motivo de um botão temporariamente indisponível. |
| Salvando | Texto de salvamento ou pendência sincronizada com a fila. Anuncie mudanças de fase por `aria-live` sem repetir a cada quadro. Mude a contagem de Labeled somente conforme o contrato real. |
| Falha, conflito ou Engine desconectado | Preserve seleção e alterações pendentes. Explique o que foi salvo, o que ainda precisa de reenvio e como retomar. Não exiba confirmação antes do retorno do Engine. |
| Conclusão | Check, texto, contagem atualizada e avanço previsível. Desfazer mantém feedback visível sobre as imagens afetadas. |

Respeite `prefers-reduced-motion`. Garanta que listas de anotações e classes sejam operáveis por teclado e ofereçam alternativa ao desenho por ponteiro conforme o fluxo já existente de edição. Use foco visível, rótulos de botões com ícone, status claros, contraste e leitura em alto zoom. Ao fechar diálogo, devolva o foco ao controle de origem.

## P5 — Integração e desempenho

- Reutilize miniaturas carregadas sob demanda e as janelas de renderização existentes. Evite carregar os arquivos originais de toda a grade. Ao trocar rapidamente de imagem, cancele ou ignore a resposta anterior. Preserve o indicador de disponibilidade da imagem ativa.
- Limite renderização ao necessário ao movimentar uma caixa. Evite que um evento de progresso ou status do Engine refaça as miniaturas e o Canvas a cada atualização. Teste arquivos grandes, datasets paginados e lotes grandes de seleção.
- Gere os filtros e ações com as capacidades reais de detecção ou classificação. Mantenha as rotas e o desenho da aba comuns aos sistemas. Adapte apenas os elementos dependentes de DPI, teclado, caminho, permissões ou integração do Electron.

## P6 — Testes de aceite

| Caso | Resultado esperado |
| --- | --- |
| Detecção, revisão e caixa ativa | Criar caixa, selecionar no painel, destacar à frente, corrigir classe, redimensionar e remover. Validar coordenadas com imagem vertical, horizontal, em zoom e com DPI elevado. |
| Detecção sem caixa | Skip mantém pendente. Uma imagem legada com `detection_done` e zero caixas fica fora de Labeled. Remover a última caixa remove a indicação de conclusão. |
| Sugestões | Aceitação unitária, mapeamento ausente, rejeição, duas sugestões sobrepostas, resposta obsoleta e erro parcial. Salvar e avançar só aumenta a contagem depois que houver anotação e revisão confirmadas. |
| Classificação | Selecionar uma imagem e um lote, aplicar classe, desfazer, filtrar por rótulo ou origem e revisar sugestões. Confirmar que uma imagem sem rótulo salvo continua pendente. |
| Persistência | Troca rápida de imagem ou projeto, perda de conexão, resposta fora de ordem, fila de gravação pendente, nova tentativa e retorno à aba. Preservar rascunho verificável e impedir gravação no alvo errado. |
| Navegação e acessibilidade | Atalhos sem conflito com inputs. Uso de teclado, foco após modal, movimento reduzido, contraste, nomes longos e ausência de rolagem horizontal da página. |
| Regressão | Abrir via Projects e Ingest. Revisar sugestões de modelos treinados no projeto. Continuar a rotulagem e abrir configuração de treino com os dados corretos. |

Use workspace descartável para operações mutáveis. Separe fixtures, serviços reais, testes de contrato e validação nativa. Teste Linux no Electron e as larguras 1280, 1366 e 1920, além de janela estreita e zoom. Quando disponível, valide Windows com escalas do sistema e macOS em Apple Silicon e Intel com Cmd, Retina, janela e permissões. Registre as plataformas indisponíveis como pendentes.

Execute `npm run typecheck`, lint direcionado e geral, `npm run lint:engine`, testes do Engine e a integração local. Faça build para Linux conforme os scripts e sem publicação. Registre falhas de baseline, resultados e evidências sem armazenar dados de projetos reais no Git.

## P7 — Revisão local

Entregue o código, o plano por fase, os resultados de testes e as capturas da implementação real em detecção e classificação. Inclua imagens de seleção, sugestão pendente, falha de gravação, conclusão e um viewport reduzido. Documente branch, comandos, principais decisões, riscos, reversão por hunk e pendências por ambiente. Peça a validação final do responsável antes de qualquer publicação.

## Material visual de referência

| Arquivo | Cenário |
| --- | --- |
| `00-atual-deteccao.png` e `00-atual-classificacao.png` | Tela atual capturada no aplicativo local. |
| `01-revisao-focada-deteccao.png` | Editor, anotação em destaque, fila e classes. |
| `02-sugestao-sem-classe.png` e `03-falha-ao-salvar.png` | Mapeamento de sugestão e falha com trabalho preservado. |
| `04-fila-deteccao.png` | Alternativa centrada na fila para detecção. |
| `05-fila-classificacao.png` e `06-classificacao-lote-concluido.png` | Seleção múltipla e resultado da aplicação de rótulos. |
| `07-fila-classificacao-1280.png` e `08-revisao-focada-1280.png` | Arranjos em uma janela menor. |
