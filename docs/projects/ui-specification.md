# Especificação da tela Projects

Projects usa o shell, a navegação e o tema escuro do Main Dashboard. As duas páginas compartilham os tokens de painel, borda, texto secundário e cores de destaque em `index.css`. A página usa a tipografia e os ícones Lucide que já integram o desktop.

## Layout e controles

- O cabeçalho apresenta **New Project** e **Refresh**. Os indicadores mostram a contagem total e a distribuição por tipo. Clicar num indicador alterna o filtro correspondente. Os totais e o gráfico representam todo o workspace.
- Busca por nome ou descrição, tipo e estado de rotulagem são combinados. A busca ignora maiúsculas e acentos. Use **Ctrl+K** no Linux e no Windows ou **Cmd+K** no macOS. A sessão mantém a busca ao alternar entre **Grid** e **List**. Somente a visualização e a ordenação são gravadas na preferência local.
- A ordenação aceita última atualização, nome, cobertura, total de imagens e imagens pendentes. Valores indisponíveis ficam no fim nas duas direções. A página monta até 24 resultados por vez.
- Os cards destacam a capa, o tipo, a cobertura e as ações. A tabela apresenta os mesmos dados numa região com rolagem horizontal própria. O painel lateral passa para baixo quando a largura da janela é inferior a 1.421 pixels CSS. A grade passa para uma coluna a 760 pixels CSS.
- Os títulos e descrições usam o texto cadastrado e podem quebrar em várias linhas. As capas vêm do endpoint de miniaturas do Engine. A grade solicita a variante de 512 pixels e a tabela, 128 pixels. Capas ausentes ou com erro usam um ícone neutro.

## Dados e navegação

| Informação | Origem e regra |
| --- | --- |
| Projetos, classes, imagens, runs, descrição e datas | Resposta agregada de `GET /projects`. Runs são registros de execução, inclusive os que ainda estão em andamento ou terminaram com falha. Updated usa a data de atualização do projeto fornecida pelo Engine. |
| Cobertura e pendências | Imagens rotuladas divididas pelo total e total menos rotuladas. Na detecção, o Engine conta imagens distintas com pelo menos um bounding box. Na classificação, usa imagens distintas com rótulos. Uma imagem de fundo sem box fica fora da cobertura pela regra vigente. |
| Estados de rotulagem | Dataset vazio tem **No images**. Dado ausente ou incoerente tem **Unavailable**. Dado incoerente também recebe um aviso junto à cobertura. O valor exibido fica abaixo de 100% enquanto houver pendências. |
| Treino em execução | Run ativo confirmado por `GET /training/queue`. A marca de treino é independente de **Labeling complete**. A validação de compatibilidade e a seleção do dispositivo continuam na configuração de treino. |
| Atividade recente | As quatro datas mais recentes entre criação de projeto e criação do último run de cada projeto. A lista aparece quando há pelo menos uma data válida. |
| Atalhos | **Open Project** abre o dataset. **Label** e **Manage Labels** o abrem na aba Labeling. **Import Dataset** abre Ingest. **Train** e **Start Training** abrem a configuração. **Results** abre Models. Os atalhos laterais exigem seleção explícita de um projeto. |
| Menu | **Copy project ID** copia o ID. **Delete project** usa a confirmação nativa, o progresso já emitido pelo Engine e uma consulta de confirmação quando o WebSocket não estiver disponível. O Engine mantém a decisão sobre permissões e sobre treinos na fila. |

A camada de dados lê a lista e a fila em paralelo e reaproveita a conexão global do Engine. Atualiza ao abrir a tela, ao retornar o foco, ao reconectar, após operações e a cada 30 segundos com a tela visível. Uma atualização em andamento não abre consultas duplicadas. Criação e exclusão invalidam respostas anteriores. Falhas exibem **Retry** e mantêm a última lista que a página conseguiu carregar.

A implementação usa o frontend compartilhado. As rotas e contratos do Engine são os mesmos. Os cálculos reutilizados pelo Dashboard ficam em `src/lib/projects.ts`. A composição fica em `pages/Projects.tsx`, as visualizações em `components/ui/ProjectCard.tsx` e os atalhos, menu e diálogos em `components/projects/`.
