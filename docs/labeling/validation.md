# Revisão local de Labeling

A implementação está na branch `feature/labeling-redesign`. A aba foi conferida no aplicativo local com dados reais somente para leitura. A aplicação de rótulos nos testes usou um Engine e um workspace descartáveis.

## Fluxos entregues

- **Detecção.** O padrão é Focused review com editor, inspetor e faixa de miniaturas. Image queue oferece a fila lateral virtualizada. Alternar entre elas mantém a imagem, os filtros e a edição. A escolha de layout é salva por projeto.
- **Editor.** O inspetor distingue caixas em revisão e sugestões de modelo. Selecionar uma linha destaca a caixa e o rótulo na camada da frente. Foram preservados os fluxos de desenho, edição, remoção, revisão e ações de sugestão. Ajuste de zoom e Fit usam a geometria real da imagem.
- **Classificação.** A fila oferece prévia, contagem de resultados, seleção do conjunto filtrado, atribuição de classe e desfazer. Ações em lote usam apenas a seleção vigente. Sugestões, filtros por classe e origem, prévia ampliada e aumento de dados continuam acessíveis.
- **Salvamento.** As edições locais continuam disponíveis durante o salvamento. A confirmação do Engine controla a entrada em Labeled. Detecção exige uma caixa e a revisão. Classificação exige ao menos um rótulo. Remover a última caixa retira a imagem da área de rotuladas. Uma falha de rede deixa a mudança na fila para repetir. Uma rejeição definitiva restaura o último estado confirmado conhecido.
- **Progresso.** Os totais representam as imagens carregadas ou indicam explicitamente o escopo da página. Selecionar todos os resultados usa o filtro corrente. O progresso de revisão fica separado dos avisos da fila de salvamento.

## Verificações executadas

| Verificação | Resultado |
| --- | --- |
| `npm run typecheck` e `git diff --check` | Passaram. |
| `npm run lint -w visionforge-desktop` | Mesmo total do baseline. O erro preexistente em `ProjectTest/index.tsx:944` por variável não utilizada permanece. O lint reportou 51 avisos. |
| `npm run lint:engine` | Passou. |
| `pytest -q engine/tests -m 'not slow' --disable-warnings` | 226 passaram e 2 foram excluídos pelo marcador. |
| `pytest -q tests --disable-warnings` | 63 passaram e 18 subtestes passaram. |
| `node scripts/verify-labeling.cjs` | Passou contra Engine isolado. Verificou Skip sem anotação, desenho, destaque na frente, zoom, alternância de layout, revisão persistida, remoção da última caixa, filtros, classificação com gravação retida, rejeição definitiva, retentativa, desfazer e cinco larguras de janela. |
| Build Vite e Electron Builder Linux x64 | Concluído em diretório temporário com publicação desabilitada. Os avisos de bundle e empacotamento ficaram nos logs locais. |
| Execução do pacote Electron | Conferência no Linux x64 dos dois tipos de projeto, imagem e caixa real em leitura, atalhos e escalas lógicas de 100% a 200%. |

A validação nativa em Windows, macOS Apple Silicon e macOS Intel continua pendente. Os testes desta entrega exercitaram a interface e a persistência de anotações. O funcionamento dos modelos de pré-anotação usa suas validações existentes.

## Revisão no aplicativo

1. Entre em **Projects → projeto → Dataset → Labeling**.
2. Em detecção, selecione o nome de uma caixa no inspetor e observe seu destaque. Alterne Focused review e Image queue. Faça uma revisão em projeto de teste com e sem caixa.
3. Em classificação, selecione algumas imagens e atribua uma classe. Confira o contador de salvamento e teste **Undo last assignment**.
4. Abra **Ingest** pela aba e volte para Labeling. Reduza a janela e confira os controles de navegação, foco e filtros.

`01-deteccao-editor.png` a `05-classificacao-selecao.png` foram capturadas com fixtures no navegador. `06-deteccao-aplicativo.png` e `07-classificacao-aplicativo.png` são da interface com dados locais reais. Os arquivos ficam na pasta de evidências indicada na entrega.

O baseline dos arquivos compartilhados está no diretório indicado por `/tmp/visionforge-labeling-audit-path` nesta máquina. Para rollback, compare os hunks de ProjectDataset, preferências e virtualização com essas cópias. Retire somente os novos arquivos do redesign e suas referências quando necessário. Os contratos e dados do Engine continuam compatíveis.
