# Revisão local de Ingest

A variação guiada está implementada na branch `feature/ingest-redesign`, criada em 10 de dezembro de 2026. A aplicação local foi reiniciada após verificar que a fila de treino estava ociosa. O Engine e o renderer respondem e a aba foi conferida com os projetos locais em modo de leitura. A variação lado a lado permanece como referência de design.

## Comportamento entregue

- **Images & videos** aceita seleção múltipla e arraste de imagens, vídeos e pastas. A fila permite revisar e remover itens antes de importar. O intervalo de quadros aparece quando há vídeo ou pasta. A aplicação registra os grupos confirmados e mantém os itens que precisam de nova tentativa quando o resultado permite identificá-los.
- **Labeled archive** separa escolher, inspecionar, revisar classes e importar. A inspeção conserva o formato verificado e a assinatura do arquivo. Uma falha causada por modificação do arquivo exige nova inspeção.
- **Online catalogs** separa a busca, o download e a revisão das classes. O painel de atividade preserva o acesso ao download ao trocar de fonte. A contagem do projeto se atualiza após confirmação do Engine.
- Os estados com contagem usam os eventos existentes ou o relatório real. Ingestão de mídia e download de catálogo apresentam fase e tempo quando o Engine não oferece um denominador. Na gravação, chegar ao total de imagens preparadas não significa que o Engine terminou de persistir.
- A aba continua usando Labeling, validação, resolução de duplicatas, compatibilidade e configuração de treino existentes. As sugestões de pré-anotação ainda passam pela revisão em Labeling.

O Electron ganhou o seletor combinado `openMedia` e a leitura de caminho para arquivos soltos a partir de `webUtils`. Os seletores anteriores permanecem disponíveis para o fallback. O endpoint de validação aceita `request_id` opcional e os eventos incluem o projeto e a solicitação, sem alterar o formato do relatório HTTP. Um Engine anterior continua respondendo ao POST e a interface usa a resposta para confirmar o resultado.

## Verificações executadas

| Verificação | Resultado |
| --- | --- |
| `npm run typecheck` e `git diff --check` | Passaram. |
| `npm run lint -w visionforge-desktop` | 1 erro preexistente em `ProjectTest/index.tsx:944` por variável `error` sem uso e 51 avisos listados no checkout. |
| `npm run lint:engine` | Passou. |
| `pytest -q engine/tests -m 'not slow' --disable-warnings` | 226 passaram e 2 foram excluídos pelo marcador. |
| `pytest -q tests --disable-warnings` | 63 passaram e 18 subtestes passaram. |
| `node scripts/verify-ingest.cjs` | Passou contra um Engine descartável. Exercitou lote misto com falha parcial, retentativa só do vídeo, andamento sem denominador, inspeção rotulada real, Esc no diálogo, mapeamento seletivo, download de catálogo simulado seguido de importação real, contagens, validação correlacionada e alternância Ingest/Labeling. |
| Build Linux com Vite e Electron Builder | Concluído em diretório temporário, com publicação desabilitada. Os avisos do empacotamento foram registrados no log local. |
| Pacote Electron Linux x64 | Confirmou arrastar e soltar imagem, vídeo, pasta e arquivo rotulado. Caminhos de teste incluíram espaço, acento e extensão em maiúsculas. O app também foi conferido no Chromium, com viewports de 768 a 1680 pixels CSS. |

A integração de catálogo usou um resultado e um download simulados com fixture. A inspeção, gravação e contagem foram executadas pelo Engine real isolado com um ZIP de teste. Ficam pendentes a verificação com contas reais dos provedores, leitor de tela, Engine em outra máquina e a validação nativa em Windows e macOS ARM64 e Intel.

## Revisão no aplicativo e evidências

1. Abra **Projects**, escolha um projeto de teste e abra **Dataset → Ingest**.
2. Escolha mídias de tipos diferentes e confira a fila antes de confirmar. Inclua um vídeo para verificar o controle de intervalo e a indicação de extração.
3. Escolha um ZIP ou NDJSON, inspecione e revise o mapeamento. Em **Online catalogs**, confira que o download fica aguardando essa mesma revisão.
4. Abra **Dataset validation**, **Pre-annotation** e **Labeling** para verificar o retorno aos fluxos existentes.

As capturas `01-ingest-guia.png` a `07-electron-arraste.png` e `09-progresso-extracao.png` registram a implementação em execução com fixtures. `08-ingest-local.png` é do renderer em execução com dados dos projetos locais, sem importação. As capturas ficam na pasta de evidências local. Use o caminho indicado na entrega.

A cópia anterior dos pontos compartilhados está no diretório registrado por `/tmp/visionforge-ingest-audit-path` nesta máquina. Se precisar reverter, compare os hunks de `ProjectDataset.tsx`, dos componentes compartilhados e do Electron com essa cópia. As alterações de validação no Engine são restritas ao novo identificador e à propagação nos eventos. O código gerado em `dist-electron` foi atualizado pela inicialização local. Preserve o trabalho de outras tarefas ao revisar.
