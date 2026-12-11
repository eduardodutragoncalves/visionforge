# Validação da tela Projects

Revisão local em 10 de dezembro de 2026. A implementação está na branch local `feature/projects-redesign`, criada a partir de `3b54479`. O checkout já continha trabalho em Dashboard, dataset, validação de modelos e deploy. As mudanças desta entrega estão no diretório de trabalho, sem commits. O watcher de sincronização estava parado durante a entrega. A próxima etapa é a aprovação explícita do responsável.

## Resultados

| Comando ou execução | Resultado |
| --- | --- |
| `npm run typecheck` | Passou. |
| `node --experimental-strip-types --test scripts/test-projects.mjs` | 5 testes passaram. |
| `npm run lint -w visionforge-desktop` | 1 erro preexistente em `src/pages/ProjectTest/index.tsx:944` por variável `error` sem uso. Avisos passaram de 53 para 51. A checagem direcionada de Projects, dos componentes Dashboard tocados e do contrato e hook novos passou. |
| `npm run lint:engine`, com Ruff no ambiente de teste | Passou. |
| `pytest -q engine/tests -m 'not slow' --disable-warnings` | 218 passaram e 2 foram excluídos pelo marcador, com 117 avisos. Mesmo resultado que o baseline. |
| `pytest -q tests --disable-warnings` | 63 passaram e 18 subtestes passaram, com 1 aviso. |
| `node scripts/verify-projects.cjs` | Passou no Chromium Linux com dados reais somente para leitura, fixtures de interface e Engine descartável. A integração também passou com o Engine de teste configurado sem CUDA e sem MPS. |
| `vite build` e `electron-builder --linux dir --publish never` | Builds locais concluídos em uma cópia temporária. Houve avisos de tamanho de bundle, opções do Rollup e resolução de dependências pelo empacotador. O pacote x64 abriu no Electron e carregou projetos e capas pelo Engine local. |
| `node scripts/verify-dashboard.cjs` | Passou com dados reais do Engine Linux e fixtures dos perfis Windows, macOS e CPU-only. |
| `git diff --check` | Passou. |

Os testes puros cobrem contagens, casos vazios ou incoerentes, arredondamento, classificação de tipo, ordenação, busca acentuada, datas e as rotas. No navegador foram verificados carregamento, 106 projetos paginados, navegação Dashboard/Projects, miniatura corrompida, permissão negada, dados anteriores durante desconexão, Retry, persistência de ordenação e visualização, Ctrl e Meta, menu por teclado e zoom lógico. A execução com o Engine descartável criou um projeto pelo diálogo existente, confirmou que uma resposta anterior à criação não sobrescreve o novo projeto, importou uma capa com acentos, espaço e extensão em maiúsculas, salvou uma caixa e verificou a subida de 0% para 100%. Os links abriram as abas de dataset, rotulagem, treino e resultados do ID correto. A exclusão foi cancelada e depois confirmada para o projeto descartável. Nenhum atalho enviou pedido de início de treino.

## Evidência visual

As capturas ficam na pasta local de evidências fora do checkout. As capturas com dados reais são `before.png`, `grid.png`, `list.png`, `filter.png` e `1280x720.png`. As quatro primeiras usam um viewport Chromium Linux de 1680 × 1000. `linux-electron.png` é do pacote x64 em execução. `empty-fixture.png` e `offline-fixture.png` identificam cenários simulados na própria captura.

A composição em janela ampla usa duas colunas de projetos e uma coluna contextual, na ordem sugerida pela referência. Os cards mantêm o nome e as métricas numa área escura abaixo da capa para preservar a leitura com qualquer imagem. Os tipos e os eventos apresentados dependem dos dados do Engine. A matriz de sistemas e as pendências estão em [Suporte por plataforma](platform-support.md).

## Revisão local

Com a aplicação local executando, abra **Projects** na barra lateral ou use `http://127.0.0.1:5173/#/projects`. Para iniciar a partir do checkout, use o script de instalação local do [README](../../README.md#install-visionforge) com `--setup-only` caso as dependências ainda não estejam instaladas. Em seguida, use `npm run dev` para o Engine e o desktop juntos. Se o Engine já estiver em execução na porta 8000, use `npm run dev:desktop` para iniciar apenas o desktop. O serviço local já ativo nesta máquina carrega a atualização do renderer.

1. Confira os totais e abra um projeto de teste. Compare imagens, rotuladas e pendentes com seu dataset.
2. Busque pelo nome com e sem acentos, combine tipo e estado de rotulagem, altere a ordenação e verifique os mesmos resultados em Grid e List.
3. Experimente **Label**, **Train** e **Results**. Em **Quick Actions**, selecione o projeto antes de usar um atalho.
4. Use **Refresh**, experimente o atalho de busca e reduza a largura da janela. Na tabela estreita, use a rolagem própria da lista.
5. Use um workspace descartável para testar a criação e o menu de exclusão.

Para repetir os testes de navegador, aponte `VISIONFORGE_PLAYWRIGHT_MODULE` para Playwright ou Playwright Core e `VISIONFORGE_CHROMIUM` para o Chromium quando necessário. `VISIONFORGE_PROJECTS_EVIDENCE` define a pasta das capturas. Para incluir os testes que gravam dados, inicie uma segunda instância do Engine com `VISIONFORGE_WORKSPACE`, `VISIONFORGE_DB_PATH` e `VISIONFORGE_LOG_PATH` em um diretório temporário. Passe a URL dessa instância em `VISIONFORGE_PROJECTS_TEST_ENGINE` e o caminho da imagem de teste em `VISIONFORGE_PROJECTS_TEST_IMAGE`. O script exige que o workspace de integração comece sem projetos.

## Revisão de alterações e rollback

Os arquivos novos desta entrega são `src/lib/projects.ts`, `src/hooks/useProjects.ts`, `src/components/projects/` e `src/pages/projects.css` no desktop, os testes em `scripts/test-projects.mjs` e `scripts/verify-projects.cjs` e os documentos em `docs/projects/`. Para revisar o código compartilhado, compare os hunks de `Projects.tsx`, `ProjectCard.tsx`, `useEngineConnection.tsx`, `index.css`, `Dashboard.tsx`, `dashboard.css` e `components/dashboard/` com a cópia local anterior ao redesign. O diretório temporário apontado pelo arquivo `/tmp/visionforge-projects-baseline-path` guarda essas cópias nesta máquina.

Se for preciso desfazer a entrega, revise o diff contra essas cópias e reverta somente os hunks do redesign. Depois, retire apenas os arquivos novos listados acima. O histórico de treinamento e os dados do workspace ficam no Engine. A preferência de Grid/List pode ser restaurada removendo a chave `visionforge-projects-view-v1` do armazenamento local do renderer.
