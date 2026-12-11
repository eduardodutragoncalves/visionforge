# Diagnostics · Plano de redesign

## Objetivo

Ajudar a pessoa a identificar por que uma operação do VisionForge falhou ou ficou indisponível, entender quais funções são afetadas e confirmar a recuperação. A tela deve responder se o Engine está acessível, quais capacidades e dependências estão disponíveis e que evidência sustenta cada conclusão.

O Dashboard mostra a operação em curso. Diagnostics investiga problemas, trabalha com verificações sob demanda e reúne o contexto necessário para resolver ou compartilhar uma falha.

## Ponto de partida

A rota `/diagnostics` contém um placeholder. O Engine e o Dashboard já fornecem fontes para montar os primeiros diagnósticos. É preciso auditar a cobertura de cada fonte e distinguir telemetria, teste ativo, evento registrado e verificação ainda indisponível.

| Verificação | Fonte inicial |
| --- | --- |
| Conectividade | `GET /health`, estado do WebSocket, endereço e última resposta observada |
| Versão e runtime | Versão do Desktop, `GET /capabilities`, Python, frameworks e dependências efetivamente detectados |
| Hardware e aceleração | `GET /hardware/snapshot`, mapeamento do runtime e sinais de GPU, CPU, RAM ou VRAM disponíveis |
| Workspace e SQLite | Caminho, espaço, leitura, escrita descartável quando explicitamente testada, acesso ao SQLite e versão de schema |
| Treino e deploy local | Fila existente, última falha observada, sessões locais e pré-requisitos medidos do runtime, encoders e dispositivos |
| Eventos da aplicação | Logs disponíveis do Engine e do Desktop, com correlação por timestamp e operação quando conhecida |

## Variações para prototipar

- **Resumo guiado.** Exibe o estado da conexão e os problemas que exigem atenção, ordenados pelo efeito no trabalho. Cada problema aponta o recurso afetado, a causa identificada ou a hipótese a checar, evidência e ação de nova verificação.
- **Painel técnico.** Organiza Conexão, Runtime, Hardware, Armazenamento e Logs em verificações expansíveis. Mostra valores, origem, hora, duração e resultado de cada teste. Inclui filtros e relatório copiável para suporte.

As duas variações compartilham os resultados de uma rodada. O visual usa os componentes e tokens aprovados do VisionForge. Os indicadores usam texto e ícones além de cor.

## Fluxo e prioridades

1. **Abrir.** Mostre o estado atual e a última verificação. Distinga Engine inacessível, WebSocket interrompido, resposta lenta e verificação ainda pendente. Mantenha resultados anteriores visíveis com hora e validade.
2. **Executar verificações.** Ofereça uma checagem básica e a repetição de um grupo específico. Rode testes independentes em paralelo com limites de tempo e cancelamento. Mostre quantos terminaram e o estado de cada item. As verificações operam no ambiente local e expõem o que puderem medir.
3. **Entender o impacto.** Indique o efeito em Ingest, Training, Validation ou Deployment quando o vínculo estiver confirmado. Uma GPU detectada no sistema e uma GPU disponível para o worker são sinais diferentes. CPU, CUDA e Metal/MPS recebem os testes aplicáveis. Uma leitura ausente permanece desconhecida.
4. **Corrigir e conferir.** Mostre ações existentes, como abrir Settings, consultar o caminho do workspace, retornar à configuração de treino ou repetir um teste. Descreva intervenções que exigem ação manual. Inclua apenas correções automáticas cuja operação, efeito e confirmação já estiverem implementados.
5. **Inspecionar logs.** Mostre trechos com nível, hora e origem, com filtros por operação e severidade. Retenha a posição e o filtro durante as atualizações. Limite a leitura de arquivos de log e indique o recorte disponível.
6. **Compartilhar.** Gere um relatório local com versões, plataforma, estado das verificações e mensagens relevantes. Ofereça uma prévia e cópia ou exportação explícita. Oculte tokens, credenciais e dados desnecessários do workspace no relatório compartilhável.

## Critérios de aceitação

- Testar Engine online e offline, falha de WebSocket com HTTP disponível, timeout de uma checagem, dependência ausente e reinício seguido de recuperação.
- Verificar CPU, CUDA com uma ou mais GPUs, Apple Silicon e sensores indisponíveis conforme os ambientes existentes. Diferenciar topologia de memória, VRAM zero e valor desconhecido.
- Exercitar workspace em local sem permissão, pouco espaço e erro de SQLite com fixtures descartáveis. A verificação precisa distinguir falta de acesso, erro temporário e arquivo ausente sem alterar projetos do usuário.
- Simular erro de vídeo ou deploy local e falha de treino. Abrir a evidência relacionada a cada operação e conferir o recurso afetado.
- Verificar logs extensos, formatos antigos e prévia de relatório com exemplos de dados que devem ser ocultados. Garantir leitura por teclado, foco visível, movimento reduzido e uso em janela estreita.

## Entregas da metodologia

1. Mapear fontes, a rota atual e os pontos que hoje obrigam a investigar fora do app. Registrar baseline, objetivos e matriz de verificações.
2. Entregar duas variações navegáveis, capturas de estados e um prompt completo de implementação para revisão, incluindo diagnóstico normal, degradação e recuperação.
3. Integrar a variação aprovada ao Desktop e ao Engine. Validar as fronteiras interface, API, ambiente e dados com fixtures e com o Electron nas plataformas disponíveis.
