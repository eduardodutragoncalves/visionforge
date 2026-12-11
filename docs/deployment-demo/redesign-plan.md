# Deployment Demo local · Plano de redesign

## Objetivo

Permitir que a pessoa abra um pacote compatível com a máquina, inicie o serviço local em uma ação e teste imagens ou vídeos com acompanhamento do início até os resultados. Durante cada etapa, a interface deve explicar o que está acontecendo, identificar os recursos usados e indicar como retomar em caso de falha.

## Ponto de partida

O botão **Run Locally** já usa o destino local do Engine para detectar pacotes concluídos compatíveis com o sistema. O app acompanha a sessão, abre o demo quando ela está pronta e oferece o endpoint da API e a parada do serviço. O demo já aceita imagens e vídeos em lote, mostra progresso por arquivo e oferece seleção de dispositivo e workers por GPU onde o pacote suporta. O redesenho deve apoiar esses fluxos e reduzir a distância entre gerar o pacote e testar o primeiro arquivo.

| Área | Fontes para a auditoria |
| --- | --- |
| Ações de Models | `apps/desktop/src/pages/ProjectModels/index.tsx` e `apps/desktop/src/hooks/useLocalDeployments.ts` |
| Sessão e prontidão | `engine/api/variants.py`, `engine/services/local_deployments.py` e `engine/runners/local_deployment.py` |
| Demo e fila | `engine/runners/deployment_demo.html`, `engine/runners/deployment_demo.py` e servidor distribuído no pacote |
| Capacidades e artefatos | Manifesto do pacote, runtime local, GPU/VRAM, codificação, caminhos de resultados e testes em `engine/tests/test_deployment_demo.py` |

## Variações para prototipar

- **Teste rápido.** A ação principal em Models inicia ou reabre a sessão daquele pacote. A interface mostra um estado de prontidão, uma área única para soltar arquivos e a lista de trabalhos e resultados. Reusa a seleção válida do usuário para aquele pacote ou a escolha automática do runtime.
- **Bancada de inferência.** Usa a mesma sessão com controles visíveis de dispositivo, GPUs, workers por GPU, fila e resultados. Facilita rodar lotes, comparar resultados de testes sucessivos e alterar recursos antes de um novo envio.

As duas apresentações devem compartilhar a lista de arquivos e o estado da sessão. O visual segue Projects, Training, Ingest e Labeling, com os mesmos tokens, foco, contraste e hierarquia. O pacote mantém uma interface utilizável offline, incluindo estilos e ícones necessários ao demo.

## Fluxo de início e teste

| Etapa | Experiência proposta |
| --- | --- |
| Escolher pacote | Mostre o modelo, a versão do pacote e o destino. Exiba a ação de teste local quando sistema, arquitetura e runtime forem compatíveis. Explique o requisito que estiver faltando. |
| Iniciar | Uma ação prepara o runtime já suportado e sobe API e demo. Mostre preparação de dependências, inicialização, verificação de saúde e pronto em etapas observáveis. Ações repetidas reutilizam a sessão do pacote. |
| Reabrir | O botão abre a sessão pronta, apresenta endereço local e permite copiar o endpoint. Diferencie uma janela fechada, um serviço parado e um serviço indisponível. |
| Preparar lote | Use o seletor e a área de soltar compartilhados. Detecte imagem e vídeo por arquivo, valide o que é aceito, mostre peso e formato e permita remover itens pendentes. |
| Escolher execução | Ofereça automático, CPU, GPU individual e combinação de GPUs conforme as capacidades do runtime. Mostre workers por GPU, limite válido, risco estimado de VRAM e o que ocorre em lote de arquivos ou vídeo único. |
| Acompanhar | Diferencie upload em bytes, fila, preparação de workers, inferência, codificação e resultado pronto. Use percentuais quando existirem totais conhecidos. Mostre estado, avanço e erro por item, além do resumo do lote. |
| Inspecionar resultado | Abra imagem anotada ou prévia de vídeo conforme o formato disponível. Dê acesso ao arquivo gerado, tempo, dispositivo, quantidade de quadros e localização da saída, quando registrados. |
| Recuperar ou parar | Permita reenviar itens afetados e preserve resultados já produzidos. Avise sobre trabalhos ativos antes de encerrar o serviço. Se o runtime suportar cancelamento por item, separe cancelamento pendente de interrupção confirmada. |

## Regras de implementação e aceitação

- Preserve o acesso em loopback, a validação do diretório do pacote e o isolamento entre sessões. Ao fechar e reabrir o demo, veja os trabalhos que o servidor ainda conhece. Mostre claramente quando os dados de progresso estiverem desatualizados.
- Reutilize os limites reais de workers e a reserva por dispositivo. Valide uma GPU, ambas as GPUs e concorrência por GPU. Verifique que lotes distribuem trabalho e que vídeos divididos preservam a ordem dos quadros e o arquivo completo.
- Teste uma imagem, um vídeo longo, várias imagens e um lote misto. Inclua arquivo inválido, falha de upload, dependência ausente, VRAM insuficiente, codificação indisponível, reconexão e abertura repetida da mesma sessão.
- Teste janela estreita, teclado, contraste e `prefers-reduced-motion`. Use avisos textuais nas mudanças de estado. Presuma totais desconhecidos enquanto o runtime ainda não informou o progresso mensurável.
- Valide início local no Linux, Windows e macOS conforme disponibilidade. Registre plataforma, arquitetura, runtime e aceleração efetivamente testados. Use pacotes e arquivos descartáveis para testes de parada e concorrência.

## Entregas da metodologia

1. Auditar o percurso Models → Run Locally → Demo → resultado e capturar a interface atual.
2. Criar as duas variações navegáveis com estados de preparação, upload, espera, processamento, resultado e erro. Entregar capturas e um prompt completo de implementação para revisão.
3. Implementar a composição aprovada nos pontos de entrada reais. Validar a sessão, fila, resultados e integração desktop no ambiente local. Registrar as evidências e as limitações observadas.
