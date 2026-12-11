# Training · Validação da implementação

A configuração e o monitor foram testados no Linux em 11/12/2026, com Node 22.18, Python 3.10 e Electron empacotado. O ambiente de verificação usou um workspace e um banco descartáveis com 16 imagens geradas, duas classes e uma versão balanceada do dataset.

| Percurso | Resultado |
| --- | --- |
| Configuração guiada e bancada | Validação de split inválido, troca de apresentação, escolha da versão, parâmetros e recuperação do rascunho após recarregar. |
| Revisão e aceite | A requisição chegou ao Engine, a resposta foi interrompida no navegador e a tentativa seguinte recuperou o mesmo run. O histórico continha uma única execução do modelo submetido. |
| Treinamento real em CPU | Duas épocas de YOLOv8n para classificação. O Engine gravou as métricas e `best.pt`. O monitor recuperou a configuração, as épocas e o link de modelos ao reabrir. |
| Treinamento real em CUDA | Uma época em uma RTX 3090, com admissão condicionada a 1.024 MiB livres na GPU selecionada. O worker registrou CUDA e salvou checkpoint. |
| Fila e parada | Uma execução pendente foi cancelada e ficou identificada como cancelada. A parada de um processo de teste local foi confirmada depois que ele saiu. |
| Desconexão | A leitura do monitor foi interrompida durante um run. O app reteve a última época confirmada, mostrou a hora da atualização e retomou as leituras ao reconectar. |
| Layout | Tela e navegação verificadas em 1.580, 1.366, 1.280 e 860 px. O fluxo em navegador foi exercitado com movimento reduzido. |
| Electron Linux | A versão empacotada abriu a configuração, encontrou o Engine descartável e recuperou a execução concluída com os dados salvos. |

## Persistência

A configuração aceita, o status final e os metadados do run continuam no SQLite do workspace. As métricas em `metrics.jsonl`, os logs em `logs.txt` e os pesos em `checkpoints/` são lidos da pasta do run. O monitor limita a leitura aos dados recentes, reconhece logs antigos, agrupa amostras da mesma época e conserva zeros medidos. O backend identifica a fila por projeto e run, e associa a regra de VRAM aos UUIDs dos dispositivos CUDA.

## Verificações automatizadas

- `npm run typecheck` e `npm run lint --workspace=apps/desktop`.
- Build do renderer via Vite e pacote Linux via electron-builder em diretório temporário.
- Ruff e `python -m pytest -q engine/tests tests --disable-warnings` no ambiente local, com 295 testes e 18 subtestes aprovados. A suíte com as dependências mínimas do CI aprovou 214 testes e pulou 4 que exigem bibliotecas ou modelos opcionais.
- `scripts/verify-training.cjs` com Chromium e Engine real. Os parâmetros `VISIONFORGE_TRAINING_URL`, `VISIONFORGE_TRAINING_ENGINE`, `VISIONFORGE_TRAINING_FIXTURE` e `VISIONFORGE_TRAINING_EVIDENCE` apontam para o ambiente de teste. A fixture JSON contém `project_id` e `version_id` de um dataset de classificação descartável com rótulos válidos e acesso aos pesos `yolov8n-cls.pt` no runtime.

As capturas locais incluem a configuração anterior, os dois modos implementados, revisão, fila, execução, perda de conexão, parada, conclusão e Electron Linux. O limite de VRAM em várias GPUs foi verificado por teste de contrato. A execução física em múltiplas GPUs, Metal/MPS, Windows e macOS ficou fora desta rodada de validação nativa.
