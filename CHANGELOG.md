# Changelog

## Não lançado

- Training confirma a estimativa de computação do Runpod antes de alugar a GPU, sugere alternativas compatíveis e mostra o custo estimado e os controles de parada e exclusão no monitor.
- O VisionForge avisa ao abrir quando encontra pods ativos do workspace sem treino monitorado.
- O Deployment Demo inclui o controle de confiança mínima de 0% a 100% para imagens e vídeos.

- Training exporta um pacote para treinar no Google Colab, no Kaggle ou no RunPod e importa o resultado como uma execução, com métricas, logs e variante.
- Training roda automaticamente no RunPod: aluga a GPU, envia o pacote, acompanha as épocas, traz o resultado e apaga o pod. A chave de API fica cifrada e não pode ser lida de volta. Settings traz a escolha de nuvem e GPU com preço, o teste da configuração e a lista de pods do VisionForge na conta.

## 0.2.0 · 2026-12-11

- Novas áreas de trabalho para Dashboard, Projects, Ingest e Labeling.
- Training com configuração guiada e bancada, compatibilidade do dataset e resumo da execução antes do envio.
- Monitor de treino recupera fila, métricas, logs e checkpoints de execuções existentes. O fluxo inclui espera por VRAM, cancelamento de filas e parada de workers locais.
- Deploy e testes locais com envio de imagens e vídeos em lote, escolha de GPUs, workers configuráveis e progresso de inferência.
- Validação por modelo com destaque de caixas e feedback ligado à detecção.
- Settings no rodapé da barra lateral. O Desktop, o Engine e os metadados de pacote compartilham a versão da entrega.

## Versionamento

O VisionForge usa SemVer. Durante a série `0.x`, melhorias de funcionalidade avançam o número minor e correções compatíveis avançam o patch. Mudanças de compatibilidade devem aparecer nas notas da versão. O major `1.0.0` marca a adoção de um contrato estável.

O `package.json` da raiz define a versão que o Engine anuncia. O manifesto do Desktop usa a mesma versão para a barra lateral e os pacotes Electron. Atualize os manifestos e o lockfile juntos com `npm version <versão> --workspaces --include-workspace-root --no-git-tag-version` e confira com `npm run version:check`, que também roda no CI. Use a forma `vX.Y.Z` para identificar tags de entregas empacotadas.
