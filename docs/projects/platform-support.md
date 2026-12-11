# Validação por plataforma

| Plataforma | Evidência desta entrega | Pendências |
| --- | --- | --- |
| Linux Ubuntu 22.04.5 LTS x86_64 | Build local Vite e Electron 40.2.1. Execução do pacote descompactado em sessão gráfica Linux. Lista real, miniatura e Ctrl+K verificados no Electron. Fluxos de criação, rotulagem e exclusão verificados no Chromium Linux contra um Engine real isolado. O Engine local tem duas GPUs detectadas. O fluxo também passou com uma segunda instância configurada sem CUDA e sem MPS. O zoom do renderer foi verificado de 100% a 200%. | Acesso a um Engine em outra máquina e escala nativa com monitor físico HiDPI. |
| Windows x64 | Componentes compartilhados, caminhos acessados por URLs do Engine e testes Chromium Linux com Ctrl+K e escala simulada. | Build e execução nativos. Caminhos com letra de unidade e Unicode, acesso negado e DPI. Testar local e remoto em CPU-only e, quando disponível, com GPU dedicada. |
| macOS Apple Silicon ARM64 | Componentes compartilhados, atalhos por evento Meta em Chromium Linux e escala lógica simulada. | Build e execução ARM64, Cmd+K físico, Retina, caminhos Unicode, permissões de diretório e fluxo Train com as capacidades do Engine. |
| macOS Intel x86_64 | Mesma base de renderização. Uso das capacidades do Engine no fluxo de treino comum. | Build e execução x86_64 com o backend disponível, atalhos, permissões, Retina e monitor externo. |

Nos testes de navegador, o viewport variou de 720 × 600 a 3840 × 2160 pixels CSS. Fatores de escala 1,25, 1,5 e 2 foram simulados no Chromium Linux. O Engine configurado por URL foi exercitado com uma segunda instância em outra porta local. O comportamento com uma máquina remota física continua pendente. O botão Train encaminha para a configuração existente, onde a máquina e os dispositivos do Engine determinam as opções.

## Roteiro para hosts ainda pendentes

1. Instale as dependências do checkout com o script do sistema descrito no [README](../../README.md#install-visionforge). Use `--setup-only` para preparar o ambiente e `npm run dev` para executar a cópia local.
2. Em um workspace de teste, importe um arquivo com acento e espaço no nome. Confira a capa em Grid e List. Confira a resposta a um arquivo inacessível de acordo com as permissões concedidas.
3. Ajuste a escala do sistema em 100%, 125%, 150% e 200% quando disponíveis. No macOS, confira Retina e monitor externo. Teste foco, menu e controles nativos da janela.
4. Valide os fluxos do [roteiro local](validation.md#revisão-local) e registre a arquitetura, a versão do sistema, a origem do Engine, as escalas e o resultado. Use um workspace isolado ao testar exclusão.
