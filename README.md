# VisionForge

VisionForge is an end-to-end desktop platform to build, train, validate, and deploy computer vision models locally.

It is designed for teams that need practical MLOps for Classification and Object Detection, with a fast UI and edge-ready deployment packages.

![VisionForge Dashboard](docs/screenshots/dashboard.png)

## Why VisionForge

- Build production-ready CV pipelines without juggling multiple tools.
- Keep your data and training workflow local-first.
- Compare models quickly and make deployment decisions with confidence.
- Generate target-specific deployment artifacts for edge and desktop environments.

## Core Capabilities

### Dataset Studio

- Import images from folders, files, and videos.
- Label data for Classification and Object Detection.
- Validate dataset integrity (corrupted files, duplicate detection, progress tracking).
- Resolve duplicates directly from the UI (ignore, keep one, remove all).
- Fast thumbnail loading for large datasets (UI optimization).

Note: thumbnails are used only for interface performance. Training always uses original images.

### Training Orchestration

- Ultralytics-based training pipeline.
- Split controls (train/val/test).
- Local runtime options (system Python, Conda, Docker).
- Live progress, metrics, and logs.

### Model Validation and Comparison

- Validate model predictions against real validation images.
- Track correctness and coverage over time.
- Highlight key metrics for decision-making (train and validation accuracy).

### Model Registry and Deployment Manager

- Centralized model cards with filters and sorting.
- Dedicated deployment manager to inspect generated packages.
- Delete generated deployments directly from the UI.
- Cancel deployment generation and clean partial artifacts safely.

### Edge-Ready Packaging

- Target-aware deployment outputs (for example: Jetson, Raspberry Pi, Desktop).
- Includes platform-specific README and run instructions.
- Bundles only validation images for post-deploy verification.

## Product Screens

### Projects

![VisionForge Projects](docs/screenshots/projects.png)

### Dataset

![VisionForge Dataset](docs/screenshots/dataset.png)

### Training Setup

![VisionForge Train Setup](docs/screenshots/train-setup.png)

### Models and Deployment

![VisionForge Models](docs/screenshots/models.png)

## Quick Start

### Prerequisites

- Node.js 18+
- Python 3.10+
- Optional: Conda
- Optional: Docker

## Instalação por sistema operacional

> Você não precisa saber o que é GitHub, npm ou Python para instalar. É só seguir os passos abaixo, um por um, na ordem. Se travar em algum passo, volte um passo e confira se fez tudo como está escrito.

### Primeiro, entenda as 3 coisas que você vai fazer

1. **Baixar o VisionForge** — é só baixar uma pasta com os arquivos do programa.
2. **Instalar 2 programas gratuitos** — o Node.js (faz a tela do programa funcionar) e o Python (faz o motor, que treina os modelos, funcionar). Os dois se instalam como qualquer aplicativo: baixar, abrir o instalador e clicar em Avançar.
3. **Ligar o VisionForge** — você vai digitar alguns comandos numa janela chamada terminal. O terminal é só uma tela preta onde se digita comandos. Você não precisa entender os comandos, só copiar e colar cada um e apertar Enter. Cada comando é explicado logo antes dele.

### Passo 1 — Baixar o VisionForge (sem saber GitHub)

1. Abra o link do projeto no navegador: <https://github.com/eduardodutragoncalves/visionforge>
2. Clique no botão verde **Code** e depois em **Download ZIP**.
3. Descompacte o arquivo baixado (clique com o botão direito e escolha Extrair). Vai aparecer uma pasta chamada `visionforge`. Essa é a pasta do projeto. Guarde onde você a descompactou.

### Passo 2 — Instalar o Node.js e o Python

**No Windows:**
1. Baixe o Node.js em [nodejs.org](https://nodejs.org) e instale. Deixe marcada a opção de adicionar ao PATH, se ela aparecer.
2. Baixe o Python em [python.org](https://python.org) e instale. Na primeira tela do instalador, marque a caixinha **"Add Python to PATH"** antes de clicar em Instalar.

**No macOS:**
1. Baixe o Node.js em [nodejs.org](https://nodejs.org) e o Python em [python.org](https://python.org), e instale os dois como qualquer aplicativo.

**No Linux (Ubuntu / Debian):**
1. Abra o terminal e digite este comando, que instala os dois de uma vez (vai pedir a sua senha):
   ```bash
   sudo apt update
   sudo apt install -y nodejs npm python3 python3-venv python3-pip
   ```

### Passo 3 — Abrir o terminal dentro da pasta do projeto

O terminal precisa estar "dentro" da pasta `visionforge` para os comandos funcionarem.

- **Windows:** abra a pasta `visionforge` no Explorador de Arquivos, clique na barra de endereço, digite `powershell` e aperte Enter.
- **macOS:** abra o aplicativo Terminal (procure por Terminal no Spotlight, com Cmd + Espaço) e digite `cd ` (com um espaço no final), arraste a pasta `visionforge` para dentro da janela do Terminal e aperte Enter.
- **Linux:** abra a pasta `visionforge`, clique com o botão direito dentro dela e escolha "Abrir no Terminal".

### Passo 4 — Conferir se o Node.js e o Python foram instalados

Digite estes comandos, um por vez, apertando Enter depois de cada um. Se aparecer um número de versão em cada um, está certo. Se aparecer "comando não encontrado", feche o terminal, abra de novo e tente outra vez — instalar e depois abrir o terminal resolve na maioria dos casos.

```bash
node -v
npm -v
python --version
```

No macOS e no Linux, o último comando é `python3 --version`.

O Node.js precisa mostrar a versão 18 ou maior (por exemplo, `v20.11.0`). O Python precisa mostrar 3.10 ou maior (por exemplo, `Python 3.11.0`).

### Passo 5 — Instalar as peças do VisionForge (só na primeira vez)

Digite estes comandos, um por vez, esperando cada um terminar antes de digitar o próximo. A primeira vez demora alguns minutos, é normal.

1. Este comando baixa as peças da tela do programa:
   ```bash
   npm install
   ```
2. Este comando cria uma pasta separada só para o motor do VisionForge, para não misturar com nada do seu computador:
   ```bash
   python -m venv engine/venv
   ```
   No macOS e no Linux, use `python3 -m venv engine/venv`. No Windows, se `python` não funcionar, use `py -m venv engine\venv`.
3. Este comando "liga" essa pasta separada:
   ```bash
   source engine/venv/bin/activate
   ```
   No Windows, o comando é diferente:
   ```powershell
   engine\venv\Scripts\activate
   ```
   Depois dele, vai aparecer `(venv)` no começo da linha do terminal. Isso significa que deu certo.
4. Este comando instala as peças do motor:
   ```bash
   pip install -r engine/requirements.txt
   ```

### Passo 6 — Ligar o VisionForge

Digite este comando e aperte Enter:

```bash
npm run dev
```

Ele liga tudo junto: o motor em `http://127.0.0.1:8000` e a tela do programa, que abre sozinha. **Não feche o terminal enquanto estiver usando o VisionForge** — fechar o terminal desliga o programa. Para desligar, aperte `Ctrl + C` no terminal e depois feche a janela.

### Se algo der errado

- **"Comando não encontrado" (node, npm ou python):** o Node.js ou o Python não foi instalado direito, ou o terminal foi aberto antes da instalação. Feche o terminal, abra de novo e tente o Passo 4. Se continuar, reinstale marcando a opção "Add to PATH".
- **O programa não abre depois do `npm run dev`:** espere 1 minuto e atualize a janela. Se aparecer algum erro em vermelho no terminal, copie o erro e peça ajuda — o erro diz o que faltou.
- **Na próxima vez que for usar:** não precisa repetir o Passo 5. É só abrir o terminal na pasta do projeto, ligar a pasta separada (Passo 5, item 3) e digitar `npm run dev`.

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

Expected:

```json
{"status":"ok"}
```

### Database Bootstrap (SQLite)

The engine now bootstraps and applies SQL migrations on startup.

Optional environment variables:

- `VISIONFORGE_DB_PATH`: override default SQLite file path (`workspace/visionforge.db`).
- `VISIONFORGE_STORAGE_MODE`: persistence strategy (`json`, `dual`, `sqlite`). Default: `sqlite`.

Manual migration command:

```bash
python -m engine.db.migrator
```

## Repository Structure

- `apps/desktop`: Electron + React + TypeScript UI
- `engine`: FastAPI services, orchestration, runners
- `shared`: shared assets/schemas
- `workspace`: local data, project artifacts, logs

## Automatic Commits (Autosync)

VisionForge can auto-commit local iterations with compact commit messages.

```bash
npm run autosync:start
npm run autosync:status
npm run autosync:stop
npm run autosync:once
```

## License

Internal project. Add your preferred license before public distribution.
