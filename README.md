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

Antes de instalar, você precisa de duas coisas em qualquer sistema: **Node.js 18 ou superior** e **Python 3.10 ou superior**. Depois disso, o passo a passo muda um pouco em cada sistema. Abra o terminal na pasta do projeto e siga só a parte do seu sistema.

### Windows (PowerShell)

1. Instale o Node.js pelo site [nodejs.org](https://nodejs.org). Na instalação, deixe marcada a opção de adicionar ao PATH.
2. Instale o Python pelo site [python.org](https://python.org). Na instalação, deixe marcada a opção "Add Python to PATH".
3. Confira se os dois foram instalados:
   ```powershell
   node -v
   npm -v
   python --version
   ```
4. Instale as dependências e crie o ambiente do engine:
   ```powershell
   npm install
   py -m venv engine\venv
   engine\venv\Scripts\activate
   pip install -r engine\requirements.txt
   ```
   Se o comando `py` não funcionar, use `python` no lugar.
5. Para rodar:
   ```powershell
   npm run dev
   ```

### macOS (Terminal)

1. Instale o Node.js e o Python. O jeito mais simples é pelo Homebrew:
   ```bash
   brew install node python@3.11
   ```
   Sem Homebrew, baixe os dois nos sites [nodejs.org](https://nodejs.org) e [python.org](https://python.org).
2. Confira se os dois foram instalados:
   ```bash
   node -v
   npm -v
   python3 --version
   ```
3. Instale as dependências e crie o ambiente do engine:
   ```bash
   npm install
   python3 -m venv engine/venv
   source engine/venv/bin/activate
   pip install -r engine/requirements.txt
   ```
4. Para rodar:
   ```bash
   npm run dev
   ```

### Linux — Ubuntu / Debian (Terminal)

1. Instale o Node.js, o npm e o Python:
   ```bash
   sudo apt update
   sudo apt install -y nodejs npm python3 python3-venv python3-pip
   ```
2. Confira as versões. O Node.js precisa ser 18 ou superior:
   ```bash
   node -v
   npm -v
   python3 --version
   ```
   Se o `node -v` mostrar uma versão abaixo de 18, instale uma versão mais nova pelo [NodeSource](https://github.com/nodesource/distributions) ou pelo [nvm](https://github.com/nvm-sh/nvm).
3. Instale as dependências e crie o ambiente do engine:
   ```bash
   npm install
   python3 -m venv engine/venv
   source engine/venv/bin/activate
   pip install -r engine/requirements.txt
   ```
4. Para rodar:
   ```bash
   npm run dev
   ```

### Depois de instalar (todos os sistemas)

O comando `npm run dev` inicia tudo junto:

- Engine API em `http://127.0.0.1:8000`
- Desktop (Vite/Electron)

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
