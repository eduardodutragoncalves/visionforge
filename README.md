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

## Installation by operating system

> You don't need to know what GitHub, npm, or Python are to install this. Just follow the steps below, one by one, in order. If you get stuck on a step, go back one step and check you did everything as written.

### Automatic install (recommended)

You don't need to type any commands. Run the installer for your system — it checks Node.js and Python, installs what is missing, sets up VisionForge, and starts it. If you run it again later, it skips everything that is already installed and just starts VisionForge.

The installer also keeps VisionForge up to date: every time you run it, it checks GitHub for the latest version and, if yours is older, replaces the program files with the newest ones. Your projects and data are never touched — they stay exactly where they are.

- **Windows:** double-click `install-windows.bat`.
- **macOS:** open the Terminal in the project folder and run `./install-macos.sh` (if macOS refuses to run it, run `chmod +x install-macos.sh` first).
- **Linux (Ubuntu / Debian / Fedora / Arch):** open the Terminal in the project folder and run `./install-linux.sh` (if Linux refuses to run it, run `chmod +x install-linux.sh` first).

The first run may ask for your password to install Node.js or Python. If you prefer to do it by hand, follow the manual steps below.

### First, understand the 3 things you will do

1. **Download VisionForge** — just download a folder with the program files.
2. **Install 2 free programs** — Node.js (makes the program screen work) and Python (makes the engine, which trains the models, work). Both install like any other app: download, open the installer, and click Next.
3. **Start VisionForge** — you will type a few commands in a window called the terminal. The terminal is just a black screen where you type commands. You don't need to understand the commands, just copy and paste each one and press Enter. Each command is explained right before it.

### Step 1 — Download VisionForge (no GitHub knowledge needed)

1. Open the project link in your browser: <https://github.com/eduardodutragoncalves/visionforge>
2. Click the green **Code** button, then **Download ZIP**.
3. Unzip the downloaded file (right-click and choose Extract). You will get a folder called `visionforge`. That is the project folder. Remember where you unzipped it.

### Step 2 — Install Node.js and Python

**On Windows:**
1. Download Node.js from [nodejs.org](https://nodejs.org) and install it. Leave the option to add it to PATH checked, if it appears.
2. Download Python from [python.org](https://python.org) and install it. On the first installer screen, check the **"Add Python to PATH"** box before clicking Install.

**On macOS:**
1. Download Node.js from [nodejs.org](https://nodejs.org) and Python from [python.org](https://python.org), and install both like any other app.

**On Linux (Ubuntu / Debian):**
1. Open the terminal and type this command, which installs both at once (it will ask for your password):
   ```bash
   sudo apt update
   sudo apt install -y nodejs npm python3 python3-venv python3-pip
   ```

### Step 3 — Open the terminal inside the project folder

The terminal needs to be "inside" the `visionforge` folder for the commands to work.

- **Windows:** open the `visionforge` folder in File Explorer, click the address bar, type `powershell`, and press Enter.
- **macOS:** open the Terminal app (search for Terminal in Spotlight, with Cmd + Space) and type `cd ` (with a space at the end), drag the `visionforge` folder into the Terminal window, and press Enter.
- **Linux:** open the `visionforge` folder, right-click inside it, and choose "Open in Terminal".

### Step 4 — Check that Node.js and Python were installed

Type these commands, one at a time, pressing Enter after each one. If a version number shows up for each one, you are good. If you see "command not found", close the terminal, open it again, and try once more — installing first and then opening the terminal fixes it in most cases.

```bash
node -v
npm -v
python --version
```

On macOS and Linux, the last command is `python3 --version`.

Node.js needs to show version 18 or higher (for example, `v20.11.0`). Python needs to show 3.10 or higher (for example, `Python 3.11.0`).

### Step 5 — Install VisionForge's pieces (only the first time)

Type these commands, one at a time, waiting for each one to finish before typing the next. The first time takes a few minutes, that's normal.

1. This command downloads the pieces for the program screen:
   ```bash
   npm install
   ```
2. This command creates a separate folder just for the VisionForge engine, so it doesn't mix with anything else on your computer:
   ```bash
   python -m venv engine/venv
   ```
   On macOS and Linux, use `python3 -m venv engine/venv`. On Windows, if `python` doesn't work, use `py -m venv engine\venv`.
3. This command "turns on" that separate folder:
   ```bash
   source engine/venv/bin/activate
   ```
   On Windows, the command is different:
   ```powershell
   engine\venv\Scripts\activate
   ```
   After it, `(venv)` will appear at the start of the terminal line. That means it worked.
4. This command installs the engine pieces:
   ```bash
   pip install -r engine/requirements.txt
   ```

### Step 6 — Start VisionForge

Type this command and press Enter:

```bash
npm run dev
```

It starts everything together: the engine at `http://127.0.0.1:8000` and the program screen, which opens by itself. **Don't close the terminal while you are using VisionForge** — closing the terminal turns the program off. To turn it off, press `Ctrl + C` in the terminal and then close the window.

### If something goes wrong

- **"Command not found" (node, npm, or python):** Node.js or Python was not installed properly, or the terminal was opened before the installation. Close the terminal, open it again, and try Step 4. If it still fails, reinstall, making sure to check the "Add to PATH" option.
- **The program doesn't open after `npm run dev`:** wait 1 minute and refresh the window. If there is a red error in the terminal, copy the error and ask for help — the error says what is missing.
- **Next time you use it:** you don't need to repeat Step 5. Just open the terminal in the project folder, turn on the separate folder (Step 5, item 3), and type `npm run dev`.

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
