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

## Install and run

If you received the portable installer kit, extract the kit and run your system’s installer from it. It downloads a pinned VisionForge revision into your home folder and installs it without Git. Otherwise, download or clone the **whole repository** and open the project folder. Install
64-bit **Python 3.10+ with venv** first (Python 3.12 is recommended). A separate
system installation of Node.js, npm or Anaconda is not needed.

| System | Python prerequisite | Start from the project folder |
| --- | --- | --- |
| Ubuntu / Debian | `python3` and its matching `python3-venv` package (for the Ubuntu/Debian Python: `sudo apt install python3 python3-venv`) | `bash ./install-linux.sh` |
| Fedora / Arch | Python 3.10+ with venv/ensurepip from your distribution | `bash ./install-linux.sh` |
| macOS | [Python from python.org](https://www.python.org/downloads/macos/) or a compatible Homebrew Python, preferably native to the machine | `bash ./install-macos.sh` |
| Windows | [Python from python.org](https://www.python.org/downloads/windows/), available through `py` or PATH | Double-click `install-windows.bat` or run `.\install-windows.bat` |

The installers open the Electron desktop app from source. The first run needs
internet for Node.js, npm, Electron and Python packages, and sufficient disk
space (especially for PyTorch and GPU packages). A 64-bit x86 or ARM operating
system and a graphical desktop are required; support for Python wheels and
GPU acceleration depends on OS, architecture and drivers. If you do not need
CUDA, add `--cpu` for a separate `engine/venv-cpu/` environment; on macOS it
uses the standard PyTorch wheels (no CUDA). On older Linux,
use a currently supported distro with glibc and Electron runtime libraries
(GTK/NSS and related desktop packages); the installer does not install system
libraries. Do not run the installer as root or with `sudo`.

### What is isolated

- **Node.js 24 LTS and its npm** live in `.visionforge/` within this checkout.
  The official archive is checked against a pinned SHA-256 before extraction.
  The bundled Node is used only for the installer and its child processes.
- **JavaScript packages** install in project `node_modules/` from
  `package-lock.json` using `npm ci`. **Python packages** install in the
  standard `engine/venv/`, not in system Python or an activated Conda env.
  A compatible existing project venv is reused.
- **Projects, data and downloaded models** in `workspace/` are untouched.
  The installer does not reset a checkout or silently replace files.
- The normal command sets up missing dependencies and starts the app.
  Add `--check` for a read-only platform/interpreter check, or
  `--setup-only` to install dependencies without opening the app. On Windows
  you can also run `.\install-windows.ps1` from PowerShell if your local
  execution policy permits it.

### Update and troubleshoot

To update a Git clone of the official repository, inspect `git status` first,
preserve any changes, and on the **main** branch run
`git pull --ff-only origin main`. Then rerun the installer. If you installed
from a ZIP, extract the new version into a **new directory**; keep the old
directory as a backup and copy your `workspace/` if you want the new
installation to use those projects. Do not copy `engine/venv/` or
`node_modules/` between directories or computers. A portable kit never replaces
an unrelated or older installation. Choose a new directory with `--dest` (from
Terminal/PowerShell) if its default destination is already in use.

If the old installer already left APT inconsistent (for example a
`libnode-dev` conflict), repair APT separately. The new launcher does not
remove or overwrite system packages. If venv creation fails on Ubuntu/Debian,
check that the venv package matches the Python interpreter used. If you moved
the project or upgraded the base Python and the venv no longer works, rename
**only** `engine/venv/` and rerun. Keep `workspace/` in place.

The development UI and engine stay on the local machine
(`http://127.0.0.1:5173` and `http://127.0.0.1:8000`). If a port is in
use, stop the other process yourself or close the previous VisionForge session;
the installer does not replace or kill other installations.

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
