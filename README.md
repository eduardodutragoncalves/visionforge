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

## Install VisionForge

### 1. Check the prerequisites

- **Python 3.10 or later, 64-bit, with `venv`.** Python 3.12 is recommended. The installer supplies Node.js and npm; you do not need Git, Conda, a global Node installation, or administrator access to run it.
- **A graphical desktop, internet access, and enough disk space.** The first run downloads Electron, Node.js and Python packages. PyTorch with CUDA can be several gigabytes. OS, CPU architecture and GPU drivers determine which wheels and acceleration are available.

| System | Before the first run |
| --- | --- |
| Ubuntu / Debian | On a supported release, install the distribution Python and its matching venv package: `sudo apt install python3 python3-venv`. If you use a different Python build, install the venv support for that interpreter instead. |
| Fedora / Arch | Use your distribution's Python 3.10+ with `venv` and `ensurepip`. |
| macOS | Use [Python from python.org](https://www.python.org/downloads/macos/) or a compatible Homebrew Python, preferably native to your Mac (Apple silicon or Intel). |
| Windows | Use [64-bit Python from python.org](https://www.python.org/downloads/windows/) and make it available through `py` or PATH. |

### 2. Choose what to download

- **Portable installer kit (recommended when sending VisionForge to someone):** Extract the entire kit, including `scripts/` and `visionforge-release.txt`. Run the command below from the extracted kit folder. It downloads a pinned GitHub revision, verifies its SHA-256, and installs into `VisionForge` in your home folder (`~/VisionForge` or `%USERPROFILE%\VisionForge`). It will not overwrite a different revision or an unrelated folder.
- **Source ZIP or Git clone:** [Download the `main` source ZIP](https://github.com/eduardodutragoncalves/visionforge/archive/refs/heads/main.zip) and extract it, or clone the repository if you already use Git. Run the same command below from the extracted or cloned project folder. Dependencies and data stay in that checkout.

| System | Run from the extracted folder |
| --- | --- |
| Linux | `bash ./install-linux.sh` |
| macOS | `bash ./install-macos.sh` |
| Windows | Double-click `install-windows.bat`, or run `.\install-windows.bat` in PowerShell. You can also use `.\install-windows.ps1` if your PowerShell execution policy permits it. |

Do not run the installer with `sudo` or as administrator. Leave its terminal open while using the desktop app.

### 3. Pick a mode if needed

| Flag | What it does |
| --- | --- |
| `--check` | Shows the install plan without downloading or modifying files. |
| `--setup-only` | Installs dependencies without opening the desktop app. |
| `--cpu` | Uses a separate `engine/venv-cpu/` environment with CPU PyTorch wheels on Linux and Windows. macOS uses the standard PyTorch wheels, which do not use CUDA. |
| `--download-only` | Portable kit only: downloads and verifies the source without installing dependencies. |
| `--dest PATH` | Portable kit only: picks a different destination. Quote paths that contain spaces. |

Example: `bash ./install-linux.sh --setup-only --cpu`. To start that same CPU environment later, run `bash ./install-linux.sh --cpu`.

### Where things are installed

- `.visionforge/`: the checksum-verified Node.js 24 LTS runtime, npm and installer caches. It does not replace the system Node or edit global PATH.
- `node_modules/`: JavaScript dependencies from `package-lock.json`, installed with `npm ci`.
- `engine/venv/` (or `engine/venv-cpu/`): Python dependencies for this checkout. The installer does not write to system Python or install packages into an active Conda environment.
- `workspace/`: your projects, database, downloaded models and logs by default. Keep this folder when updating or troubleshooting.

### Safe updates and common failures

- **Git checkout:** Run `git status` and save any local changes first. On `main`, use `git pull --ff-only origin main`, then rerun the installer. The installer no longer resets the checkout or updates it silently.
- **ZIP or portable kit:** Install the newer version in a new directory, keep the old one as a backup, and copy `workspace/` if you want to migrate your projects. Do not copy the old `venv`, `node_modules/`, or `.visionforge/`. For a portable kit, use `--dest` to choose the new directory.
- **Legacy `libnode-dev` / `common.gypi` error:** This is a conflict from the old Ubuntu installer. The new installer avoids the global Node upgrade but does not repair a pre-existing APT error. Inspect the proposed changes with `sudo apt-get -s --fix-broken install nodejs libnode-dev-`. Stop if APT proposes removing other software you need. Do not use `--force-overwrite`.
- **Electron download fails with `self-signed certificate in certificate chain`:** The installer uses Node's bundled and operating-system certificate stores. If your network intercepts HTTPS and the approved CA is not in those stores, get its PEM bundle from your network administrator and run `NODE_EXTRA_CA_CERTS="/path/to/approved-ca.pem" bash ./install-linux.sh` (use the equivalent launcher on macOS/Windows). For an explicitly configured HTTP(S) proxy, see the [Electron proxy settings](https://www.electronjs.org/docs/latest/tutorial/installation#proxies). Never disable certificate verification. Updating npm globally does not fix this download.
- **macOS opens a different app (such as SPOVA):** Use an updated installer; VisionForge connects to its own IPv4 loopback address rather than resolving `localhost`. Run `bash ./install-macos.sh` without `--setup-only` and keep the terminal open. The local Electron runtime may still appear as “Electron” in the Dock; the app window should show the VisionForge interface. If it does not, record the app/window name and the last terminal lines after `Starting the VisionForge desktop window...`.
- **Python or `venv` error after an upgrade:** Match the venv package to the Python interpreter. If the project moved or an old environment has conflicting packages, rename only the affected `engine/venv/` or `engine/venv-cpu/` directory and retry. Do not rename or delete `workspace/`.
- **Port already in use or app does not open:** The local UI uses `127.0.0.1:5173` and the engine uses `127.0.0.1:8000`. Close the other instance or inspect the installer output before retrying. On Linux, check that the desktop has the GTK/NSS libraries Electron needs; on headless machines use `--setup-only`.

### Build a portable kit to share

From a complete checkout, build the ZIP for a published commit and send that ZIP. The recipient does not need this checkout or Git:

```bash
python3 scripts/build_installer_kit.py FULL_PUBLISHED_COMMIT_SHA VisionForge-Instalador.zip
```

The kit includes launchers for all three systems and a short Portuguese guide. Use a new output filename if one already exists. GitHub Actions runs the [installer smoke checks](https://github.com/eduardodutragoncalves/visionforge/actions/workflows/installers.yml): launcher `--check` and unit tests, not a full desktop or GPU installation.

### Dataset workflow

- **Ingest:** import images, multiple videos, or folders containing both. The frame interval applies to every video. The result lists media that could not be imported without discarding successful files. In a detection project, run pre-annotation here and click **Review suggestions**.
- **Model classes:** in Ingest, select a detector and choose **Use model classes**. The Football detector supplies ball, goalkeeper, player and referee. Matching classes keep their annotations; an incompatible class already in use blocks replacement. **Add football classes** keeps the existing list and adds only missing football classes.
- **Labeling:** click the colored dot next to a class to change its color throughout the project. Click the label above a box to change its class without reopening the image. Click a thumbnail to select one image; Shift-click individual thumbnails to add or remove them in **Labeled** or **Unlabeled**. **Delete selected** asks for confirmation and deletes the selected annotations along with their managed images.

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
