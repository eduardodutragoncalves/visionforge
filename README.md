# VisionForge

**From raw images and video to a computer vision model you can test and ship.** VisionForge is a desktop workspace for object detection and image classification. Import media, label it with model-assisted suggestions, train and compare models, then generate a deployment package for the machine that will use the model.

The workflow is local by default. Use your own CPU or GPU, rent compute on Runpod when you need it, or export training to Google Colab or Kaggle and bring the results back into the project.

![Redesigned VisionForge dashboard with project coverage, system performance and GPU inventory](docs/screenshots/dashboard.png)

*The screenshots use an example workspace.*

## What you gain

| Capability | What it changes in day-to-day work |
| --- | --- |
| **One project from media to package** | Dataset, labels, runs, model variants, validation and deployment packages stay in the same project. You do not move files between a labeling tool, training scripts and export scripts, and every package can be traced back to the run that produced it. |
| **Model-assisted labeling** | A compatible detector or a model already trained in the project pre-annotates images. You review and correct boxes instead of drawing every one by hand. |
| **Checks before GPU time is spent** | Dataset compatibility, split totals and eligible images are checked by the Engine before a run is queued. A detection image without boxes is reported in setup, not after the run fails. |
| **A queue that shares the GPU safely** | Runs start in the order they were submitted. A CUDA run can wait until each selected GPU has the free VRAM you set, so several runs can be queued on a shared machine without out-of-memory failures at start. |
| **Monitoring that survives a restart** | Metrics, logs and status are written to disk for each run. Close the app, reopen it and the monitor and history show the same run. |
| **Cloud GPUs without managing servers** | Runpod training rents the GPU, shows the estimated cost before you confirm, follows the epochs and deletes the pod when the run ends. Colab and Kaggle use the same training package, so free notebook GPUs also feed results back into the project. |
| **Test what you ship** | **Run Locally** starts the deployment package's own inference server. The model, runtime and code you test are the ones in the package you send. |
| **Faster video inference** | Annotated video is encoded to H.264 by a separate `ffmpeg` process while workers keep running. On a 1080p test video, the read-and-encode ceiling rose from about 7 to about 127 frames per second, so adding GPU workers now increases throughput. |

## Build, train and deploy

| Stage | What you can do in VisionForge |
| --- | --- |
| **Create and ingest** | Organize projects and import images, folders or videos. Extract frames at a chosen interval and review duplicates and unreadable media before training. |
| **Label with a model** | Assign image classes or draw detection boxes. Start with pre-annotation from a compatible detector or a model trained in the project, then review and correct its suggestions. |
| **Train and monitor** | Check dataset compatibility, control train/validation/test splits and choose the device, runtime and model settings. Follow epochs, metrics, logs and checkpoints. Local CUDA jobs can wait for a free VRAM threshold. |
| **Validate and compare** | Run models against the same image, highlight an individual model's boxes and validate object classes and locations. Review which images still need feedback. |
| **Deploy and integrate** | Generate a target-specific package with weights, scripts, validation samples and a guide. Test with your own media and call inference from a Python application or an HTTP client. |

### Organize projects and prepare data

![Project cards with dataset size, label coverage, runs and direct navigation to labeling and training](docs/screenshots/projects.png)

![Ingest workspace with media upload, labeled archives and online dataset catalogs](docs/screenshots/dataset.png)

In **Ingest**, import mixed folders or multiple videos. Frame extraction uses the chosen interval for each video, and import errors are reported alongside successful files. For detection, **Review suggestions** opens model-assisted annotations for review. **Use model classes** preserves matching annotations and checks for incompatible classes in use. The Football detector provides ball, goalkeeper, player and referee classes.

To reuse detections from a demo video, select the classes and export **Images + YOLO labels (ZIP)**. In a new or existing **Object Detection** project, open **Dataset → Ingest → Labeled archive**, select the ZIP, then inspect the archive and review the class mapping before importing. The import adds images and boxes to the project and skips exact image duplicates. Review the imported predictions in **Labeling** before using them for training.

![Labeling workspace with bounding boxes around soccer players and the ball, plus annotation progress](docs/screenshots/labeling.png)

### Train locally or use cloud GPUs

![Training Setup workspace with dataset checks, execution destination and run summary](docs/screenshots/train-setup.png)

- **Local** uses the VisionForge Engine and Ultralytics in system Python, Conda or Docker. Where supported, choose CPU, CUDA or Apple Metal. The training monitor shows the Engine host and which device was requested or reported by the worker.
- **Runpod** can provision the pod, transfer the dataset, stream training progress, retrieve the results and release the pod. In **Settings → Runpod**, configure the API key, cloud, GPU and SSH access. In **Training → Train on another machine**, choose **Runpod** and review the device, hourly price and estimated compute cost before confirming. The monitor shows observed compute cost and provides separate controls to stop or delete the pod. If your GPU cannot be placed, you can review a compatible alternative. When the app opens, it checks for active pods from the workspace that lack a monitored run.
- **Export and import** creates a training package for Google Colab, Kaggle or Runpod. Import the resulting archive to keep metrics, logs and model variants in your project. This also works when training is managed outside VisionForge.

Runpod requires an account with credits or an eligible billing setup, API permissions for Pods, catalog, account and billing, and an Engine host with OpenSSH. Confirming a cloud run authorizes sending the selected dataset and training assets to that pod. The API key is stored encrypted by the desktop app. The cost shown is a compute estimate in USD. Storage can still incur charges after the pod stops.

![Runpod confirmation showing the selected GPU, hourly rate and estimated total](docs/screenshots/runpod-review.png)

![Runpod Monitor showing estimated compute, provider status and stop and delete controls](docs/screenshots/runpod-monitor.png)

*Runpod screens use a simulated account and sample prices.*

## Deploy to every platform

<p align="center">
  <img src="docs/assets/platforms/linux.svg" width="44" height="44" alt="Linux">&nbsp;
  <img src="docs/assets/platforms/windows.svg" width="44" height="44" alt="Windows">&nbsp;
  <img src="docs/assets/platforms/macos.svg" width="44" height="44" alt="macOS">&nbsp;
  <img src="docs/assets/platforms/nvidia-jetson.svg" width="44" height="44" alt="NVIDIA Jetson">&nbsp;
  <img src="docs/assets/platforms/raspberry-pi.svg" width="44" height="44" alt="Raspberry Pi">&nbsp;
  <img src="docs/assets/platforms/orange-pi.svg" width="44" height="44" alt="Orange Pi">&nbsp;
  <img src="docs/assets/platforms/generic-edge.svg" width="44" height="44" alt="Generic edge device">
</p>

<p align="center"><b>One trained model, seven deployment targets.</b><br>
Pick a model variant and a target in <b>Models</b>. VisionForge exports the model, writes the scripts for that platform and packages everything in a folder and a zip you can copy to the device.</p>

### Desktop and server

<table>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="docs/assets/platforms/linux.svg" width="56" height="56" alt=""><br>
      <b>Linux</b><br>
      Desktop and server<br>Ultralytics → ONNX → ONNX CPU<br>GPU when available · <code>bash</code><br><b>Run Locally</b> from the app
    </td>
    <td align="center" valign="top" width="25%">
      <img src="docs/assets/platforms/windows.svg" width="56" height="56" alt=""><br>
      <b>Windows</b><br>
      Desktop and workstation<br>Ultralytics → ONNX → ONNX CPU<br>GPU when available · PowerShell<br><b>Run Locally</b> from the app
    </td>
    <td align="center" valign="top" width="25%">
      <img src="docs/assets/platforms/macos.svg" width="56" height="56" alt=""><br>
      <b>macOS</b><br>
      Desktop and laptop<br>ONNX Runtime<br><code>bash</code> scripts<br><b>Run Locally</b> from the app
    </td>
  </tr>
</table>

### Edge devices

<table>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="docs/assets/platforms/nvidia-jetson.svg" width="56" height="56" alt=""><br>
      <b>NVIDIA Jetson</b><br>
      ONNX opset 19<br>JetPack-matched ONNX Runtime GPU<br>L4T ML container<br>Ready for TensorRT conversion
    </td>
    <td align="center" valign="top" width="25%">
      <img src="docs/assets/platforms/raspberry-pi.svg" width="56" height="56" alt=""><br>
      <b>Raspberry Pi</b><br>
      ONNX Runtime on CPU<br>Guidance for small models<br>and reduced image sizes
    </td>
    <td align="center" valign="top" width="25%">
      <img src="docs/assets/platforms/orange-pi.svg" width="56" height="56" alt=""><br>
      <b>Orange Pi</b><br>
      ONNX Runtime on CPU<br>Linux scripts<br>and HTTP server
    </td>
    <td align="center" valign="top" width="25%">
      <img src="docs/assets/platforms/generic-edge.svg" width="56" height="56" alt=""><br>
      <b>Generic edge</b><br>
      Any Linux device<br>with Python 3.8+<br>ONNX Runtime on CPU
    </td>
  </tr>
</table>

### Every package includes

| Part | What it contains |
| --- | --- |
| **Model** | The trained weights and an ONNX export (opset 19). The runtime tries the backends in the order shown above and falls back when one is unavailable. |
| **Scripts for the platform** | `run`, `validate`, `serve`, `example` and `demo`, as `bash` scripts or PowerShell on Windows. |
| **Environment setup** | Commands for a virtual environment, Conda (`vf_deploy`) or Docker, with the dependencies the target needs. |
| **HTTP inference server** | `POST /predict` on port `8090` for images and videos, plus an asynchronous job API for long videos. |
| **Browser demo** | Batch upload, progress, annotated downloads and a confidence threshold, on port `7860`. |
| **Validation samples** | Sample images and a script that checks the package before you rely on it. |
| **Integration guide** | Direct execution, Python and HTTP examples, and notes specific to the target hardware. |

### Test the same package you plan to ship

![Model Deployment workspace with Linux, Windows and Jetson packages and the Run Locally action](docs/screenshots/models.png)

For the Linux, Windows or macOS package that matches your computer, **Run Locally** starts that package's own inference server and opens its demo. The model, runtime and code you test are the ones in the folder you send.

The **Deployment Demo** accepts batches of images and videos, shows inference progress and lets you download annotated outputs. Use **Minimum confidence** to select a threshold from **0% to 100%**. On supported GPUs, choose the device and configure parallel workers.

![Deployment Demo showing a 60 percent confidence threshold and a completed image and video batch](docs/screenshots/deployment-demo.png)

<sub>Platform icons: Linux, Windows, Apple, NVIDIA and Raspberry Pi glyphs from <a href="https://simpleicons.org">Simple Icons</a> (CC0). The marks belong to their owners and identify supported targets only.</sub>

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

## Technical reference

```mermaid
flowchart LR
    Desktop["VisionForge Desktop"] -->|"HTTP + WebSocket"| Engine["FastAPI Engine"]
    Engine --> Workspace["SQLite and workspace files"]
    Engine --> Local["Local Ultralytics worker"]
    Engine -->|"Optional API + SSH"| Pod["Runpod training pod"]
    Engine -->|"Training package"| Notebook["Colab or Kaggle notebook"]
    Notebook -->|"Results archive"| Engine
    Engine --> Package["Target-specific deployment package"]
```

### Stack

| Layer | Technology |
| --- | --- |
| Desktop | Electron 40, React 18, TypeScript, Vite, Tailwind CSS, Zustand, Recharts, Lucide icons |
| Engine | Python 3.10+, FastAPI, Uvicorn, asyncio |
| Training and inference | Ultralytics YOLO and PyTorch (CUDA, Apple Metal or CPU), ONNX Runtime, OpenCV, `ffmpeg` |
| Storage | SQLite in WAL mode with numbered migrations, plus workspace files for media, weights, logs and packages |
| Cloud | Runpod REST API v2 with SSH file transfer; Colab and Kaggle through exported notebooks |

### How a run works

1. The Desktop sends the configuration. The Engine validates the dataset and split, writes `run.json` and queues the job.
2. The orchestrator starts training jobs one at a time, in submission order. A job with a VRAM requirement waits until each selected GPU reports enough free memory.
3. Each job runs in its own process. The runner prints `VF_EVENT: {json}` lines for start, logs, per-epoch metrics, completion and failure. The orchestrator appends them to `logs.txt` and `metrics.jsonl` and broadcasts them over WebSocket.
4. On completion, the best checkpoint becomes a model variant and the project keeps the best-scoring variant as primary.

Local training, Runpod training and imported Colab or Kaggle results all use this event protocol, so they share the same monitor, history and model registry. Multi-GPU training runs in a DDP subprocess; its epochs are read from the `results.csv` it writes.

### Training on other machines

- **Training package.** The dataset is built by the same runner as a local run (`yolo_train.py --prepare-only`), so a package trains on the images, labels and split that a local run would use. The zip contains the dataset, `vf_package.json`, a standalone `vf_train.py`, notebooks for Colab and Kaggle and a Runpod shell script. Training resumes from `last.pt` when restarted with the same output folder.
- **Import.** A results archive is accepted only by the project that exported its package, and only once. Paths inside the zip are confined to the run folder. The run keeps the configuration stored on this machine, not the one in the archive.
- **Runpod.** The Engine creates one pod per run, named `visionforge-<run>`, with the GPU, cloud and disk chosen in Settings. Commands run through the Runpod exec API; SSH is used only to upload the package and download the results. Training runs detached in the pod under a supervisor that stops the pod if the results are not collected in the configured time. The pod is deleted when the run completes, fails or is cancelled, unless you stopped it from the monitor to inspect it. Pods are tied to the workspace and Runpod account so ones left without a run can be found and removed.
- **Credentials.** The Runpod API key is write-only. The Desktop encrypts it with the operating system's credential store (Electron `safeStorage`), SQLite keeps only the ciphertext, and the Engine holds the plain key in memory while the app is open. To change it, save a new key. The renderer reaches the main process through named IPC calls only.

### Deployment packages and the demo

`yolo_export.py` builds a package per target with the weights, an HTTP inference server, a browser demo, validation samples and an integration guide. The runtime tries the backends in the package's order (Ultralytics, ONNX with CUDA, ONNX on CPU) and falls back when one is unavailable.

In the demo, video frames go to GPU workers through a sliding window and are written in order by a separate thread. Each worker is loaded only while the GPU has free memory for it: the memory one worker uses is measured on the first frame, and idle extra workers release their memory when a job ends. Image and video jobs are queued and report progress to the page.

### Quality checks

GitHub Actions runs `ruff` and the Engine `pytest` suite, ESLint and `tsc` for the Desktop, and Dashboard contract checks on Windows and macOS. Training, export and remote-training tests run real Ultralytics jobs on small datasets when PyTorch is installed. Runpod tests use a simulated account, pod and SSH transfer, so they make no network calls and cost nothing.

### Check the Engine

```bash
curl http://127.0.0.1:8000/health
```

Expected:

```json
{"status":"ok"}
```

### Workspace and SQLite

The Engine applies SQLite migrations at startup. SQLite holds application settings and manifests for projects and runs. Original media, model weights, checkpoints, logs and deployment packages live in the workspace.

Optional environment variables:

- `VISIONFORGE_WORKSPACE`: override the workspace root (default: `workspace/`).
- `VISIONFORGE_DB_PATH`: override default SQLite file path (`workspace/visionforge.db`).

Manual migration command:

```bash
python -m engine.db.migrator
```

## Repository Structure

- `apps/desktop`: Electron + React + TypeScript UI (`electron/` main process and preload, `src/` renderer)
- `engine/api`: FastAPI routes
- `engine/orchestrator`: training and export queue, runtime selection, post-processing
- `engine/runners`: training, export, remote import, Runpod and deployment demo processes
- `engine/services`: dataset, hardware, Runpod and inference services
- `engine/db`: SQLite connection, repositories and migrations
- `shared`: shared assets and JSON schemas
- `docs`: specifications, validation records and screenshots
- `scripts`: installers, release tooling and UI verification
- `workspace`: local data, project artifacts and logs (not versioned)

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
