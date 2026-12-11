# Dashboard validation

## Executed evidence

| Check | Environment and command | Result |
| --- | --- | --- |
| Baseline Engine | Linux x86-64, `pytest -q engine/tests -m 'not slow'` before implementation | 207 passed; two slow tests excluded |
| Shared and platform contract | Linux, `pytest -q engine/tests/test_hardware_snapshot.py engine/tests/test_training_activity.py` | CPU fallback, NVIDIA device mapping, missing metrics and zero, Windows and Mac fixtures, worker telemetry and idle queue |
| Engine regression | Linux, `pytest -q engine/tests -m 'not slow'` | 218 passed and two slow tests excluded. |
| Feature regression | Linux, `pytest -q tests` | 63 passed and 18 subtests passed |
| Lint and typecheck | `ruff check engine`, `npm run typecheck`, `git diff --check` | Passed |
| Full desktop ESLint | `npm run lint --workspace=apps/desktop` before and after | Existing one unused catch binding error in ProjectTest and 53 warnings; no increase |
| Desktop production bundle | `vite build` in a scratch copy of `apps/desktop` | Passed with bundler option and chunk-size warnings |
| Linux unpacked Electron | `electron-builder --linux dir --publish never` in scratch with the installed Electron distribution | Built Linux x64 artifact. The packaged window displayed Main Dashboard and Recent Projects using the existing Engine. |
| Installers | `engine/venv/bin/python -m unittest discover -s scripts -p test_installers.py -q` and `bash ./install-linux.sh --check` | Ten tests passed. Linux configuration check passed. Native Windows/macOS installer execution remains pending. |
| Physical hardware | Local Linux collection and `nvidia-smi --query-gpu=index,name,utilization.gpu,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits` | Two RTX 3090 cards, 24 GiB each. Logical CUDA indices, activity, temperature and power were observed. Readings vary with the sampling instant. |
| CPU runner smoke | One epoch on an isolated twelve-image detection dataset, with the existing YOLOv8n weights and `--device cpu --epochs 1 --imgsz 64 --batch 2` | Passed. One actual epoch, CPU execution, training loss, validation loss and validation scores were emitted. A first smoke exposed an extra final-evaluation callback. The final smoke confirmed that it no longer increments the epoch count. |
| Browser fixtures | `node scripts/verify-dashboard.cjs` with isolated routes | Dedicated/shared Windows, Apple Silicon, Mac Intel, CPU-only, offline/stale recovery, compact preference and New Project route. Fixtures are labeled in screenshots. |
| Browser physical | Same script with a scratch Engine's real hardware route plus the existing live workspace's read-only project and job data | Chart collects actual samples, projector counts/thumbnails and active run shown. Six viewport widths 1280, 1366, 1440, 1920, 2560 and 3840 checked for horizontal overflow. |

The main Engine was already running a two-GPU training job. The renderer works with its legacy endpoints. Full snapshot and new worker metadata were tested in a separate Engine and scratch workspace. Activating those endpoints in the current Engine requires a restart after the active run. The package smoke used the same currently active legacy Engine. No physical Windows or macOS desktop was connected. The contract matrix workflow was added for those host OSes and has not been triggered from this local change.

## Visual evidence

The before screenshot is in `/tmp/visionforge-dashboard-baseline-RPAbwA/baseline.png`. The current run artifacts are in `/home/dudu/Downloads/VisionForge-Dashboard-2szETy` on the development machine. The physical Linux captures include a real ongoing training job, real hardware and real project data. Windows and macOS captures use labeled fixtures and are evidence of presentation only.

| Image | Evidence |
| --- | --- |
| `physical-linux-1440.png` / `physical-linux-1920.png` | Physical Linux / real data / active CUDA training |
| `windows-dedicated.png` | Simulated dedicated Windows GPU with real-zero semantics |
| `windows-shared.png` | Simulated Windows integrated graphics, 125% scale |
| `mac-apple.png` | Simulated Apple Silicon unified memory and pressure, 2× scale |
| `mac-intel.png` | Simulated Intel Mac with dedicated graphics |
| `cpu-only.png` | Simulated CPU-only Engine |
| `disconnected.png` | Simulated Engine loss and last-known telemetry |

## Reproduce

With an activated checkout-local Engine environment and existing Node dependencies:

```sh
ruff check engine
pytest -q engine/tests -m 'not slow'
pytest -q tests
npm run typecheck
python -m unittest discover -s scripts -p test_installers.py -q
```

Run `npm run dev` for a disposable workspace or use the existing local development Engine. Run `node scripts/verify-dashboard.cjs` with Playwright available. To use a separately installed Playwright module or browser, set `VISIONFORGE_PLAYWRIGHT_MODULE` and `VISIONFORGE_CHROMIUM`. Set `VISIONFORGE_DASHBOARD_EVIDENCE` to an output directory. The default test intercepts browser fixture requests. To add physical observations, set `VISIONFORGE_DASHBOARD_HARDWARE_ENGINE` to a freshly started Engine with the new snapshot. When the primary development Engine is older, optionally set `VISIONFORGE_DASHBOARD_JOB_METRICS` to the active run's real metrics JSONL for read-only comparison. Use the native checklist in [Platform support](platform-support.md) for hardware, scaling and installer verification.

Keep the existing Engine workspace separate for production training. Vite and the Electron unpacked build were executed in a scratch copy to keep production files and working changes intact. To undo this redesign, restore the dashboard files listed in [the plan](implementation-plan.md). The Engine additions require no database rollback. Existing user work in the working tree predates the redesign and should be retained.

Priority follow-up is native Windows/NVIDIA and Apple Silicon/MPS verification, then Intel Mac and AMD/Intel acquisition on actual hardware. Hardware telemetry timing was sampled for functionality and no CPU/GPU overhead benchmark was measured.
