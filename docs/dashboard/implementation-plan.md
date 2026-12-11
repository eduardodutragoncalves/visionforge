# Compute Dashboard implementation plan

The stages use one Engine contract and one Electron/React renderer. The conceptual image guides the layout. The application supplies every displayed reading, label count and project thumbnail.

| ID | Phase | Platform / profile | Priority | Dependencies | State | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| F0-COM-01 | Audit and baseline | All | P0 | Existing desktop and Engine | DONE | Typecheck and Ruff passed. Engine baseline had 207 passing tests and two slow tests excluded. Chromium baseline at 1440 × 1000. |
| F1-COM-01 | Snapshot contract and collection | All, local and remote | P0 | F0 | DONE | Eleven hardware and training contract tests passed. Linux NVML read both RTX 3090 cards with CUDA indices confirmed. |
| F2-COM-01 | Dashboard, shell and project workflows | All renderer targets | P0 | F1 | DONE | Typecheck, production bundle, existing project navigation and six viewport widths. |
| F2-COM-02 | Time series and stale states | All | P1 | F1, F2-COM-01 | DONE | Browser real GPU series, fixture disconnect/reconnect, and disabled uncollected periods. |
| F3-LNX-01 | NVIDIA NVML and Linux inventory | Linux x86-64/ARM64, GPU and CPU | P0 | F1 | DONE | Physical two-card NVML inventory and nvidia-smi comparison. Single-card and ARM64 pending. |
| F3-LNX-02 | AMD and Intel DRM | Linux x86-64/ARM64, integrated and discrete | P1 | F1 | IMPLEMENTED_UNVERIFIED | DRM fixture passed. Physical AMD/Intel validation pending. |
| F4-WIN-01 | Windows inventory and NVIDIA | Windows x86-64/ARM64, dedicated and hybrid | P0 | F1 | IMPLEMENTED_UNVERIFIED | DXGI/CIM and shared NVML. Windows layout and CIM contracts passed on Linux. |
| F5-MAC-COM-01 | Host inventory and power | macOS ARM64 and x86-64 | P0 | F1 | IMPLEMENTED_UNVERIFIED | Mac system schema fixtures. Native tool/energy checks pending. |
| F5-MAC-AS-01 | Apple Silicon, shared memory and MPS | macOS ARM64, including translation | P0 | F5-MAC-COM-01 | IMPLEMENTED_UNVERIFIED | Apple Silicon renderer and worker MPS allocation fixtures. Apple hardware pending. |
| F5-MAC-INTEL-01 | Intel GPU inventory and CPU fallback | macOS x86-64 | P0 | F5-MAC-COM-01 | IMPLEMENTED_UNVERIFIED | Intel renderer and snapshot fixtures. Intel Mac hardware pending. |
| F6-CROSS-01 | Jobs and recommendations | All, local Engine and remote jobs | P0/P1 | F1, F2 | DONE | Queue, actual scope and latest metrics tests; real one-epoch CPU run and observed training view. |
| F7-QA-01 | Regression, packaging and docs | All | P0 | F2–F6 | DONE | Linux verification and review artifacts. Native Windows and macOS gates remain pending. |

## F0 audit

Electron uses Vite, React, React Router, Zustand, Tailwind, Lucide and Recharts. The renderer's HTTP and WebSocket Engine addresses are configurable through Vite. Electron IPC handles dialogs and native window controls. The WebSocket has a reconnect loop and already supplies GPU and run events. The Python FastAPI Engine uses SQLite repositories and JSON documents, with datasets on disk. `GET /projects` provides indexed image, labeled-image, annotation, run and class counts and a cover image ID. The thumbnail endpoint has an existing cache. The training queue contains requested job configuration and the Engine stores actual epoch metrics in per-run JSONL. Training, inference, deployment and installer flows operate independently of the dashboard.

The old dashboard relies on NVIDIA-only polling, initializes missing metrics to zero, and shows session-only training state. The existing setup includes Linux/macOS/Windows launchers and a three-OS installer smoke matrix. General Engine/desktop CI currently uses Ubuntu. No i18n framework is present and English application labels are the existing convention. Retain React Router routes and normal project/labeling/training actions. Native file dialogs, workspace semantics and path validation stay with the current integration.

Baseline commands were `npm run typecheck`, `git diff --check`, Ruff and `pytest -q engine/tests -m 'not slow'`. The baseline screenshot was taken with Playwright Chromium at 1440 × 1000 under `/tmp/visionforge-dashboard-baseline-RPAbwA/baseline.png`. Desktop-wide ESLint had findings before the redesign (log in the same scratch directory). The working tree started on `main` with unrelated dataset imports, pre-annotation, inference review and deployment edits. Keep those edits in place. Changes will remain unstaged locally for review. Do not publish, merge or release.

## Task execution and acceptance

All tasks use the platform, architecture, profile, priority, prerequisites and evidence column above. Where a physical machine is missing, the implementation status and evidence distinguish contract tests from physical validation. In each stage, rollback means reverting that stage's dashboard files; all new endpoints are additive, and no workspace schema or user content is migrated.

- **F0-COM-01.** Inspect `apps/desktop/src/pages/Dashboard.tsx`, `components/layout`, the Engine connection/telemetry/queue services, project aggregates, training runner and installer workflows. Check the existing application, test suite and working tree before edits. Preserve the scratch artifacts to distinguish previous issues. Gate: a written plan, enumerated dependencies and baseline command results.
- **F1-COM-01.** Add a typed, versioned `GET /hardware/snapshot` through `engine/api/endpoints.py`, a small collection service and isolated provider functions. Use optional psutil, local driver bindings and read-only OS tools. Normalize units, explicit nulls/status, timestamps, device IDs redacted to stable local keys, host scope and available/error states; cache inventories and serialize collection. Use a contract decoder in the renderer. Keep `/capabilities` and legacy WS event schema for previous clients and a previous-Engine path in the renderer. Unit/API tests cover CPU-only, missing dependencies, partial failures, real zeros, unavailable metrics and remote host attribution. Gate: documented data contract and round-trip tests.
- **F2-COM-01.** Restructure `Dashboard.tsx` and small components under `components/dashboard`, with styles in an isolated dashboard stylesheet. Evolve current sidebar/topbar with persisted compact preference. Reuse actual routes, project creation and dataset preferences for quick actions. For hardware, render from memory and device capabilities. Target four KPI cards, training/projects split, a compact operational summary, inventory and actions. Real project thumbnails use the existing endpoint. Unit/browser checks include open/create/import/label/train routes, database-free read-only smoke and 1280 through 3840 widths. Gate: all actions are meaningful and the visual hierarchy matches the reference.
- **F2-COM-02.** Keep a bounded renderer buffer of host samples with a grouped polling hook, teardown, actual sample timestamps, gaps and stale state. Use Recharts, optional series toggles and data-dependent periods. Gate: no fabricated zeros/graphs and an unavailable feature never blocks project navigation.
- **F3-LNX-01.** Extend `gpu_stats.py` with optional NVML and a bounded legacy subprocess fallback. Preserve its original fields and units for existing consumers; dashboard reads bytes and separate per-GPU metrics. Map CUDA logical indices only where UUIDs agree. Check against physical NVIDIA devices and compare readings with nvidia-smi. Risk: optional libraries, driver-reported unsupported values or changed visibility; isolate failures by sample and keep CPU access.
- **F3-LNX-02.** Read exposed AMD/Intel kernel DRM attributes with fixture paths. Do not infer physical GPU memory from address apertures or charge graphics memory to RAM totals. Keep ROCm/XPU training marked unavailable unless the current runner can use that backend. Gate: absent DRM and incomplete metrics work; real AMD/Intel verification is separate.
- **F4-WIN-01.** Reuse OS-independent system counters and NVML. Add bounded, cached Windows graphics discovery with CIM hardware inventory and no graphics memory guess from 32-bit AdapterRAM. Test normalized Windows CPU/dedicated/integrated inventory and driver fallback. Gate: fixtures run on Linux; native driver, ARM64, installers, DPI and path tests require Windows.
- **F5-MAC-COM-01.** Cache system_profiler graphics and sysctl CPU information, detect native vs translated architecture, optionally use available native power/thermal APIs. Gate: absent tools/optional libraries leave accurate unavailable metrics.
- **F5-MAC-AS-01.** Build Apple GPU and unified-memory cards from topology, expose PyTorch MPS driver availability and per-job allocations when the active worker can report them. Use only documented OS pressure states; keep GPU activity null when unavailable. Gate: Apple fixtures and worker metadata tests, no fictitious VRAM. Physical MPS job, Retina, battery and packaging remain separate checks.
- **F5-MAC-INTEL-01.** Discover Intel CPU and graphics, read dedicated size only when positively identified from the OS, otherwise show shared or unknown memory. Gate: Mac Intel fixtures never select Apple Silicon or invent a backend.
- **F6-CROSS-01.** Expose queue and last available actual epoch metrics through additive training activity metadata. Report device only when observed, preserve requested value separately, expose recommendations from bounded thresholds or explicitly reported OS pressure. Never switch devices or change jobs. Validate idle/active/queued/failed navigation, reported metrics, remote execution ambiguity and missing inputs. Gate: frontend describes actual job state and retains current training workflows.
- **F7-QA-01.** Run Linux typecheck, lint, Engine tests, frontend production bundle and installer smoke commands. Capture annotated evidence by source and profile. Extend the light Engine contract job to appropriate hosted operating systems if fixtures are portable; it does not certify GPU paths. Write architecture, support and validation documents. Gate: every claim has a command or remains unverified, and the review contains no remote publication.

## Initial capability matrix

| Profile | Existing behavior | Development verification |
| --- | --- | --- |
| Linux x86-64, two RTX 3090 | NVIDIA subprocess, torch CUDA, local training | Physical telemetry available; an ongoing real training run must not be interrupted |
| Linux AMD/Intel, CPU-only | CPU training path; limited graphics inventory | Fixtures and CPU fallback |
| Windows NVIDIA, hybrid, CPU-only | Existing installer and CUDA/CPU config | Fixtures/hosted tests; no physical Windows machine |
| macOS Apple Silicon, including Rosetta | Existing installer and conditional MPS/CPU setting | Fixtures; no physical Apple Silicon |
| macOS Intel | Existing installer and CPU fallback | Fixtures; no physical Intel Mac |
| Remote Engine / offline | Configurable transport; legacy GPU metrics have no host identity | Contract and browser fixtures, no separate physical remote host |

F0 checkpoint complete. Start F1 without touching the active local training process.

## Review checkpoint

F1 passed the normalized schema and fallback gate. F2 combined the four KPI panels, project thumbnail rows, training states, independent chart series and the expanded navigation on one renderer. F3 validated the physical NVIDIA pair with the Engine training already in progress. The Windows and Mac trails share the same renderer and contract, and await native hardware verification. F6 exercised the real CPU worker output and preserved old queue clients. F7 built and launched the Linux package, recorded screenshots and added hosted contract jobs for Windows and macOS. The cross-OS jobs and physical validations remain in the support matrix.

See [Hardware architecture](hardware-architecture.md), [Platform support](platform-support.md) and [Validation](validation.md).
