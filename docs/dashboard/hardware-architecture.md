# Hardware architecture

The desktop renderer reads detector and resource capabilities from the configured Engine host. It never detects the renderer's GPU as a substitute for Engine data. The dashboard is read-only. The current system, project and job sources stay independent.

| Concern | Implementation |
| --- | --- |
| Snapshot endpoint | `GET /hardware/snapshot` in `engine/api/endpoints.py`. Pydantic validates schema version 1. |
| Collection | `HardwareCollector` in `engine/services/hardware.py` serializes collection, retains a host sample for four seconds and refreshes static inventory and runtime probes every five minutes. |
| Providers | `hardware_providers.py` isolates Linux DRM, Windows DXGI/CIM, Darwin inventory and native optional Apple readings. `gpu_stats.py` shares NVML samples across the dashboard, existing WebSocket and VRAM queue. |
| Renderer | `useComputeDashboard.ts` polls health, device samples and training from one cancellable loop. Project summaries and capabilities refresh every 30 seconds. Manual refresh retries contract discovery. |
| Presentation | `Dashboard.tsx`, `components/dashboard`, `dashboard.css` and the existing navigation shell. Component selection uses the device memory topology and available metrics. |
| Training | `GET /training/activity` returns the active list, queue and count of other active jobs. A bounded 64 KiB read picks the last complete worker sample. Older Engines use the existing queue endpoint and renderer training events. |

## Snapshot v1

The response includes `schema_version`, `host`, `collected_at` in Unix seconds, `platform`, `cpu`, `memory`, `storage`, `accelerators[]`, `backends[]`, framework versions, optional battery information, host conditions and provider errors. Platform reports OS, version, process and hardware architectures and the Apple Silicon and translated-process indicators.

- Every numeric sample includes `value`, `unit`, `status`, `source` and `scope`. Zero is a real value. Unreadable and unsupported measurements carry a null value. The renderer identifies retained samples as last known if the snapshot or connection fails. Source errors use bounded messages that omit native exception data.
- Units are bytes, percent, watts, Celsius and MHz. The renderer formats byte quantities as MiB or GiB. The legacy GPU heartbeat retains its original MiB fields. NVIDIA allocation and physical inventory stay at device scope.
- Host memory used is total minus available as reported by psutil. Swap, compressor pages and MPS process allocations are separate readings. The unified memory bar uses the physical host total. MPS tensors, Metal driver allocations and the recommended working set are separate observations from the worker. They represent overlapping scopes and have no combined total.
- Accelerators have opaque, host-local identifiers. NVML and PyTorch are joined through UUID when available to obtain logical CUDA indices. The UI can display a physical adapter with no logical index. The UUID stays inside the Engine.
- The compute KPI is an arithmetic mean of available GPU utilization samples. Without GPU utilization it uses available CPU utilization and labels the source. The CPU, GPU and memory lines remain independent series.
- Backend listings report capability of the installed Engine runtime. Available means the framework can expose that backend for the named operation. The individual model, precision and operators still govern execution. Job telemetry carries the observed device separately from the job's requested device. CUDA worker numbers are relative to its visibility mask.
- The history is in-memory and bounded to 730 samples. It ages out with the session. The chart shows the actual sampled span, makes uncollected periods unavailable, uses null gaps during interruptions and keeps connections to previous data through reconnects.

## Provider behavior

- NVIDIA on Linux and Windows uses optional Python NVML bindings. If the bindings or library cannot initialize, a bounded `nvidia-smi` query supplies supported counters. A driver is a runtime prerequisite for NVIDIA readings. [NVIDIA NVML](https://developer.nvidia.com/management-library-nvml)
- Linux probes DRM read-only. AMD utilization and exposed device memory heaps are supported when kernel attributes are present. A heap can belong to an integrated device, so the UI uses a neutral device-memory label when physical topology is uncertain. Intel memory is labeled only when driver attributes establish its category. [Linux AMDGPU driver documentation](https://www.kernel.org/doc/html/v5.1/gpu/amdgpu.html)
- Windows discovers adapters using DXGI 1.1 and distinguishes reported dedicated video bytes from shared system memory. CIM is an inventory fallback. Its AdapterRAM value is excluded. Some adapters expose only inventory or some NVML counters. [DXGI adapter description](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_adapter_desc1)
- macOS caches inventory from `sysctl` and `system_profiler`. Apple Silicon uses unified memory, including when the Engine runs under Rosetta. Macs Intel can show shared, dedicated or unknown graphics memory. GPU utilization and power are unavailable when no supported unprivileged reading exists. Apple host pressure and compression are read independently. Foundation readings for thermal state and Low Power Mode are optional if PyObjC is already available. [Apple Rosetta detection](https://developer.apple.com/documentation/Apple-Silicon/about-the-rosetta-translation-environment?changes=_9_5) · [Apple ProcessInfo](https://developer.apple.com/documentation/Foundation/ProcessInfo?changes=_1_5)
- MPS allocation reports use PyTorch's process APIs. The Engine API process does not sample allocations for another worker. The renderer reports the active worker's backend even when it differs from the system's preferred or available backend. Per-operation fallback to CPU is governed by the existing training runtime and cannot be inferred from allocation totals. [PyTorch MPS](https://docs.pytorch.org/docs/stable/mps.html)
- The Engine runtime installs psutil through its normal requirements. NVIDIA bindings and PyObjC are optional. The providers do not install drivers or request elevated privileges.

## Recommendations and compatibility

Operating-system pressure and thermal warnings require the corresponding native status. The workspace free-space hint requires both less than 5% free and less than 10 GiB free. Adjust the absolute floor at renderer build time with `VITE_WORKSPACE_FREE_WARN_GIB`. Ordinary GPU utilization during training is an activity signal. Hints do not modify jobs.

The Engine keeps the existing `/projects`, `/capabilities`, `/training/queue` and WebSocket contracts. The dashboard can use legacy GPU readings and training state while an older Engine is active. The versioned endpoint is required for CPU, memory, power, host identity and advanced job metadata. Device polling and project analytics make no changes to workspace schema or annotations.
