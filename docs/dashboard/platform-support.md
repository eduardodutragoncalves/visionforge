# Platform support

The labels below describe evidence for this dashboard change. Capability on a particular machine also depends on drivers, runtime builds and the selected model.

| OS / profile | Implemented readings and rendering | Runtime shown | Evidence |
| --- | --- | --- | --- |
| Linux x86-64, two dedicated NVIDIA GPUs | NVML usage, VRAM, temperature, power, fan and clock when exposed; host CPU/RAM/disk | PyTorch CUDA capability, worker and queue state | **Verified on physical hardware** for inventory/telemetry and existing training observation |
| Linux single NVIDIA and ARM64 NVIDIA | Same adapter-based collection; device count is dynamic | CUDA where runtime accepts the device | **Implemented, pending physical verification** for the individual profiles |
| Linux AMD/Intel DRM and shared graphics | Driver-exposed activity, heaps and sensors; shared/unknown when appropriate | CPU; ROCm detected by the current Torch runtime is identified separately as operation support unverified | **Verified by automated/contract tests only** |
| Linux CPU-only | CPU, RAM, workspace disk, optional battery; unavailable GPU fields are omitted | CPU with usable Torch and Ultralytics | **Verified by automated/contract tests only** for CPU-only hardware inventory |
| Windows x86-64/ARM64, NVIDIA dedicated | DXGI inventory plus NVML dedicated telemetry; CIM/Smi fallback where available | Same CUDA capability probe | **Implemented, pending physical verification**; renderer dedicated fixture passed |
| Windows hybrid, Intel iGPU, AMD or CPU-only | DXGI topology and dedicated size, shared memory distinguished; no whole-device activity claim for unsupported sources | CPU or framework-probed CUDA | **Implemented, pending physical verification**; shared/CPU renderer and CIM contract fixtures passed |
| macOS ARM64, Apple Silicon and Rosetta | Unified RAM, swap, compression, native pressure when exposed, optional battery and thermal state | MPS availability, observed MPS/CPU device and optional worker allocation fields | **Implemented, pending physical verification**; Apple profile and MPS allocation tests passed |
| macOS Intel x86-64 | Distinct CPU/graphics inventory; dedicated size only from usable metadata, shared memory kept separate | CPU or available MPS capability from PyTorch probe | **Implemented, pending physical verification**; Intel renderer/contract tests passed |
| Remote Engine | Host identity and counters from configured Engine endpoint; stale states in renderer | Backend from worker samples; job target kept separate | **Verified by automated/contract tests only**; no separate OS host used |
| Unavailable or disconnected telemetry | Nulls, last-known indication, independent project loading and retry | Availability and activity marked separately | **Verified by automated/contract tests only** |
| New training runtimes, Neural Engine training, DirectML/XPU, per-op MPS fallback reporting, universal AMD/Intel sensor APIs | No additional integration in this change | None claimed | **Unsupported / not integrated** |

## Native validation checklist

On Linux run the repository's `install-linux.sh` or start the checked-out workspace with `npm run dev` after its existing Engine/Node dependencies are installed. On Windows and macOS use the checked-in `install-windows.ps1` or `install-macos.sh` on the host, using checkout-local runtime resolution. Use a scratch workspace if sampling a test job. Physical validation works with the default Engine bound to loopback.

1. Compare `GET /hardware/snapshot` with the system's own inventory. On NVIDIA compare usage, power and total VRAM with `nvidia-smi`, allowing differences between sample times. On Windows use Task Manager GPU and system memory to confirm DXGI reports the expected dedicated and shared classes. On Mac use About This Mac and Activity Monitor to check architecture and system memory. Verify pressure against a native source when the OS exposes it.
2. For Apple Silicon inspect both a native ARM64 Python Engine and a translated process when installed. Check the host and process architecture labels. Run a small supported MPS job and then a CPU job. Verify the worker's backend is separate from MPS availability, and inspect the three memory readings without summing them.
3. Confirm 0% and unavailable remain visibly different. Compare the real chart after collecting samples. Disconnect/reconnect a test Engine. Check the 5-minute selector and unavailable longer windows.
4. Use an empty test project and an imported dataset with Unicode, spaces and valid native paths. Open dataset ingestion, labeling, training setup, completed details and a small job. Verify cancellation and recovery in a scratch job. Test Ctrl/Command, macOS folder permissions and Retina, and Windows at 100%, 125% and 150% scale. Installer scripts and hardware validation must run separately for each native architecture.
5. Run the dashboard contract tests from CI and repeat the browser script documented in [Validation](validation.md). CI verifies the contract on supported hosted OS runners. It does not certify a specific GPU or installer.

The existing runtime installers remain the distribution path. The Linux unpacked Electron artifact is a local build and expects a normally provisioned Engine. Windows/macOS integration and signing/notarization require native validation.
