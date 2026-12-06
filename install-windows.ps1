# VisionForge launcher for Windows PowerShell 5.1 and newer.
# Node and the Python environment are managed by the shared installer.
$installer = Join-Path $PSScriptRoot 'scripts\install_visionforge.py'
if (-not (Test-Path -LiteralPath $installer -PathType Leaf)) {
    [Console]::Error.WriteLine('VisionForge installer files are incomplete. Extract the full archive, then retry.')
    exit 1
}

# Do not let the Python install manager download a runtime as a side effect of discovery.
$previousAutoInstall = [Environment]::GetEnvironmentVariable('PYTHON_MANAGER_AUTOMATIC_INSTALL', 'Process')
$env:PYTHON_MANAGER_AUTOMATIC_INSTALL = 'false'

$exitCode = 1
$pythonPath = $null
$pythonFlags = @()
try {
    $probe = 'import sys, venv; sys.exit(0 if sys.version_info >= (3, 10) else 1)'
    foreach ($name in @('py.exe', 'python.exe', 'python3.exe')) {
        $flags = @()
        if ($name -eq 'py.exe') { $flags = @('-3') }
        foreach ($candidate in @(Get-Command -Name $name -CommandType Application -All -ErrorAction SilentlyContinue)) {
            $path = $candidate.Source
            # Windows includes python.exe/python3.exe Store shortcuts even when Python
            # is absent. Discover a real Store-managed runtime through py.exe instead.
            if ($name -ne 'py.exe' -and $path -match '\\Microsoft\\WindowsApps\\python3?\.exe$') { continue }
            try {
                & $path @flags -E -c $probe *> $null
                if ($LASTEXITCODE -eq 0) {
                    $pythonPath = $path
                    $pythonFlags = $flags
                    break
                }
            } catch {
                # A broken launcher must not prevent probing the next executable.
                continue
            }
        }
        if ($pythonPath) { break }
    }
    if ($pythonPath) {
        & $pythonPath @pythonFlags -E $installer @args
        $exitCode = $LASTEXITCODE
    } else {
        [Console]::Error.WriteLine('Python 3.10+ with venv was not found. Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/, make it available through py or PATH, reopen the terminal, and run this installer again. No system packages were changed.')
    }
} finally {
    [Environment]::SetEnvironmentVariable('PYTHON_MANAGER_AUTOMATIC_INSTALL', $previousAutoInstall, 'Process')
}
exit $exitCode
