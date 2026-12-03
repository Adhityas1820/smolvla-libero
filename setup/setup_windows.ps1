# One-time setup on a Windows machine (laptop or desktop).
# Creates .venv (Python 3.12) with CUDA PyTorch, LeRobot + SmolVLA, and the LIBERO simulator,
# applies the Windows simulator fixes, then downloads models + dataset into this folder.
#
#   powershell -ExecutionPolicy Bypass -File setup\setup_windows.ps1
#
# .venv is per machine and is NOT synced (see .stignore). Run this once on each PC.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$LeRobotVersion = "0.7.0"
# cu128 wheels run on both RTX 30xx (Ampere) and RTX 50xx (Blackwell, needs CUDA >= 12.8).
$TorchIndex = "https://download.pytorch.org/whl/cu128"

Write-Host "== uv (Python package/env manager)"
python -m pip install --quiet --upgrade uv
if ($LASTEXITCODE -ne 0) { throw "Could not install uv. Is Python on PATH?" }

Write-Host "== .venv with Python 3.12"
if (-not (Test-Path .venv\Scripts\python.exe)) {
    # May print "Missing expected target directory for Python minor version link"; that's a
    # harmless uv shortcut glitch, the interpreter itself is installed.
    python -m uv python install 3.12
    python -m uv venv .venv --python 3.12
    if ($LASTEXITCODE -ne 0) { throw "uv venv failed" }
}
$Py = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "== PyTorch (CUDA 12.8 build)"
python -m uv pip install --python $Py "torch>=2.8,<2.16" "torchvision" --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }

Write-Host "== LeRobot $LeRobotVersion + SmolVLA + LIBERO"
# LeRobot's [libero] extra skips hf-libero on Windows, so it is installed explicitly.
python -m uv pip install --python $Py `
    "lerobot[smolvla,training,dataset]==$LeRobotVersion" `
    "hf-libero>=0.1.5,<0.2.0" scipy glfw imageio imageio-ffmpeg av
if ($LASTEXITCODE -ne 0) { throw "LeRobot install failed" }

Write-Host "== Windows simulator fixes"
& $Py setup\patch_windows.py
if ($LASTEXITCODE -ne 0) { throw "patch failed" }

Write-Host "== Downloading models, dataset, simulator assets (~5 GB, skipped if present)"
& $Py scripts\vla.py download
if ($LASTEXITCODE -ne 0) { throw "download failed" }

Write-Host "== Environment check"
& $Py scripts\vla.py check
Write-Host "`nSetup complete. Next:  .venv\Scripts\python scripts\vla.py sim"
