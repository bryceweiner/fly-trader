# Build an unsigned Windows executable for fly-trader Launcher.
# Code signing (Authenticode / Azure Trusted Signing / OV-EV cert) will be wired at distribution release time.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv venv .venv --python 3.13
    uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
    .venv\Scripts\pyinstaller.exe --clean --noconfirm fly_trader_launcher.spec
} else {
    py -3.13 -m venv .venv
    .venv\Scripts\pip.exe install -e ".[dev]"
    .venv\Scripts\pyinstaller.exe --clean --noconfirm fly_trader_launcher.spec
}

Write-Host "Built unsigned executable at: $(Join-Path (Get-Location) 'dist\fly-trader-launcher.exe')"
