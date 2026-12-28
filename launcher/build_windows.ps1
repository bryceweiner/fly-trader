# Build Windows executable for fly-trader Launcher.
# Set WINDOWS_SIGN_PFX_PATH and WINDOWS_SIGN_PFX_PASSWORD (and optionally WINDOWS_SIGN_REQUIRE=1) to Authenticode-sign.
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

$exePath = Join-Path (Get-Location) 'dist\fly-trader-launcher.exe'
$pfxPath = $env:WINDOWS_SIGN_PFX_PATH
$pfxPass = $env:WINDOWS_SIGN_PFX_PASSWORD
if ($pfxPath -and $pfxPass) {
    $signtool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin" -Recurse -Filter signtool.exe -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match 'x64' } | Sort-Object FullName -Descending | Select-Object -First 1
    if (-not $signtool) { throw "signtool.exe not found (install Windows 10/11 SDK)." }
    & $signtool.FullName sign /f $pfxPath /p $pfxPass /fd SHA256 /tr "https://timestamp.digicert.com" /td SHA256 $exePath
    if ($LASTEXITCODE -ne 0) { throw "signtool sign failed ($LASTEXITCODE)" }
    & $signtool.FullName verify /pa $exePath
    if ($LASTEXITCODE -ne 0) { throw "signtool verify failed ($LASTEXITCODE)" }
    Write-Host "Built and Authenticode-signed executable at: $exePath"
} elseif ($env:WINDOWS_SIGN_REQUIRE -eq "1") {
    throw "WINDOWS_SIGN_REQUIRE=1 but WINDOWS_SIGN_PFX_PATH or WINDOWS_SIGN_PFX_PASSWORD is missing."
} else {
    Write-Host "Built unsigned executable at: $exePath"
}
