param([int]$TrainShards = 3, [double]$SampleHours = 7.5)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $env:UV_CACHE_DIR = Join-Path $PWD '.cache\uv'
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.cache\python'
    uv sync --locked
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    uv run --locked scripts\download_assets.py --train-shards $TrainShards
    if ($LASTEXITCODE -ne 0) { throw 'Asset downloads failed' }
    uv run --locked scripts\verify_models.py
    if ($LASTEXITCODE -ne 0) { throw 'Model verification failed' }
    uv run --locked scripts\prepare_data.py --hours $SampleHours
    if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed' }
} finally {
    Pop-Location
}
