# One-shot Windows environment bootstrap for the AI-SEC basic-problem work.
# Creates .venv (Python 3.11 via uv) with CUDA 12.1 PyTorch and the rest of requirements.txt.
# Uses China mirrors (NJU for PyTorch wheels, Tsinghua for PyPI) because download.pytorch.org
# is slow from this network.
param(
    [string]$TorchIndex = 'https://mirrors.nju.edu.cn/pytorch/whl/cu121',
    [string]$PyPiIndex = 'https://pypi.tuna.tsinghua.edu.cn/simple'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot          # <repo root>
Set-Location $root

$env:UV_CACHE_DIR = Join-Path $root '.cache\uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.cache\python'
New-Item -ItemType Directory -Force -Path $env:UV_CACHE_DIR, $env:UV_PYTHON_INSTALL_DIR | Out-Null

if (-not (Test-Path (Join-Path $root '.venv\Scripts\python.exe'))) {
    Write-Host '== creating .venv with Python 3.11 =='
    uv venv --python 3.11 .venv
    if ($LASTEXITCODE -ne 0) { throw "uv venv failed with exit code $LASTEXITCODE" }
}

$py = Join-Path $root '.venv\Scripts\python.exe'

Write-Host "== installing CUDA 12.1 PyTorch from $TorchIndex =="
uv pip install --python $py `
    --index-url $TorchIndex `
    --extra-index-url $PyPiIndex `
    --index-strategy unsafe-best-match `
    'torch==2.5.1+cu121' 'torchvision==0.20.1+cu121'
if ($LASTEXITCODE -ne 0) { throw "torch install failed with exit code $LASTEXITCODE" }

$rest = @(
    'numpy==1.26.4'
    'pandas>=1.5'
    'matplotlib>=3.6'
    'scikit-learn==1.6.1'
    'scipy==1.15.1'
    'pillow>=9.0'
    'gymnasium>=0.29'
    'tensorboard>=2.14'
    'transformers==4.46.3'
)
Write-Host "== installing remaining requirements from $PyPiIndex =="
uv pip install --python $py --index-url $PyPiIndex @rest
if ($LASTEXITCODE -ne 0) { throw "requirements install failed with exit code $LASTEXITCODE" }

Write-Host '== verifying =='
& $py -c "import torch, torchvision, transformers, numpy, sklearn; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA'); print('torchvision', torchvision.__version__); print('transformers', transformers.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'import verification failed' }
Write-Host 'SETUP OK'
