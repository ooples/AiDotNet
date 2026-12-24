# Creates the benchmark's Python environment for one job of speed-receipts.yml and selects the RTX 3090 Ti.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$venv = Join-Path $env:RUNNER_TEMP "speed-$env:GITHUB_RUN_ID-$env:GITHUB_RUN_ATTEMPT"
python -m venv $venv
$python = Join-Path $venv 'Scripts/python.exe'
& $python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
& $python -m pip install psutil==7.2.2 numpy==2.5.4 triton-windows==3.9.0.post30 transformers==5.24.1
$cards = @(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | ConvertFrom-Csv -Header Name, Uuid | Where-Object { $_.Name.Trim() -ceq 'NVIDIA GeForce RTX 3090 Ti' })
if ($cards.Count -ne 1) { throw 'Expected exactly one RTX 3090 Ti.' }
"MATRIX_PYTHON=$python" >> $env:GITHUB_ENV
"CUDA_VISIBLE_DEVICES=$($cards[0].Uuid.Trim())" >> $env:GITHUB_ENV
