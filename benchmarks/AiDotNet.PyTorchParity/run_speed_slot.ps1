# Measures models in a reserved slot on the RTX 3090 Ti (speed_slot.py). Run it from the repository root.
param(
    [Parameter(Mandatory)] [string[]] $Models,
    [Parameter(Mandatory)] [int] $Minutes,
    [Parameter(Mandatory)] [int] $ClockMhz,
    [Parameter(Mandatory)] [string] $HoldFile,
    [Parameter(Mandatory)] [string] $Output,
    [string] $Python = $env:MATRIX_PYTHON
)
$ErrorActionPreference = 'Stop'
$cards = @(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | ConvertFrom-Csv -Header Name, Uuid | Where-Object { $_.Name.Trim() -ceq 'NVIDIA GeForce RTX 3090 Ti' })
if ($cards.Count -ne 1) { throw 'Expected exactly one RTX 3090 Ti.' }
$env:CUDA_VISIBLE_DEVICES = $cards[0].Uuid.Trim()
$env:PATH = (Split-Path $Python) + [IO.Path]::PathSeparator + $env:PATH
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio x64 C++ tools are required by torch.compile.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
& $Python (Join-Path $PSScriptRoot 'speed_slot.py') --models @Models --minutes $Minutes --clock $ClockMhz --hold-file $HoldFile --output $Output
exit $LASTEXITCODE
