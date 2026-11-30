# Run from the repository root on the reserved Windows GPU runner.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$clock = [int]$env:SM_CLOCK_MHZ
if ($clock -le 0) { throw 'Select a positive supported graphics clock in MHz.' }
$evidence = New-Item -ItemType Directory -Path 'parity-evidence' -Force
$inventory = nvidia-smi --query-gpu=name,uuid --format=csv,noheader
$inventory | Set-Content "$evidence/gpus.csv"
$cards = @($inventory | ConvertFrom-Csv -Header Name,Uuid | Where-Object { $_.Name.Trim() -eq 'NVIDIA GeForce RTX 3080' })
if ($cards.Count -ne 1) { throw 'Expected exactly one RTX 3080 in nvidia-smi inventory.' }
$uuid = $cards[0].Uuid.Trim()
if ($uuid -notmatch '^GPU-[0-9a-fA-F-]+$') { throw 'Invalid GPU UUID.' }
$env:CUDA_VISIBLE_DEVICES = $uuid
$python = $env:MATRIX_PYTHON
$env:PATH = (Split-Path $python) + [IO.Path]::PathSeparator + $env:PATH
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio x64 C++ tools are required by torch.compile.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
Get-Command cl.exe | Out-Null
& $python -m pip freeze | Set-Content "$evidence/python-packages.txt"
dotnet --info | Set-Content "$evidence/dotnet.txt"
git rev-parse HEAD | Set-Content "$evidence/commit.txt"

Push-Location $PSScriptRoot
try {
    & $python -c 'import os, torch, run_matrix as m; assert torch.cuda.device_count() == 1 and m.benchmark_gpu_id(torch) == os.environ["CUDA_VISIBLE_DEVICES"], "PyTorch and nvidia-smi selected different devices"'
} finally { Pop-Location }

$arguments = @('benchmarks/AiDotNet.PyTorchParity/run_matrix.py', '--models', 'all', '--devices', 'cpu', 'cuda',
               '--launches', '9', '--lock-gpu-clock', "$clock", '--output', 'parity-evidence/matrix')
$start = [Diagnostics.ProcessStartInfo]::new($python)
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
foreach ($argument in $arguments) { $start.ArgumentList.Add($argument) }
$remaining = [long]$env:MATRIX_DEADLINE - [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
if ($remaining -le 0) { throw 'The reserved measurement window has elapsed.' }
$child = [Diagnostics.Process]::Start($start)
try {
    if (!$child.WaitForExit([int]($remaining * 1000))) { throw 'Measurement deadline reached. Partial results retained.' }
    if ($child.ExitCode -ne 0) { throw "Benchmark exited with code $($child.ExitCode)." }
} finally {
    if (!$child.HasExited) {
        $child.Kill($true)
        $child.WaitForExit()
    }
    $child.Dispose()
    # The benchmark normally resets its own lock. Recover a recorded acquisition
    # if the process tree was stopped before it could record a successful reset.
    $protocol = Get-ChildItem "$evidence/matrix/*/protocol.json" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($protocol) {
        $receipt = Get-Content $protocol.FullName -Raw | ConvertFrom-Json
        $lock = @($receipt.clockLocks)[-1]
        $reset = @($receipt.clockResets)[-1]
        if ($lock.sm -and $lock.sm.exitCode -eq 0 -and (!$reset.sm -or $reset.sm.exitCode -ne 0)) {
            nvidia-smi "--id=$uuid" -rgc
        }
    }
}
& $python (Join-Path $PSScriptRoot 'verify_rtx_qualification.py') "$evidence/matrix" $clock
