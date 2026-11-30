[CmdletBinding()]
param([string]$OutputDirectory, [string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $root ('artifacts/ddp-acceptance-' + [guid]::NewGuid().ToString('N'))
}
$out = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $out) { throw "Use a new evidence directory: $out" }
$null = New-Item -ItemType Directory -Path $out

$class = 'AiDotNet.Tests.IntegrationTests.DistributedTraining.MultiProcessGpuDistributedAcceptanceTests'
$exact = 'RankCountInvariant_StreamingGradientsAndWeights_HaveIdenticalBits'
$benchmark = 'Benchmark_TwoProcessTwoGpu_SharedMemoryAndGlooTcp_OutputsRawStopwatchMetrics'
$methods = @(
    $exact,
    'RankCountInvariant_AdamCheckpointResumesExactlyInBothDirections',
    'TwoProcess_CpuDeterministicAndTwoGpuStreaming_ReproducesSingleProcessRun',
    'TwoProcess_CrossWorldSizeCheckpointResume_OnRealGpus_MatchesUninterruptedRun',
    'TwoProcess_SequentialMultiCheckpointGpuSaveStepSaveResume_MatchesUninterruptedRun',
    'MidRunRankKill_Rank0DetectsDeadPeerPidQuicklyAndResumesCleanlyToMaxSteps',
    'TwoProcessDdp_CompiledUpdate_MatchesEagerDdpAndOneProcess',
    'TwoProcessDdp_CompiledUpdate_TailStepWithAnEmptyRank_FailsOnBothRanks',
    'TwoProcessDdp_CompiledUpdateWithMixedPrecision_MatchesOneProcessMixedPrecision',
    $benchmark
)
$vars = @{
    AIDOTNET_DDP_EXACT_TARGET = 'gpu'
    AIDOTNET_DDP_ACCEPTANCE_OUT = $out
    AIDOTNET_DIST_BENCH_FULL = '1'
    AIDOTNET_DIST_BENCH_OUT = (Join-Path $out 'aidotnet-benchmark.json')
    AIDOTNET_DIST_BENCH_FIXTURES = (Join-Path $out 'benchmark-fixtures')
    AIDOTNET_DIST_BENCH_CONTROL_ONLY = '0'
    AIDOTNET_DIST_BENCH_DISABLE_FUSED = '0'
}
$old = @{}
$ledger = [ordered]@{
    status = 'failed'; commit = $null; devices = @(); methods = $methods
    scope = 'AiDotNet worker acceptance and PyTorch DDP/Gloo comparison'
    pytorchComparison = 'pending'
    startedUtc = [DateTime]::UtcNow.ToString('o'); results = @(); error = $null
}
try {
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) { throw 'This acceptance run requires Windows.' }
    $gpuRows = @(& nvidia-smi --query-gpu=pci.bus_id,uuid,name,driver_version --format=csv,noheader)
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi device inventory failed.' }
    $gpus = @($gpuRows | ConvertFrom-Csv -Header Bus,Uuid,Name,Driver | Sort-Object Bus)
    $ledger.devices = $gpus
    if ($gpus.Count -lt 2 -or -not $gpus[0].Uuid.Trim().StartsWith('GPU-') -or
        -not $gpus[1].Uuid.Trim().StartsWith('GPU-') -or $gpus[0].Uuid.Trim() -eq $gpus[1].Uuid.Trim()) {
        throw 'Two distinct physical CUDA GPUs in PCI bus order are required.'
    }
    $vars.AIDOTNET_TEST_DDP_GPU = $gpus[0].Uuid.Trim()
    foreach ($key in $vars.Keys) {
        $old[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $vars[$key])
    }
    $ledger.commit = (& git -C $root rev-parse HEAD)
    if ($LASTEXITCODE -ne 0) { throw 'Cannot identify the tested commit.' }
    $ledger.workingTree = @(& git -C $root status --porcelain)
    $ledger.dotnet = @(& dotnet --info)
    if ($LASTEXITCODE -ne 0) { throw 'Cannot identify the .NET SDK.' }
    $filter = ($methods | ForEach-Object { "FullyQualifiedName=$class.$_" }) -join '|'
    $project = Join-Path $root 'tests/AiDotNet.Tests/AiDotNetTests.csproj'
    & dotnet test $project -c Release -f net10.0 --filter $filter --results-directory $out --logger 'trx;LogFileName=workers.trx' |
        Tee-Object -FilePath (Join-Path $out 'dotnet-test.log')
    $testExit = $LASTEXITCODE
    $trx = [xml](Get-Content -Raw -LiteralPath (Join-Path $out 'workers.trx'))
    $results = @($trx.TestRun.Results.UnitTestResult)
    $ledger.results = @($results | ForEach-Object { [ordered]@{ name = $_.testName; outcome = $_.outcome } })
    foreach ($method in $methods) {
        $rows = @($results | Where-Object { $_.testName -match [regex]::Escape("$class.$method") })
        $expected = if ($method -eq $exact) { 4 } else { 1 }
        if ($rows.Count -ne $expected) { throw "Expected $expected result(s) for $method; found $($rows.Count)." }
        if ($method -eq $exact) {
            foreach ($transport in 'SharedMemory','GlooTcp') {
                foreach ($shard in 7,8) {
                    if (@($rows | Where-Object { $_.testName -match $transport -and $_.testName -match "firstShard: $shard," }).Count -ne 1) {
                        throw "Missing $transport strict result with first shard $shard."
                    }
                }
            }
        }
    }
    if ($testExit -ne 0 -or @($results | Where-Object outcome -ne 'Passed').Count -gt 0) {
        throw "A selected worker test failed or skipped. Inspect workers.trx and the raw worker JSON under $out."
    }
    $bench = Get-Content $vars.AIDOTNET_DIST_BENCH_OUT -Raw | ConvertFrom-Json
    if (@($bench.runs).Count -ne 8) { throw 'The complete eight-arm performance ledger is required.' }
    foreach ($backend in 'GlooTcp','SharedMemory') {
        foreach ($batch in '32/32','16/48') {
            foreach ($cap in 8MB,25MB) {
                $arm = @($bench.runs | Where-Object { $_.backend -eq $backend -and
                    ($_.batch_per_rank -join '/') -eq $batch -and $_.bucket_size_bytes -eq $cap })
                if ($arm.Count -ne 1) { throw "Expected one $backend arm with batch $batch and bucket size $cap." }
            }
        }
    }
    foreach ($run in $bench.runs) {
        foreach ($rank in 0,1) {
            $records = @($run."raw_rank$rank")
            if (($records.Seed -join ',') -ne '101,202,303') { throw "Missing seeds for $($run.label), rank $rank." }
            foreach ($rec in $records) {
                foreach ($metric in 'StepMs','CommMs','ExposedCommMs','CommShare','ThroughputSamplesPerSec') {
                    if (@($rec.$metric).Count -ne 30) { throw "Incomplete $metric in $($run.label), rank $rank, seed $($rec.Seed)." }
                }
            }
        }
    }
    $comparator = Join-Path $root 'benchmarks/AiDotNet.PyTorchParity/pytorch/bench_pytorch_ddp_gloo.py'
    $pytorchOut = Join-Path $out 'pytorch-benchmark.json'
    $old['CUDA_VISIBLE_DEVICES'] = [Environment]::GetEnvironmentVariable('CUDA_VISIBLE_DEVICES')
    $env:CUDA_VISIBLE_DEVICES = $gpus[0].Uuid.Trim() + ',' + $gpus[1].Uuid.Trim()
    & $Python $comparator --device cuda --fixtures $vars.AIDOTNET_DIST_BENCH_FIXTURES --aidotnet-ledger $vars.AIDOTNET_DIST_BENCH_OUT --out $pytorchOut
    if ($LASTEXITCODE -ne 0) { throw "PyTorch DDP/Gloo comparison failed. Inspect $pytorchOut." }
    $paired = Get-Content -Raw -LiteralPath $pytorchOut | ConvertFrom-Json
    if ($paired.status -ne 'measured' -or $paired.device -ne 'cuda' -or $paired.backend -ne 'gloo' -or
        $paired.world_size -ne 2 -or @($paired.runs).Count -ne 4) {
        throw 'The PyTorch ledger must contain four measured two-GPU Gloo arms.'
    }
    foreach ($arm in ($bench.runs | Where-Object backend -eq 'GlooTcp')) {
        $matched = @($paired.runs | Where-Object { ($_.batch_per_rank -join '/') -eq ($arm.batch_per_rank -join '/') -and
            $_.bucket_size_bytes -eq $arm.bucket_size_bytes -and $_.label -eq $arm.label })
        if ($matched.Count -ne 1 -or $matched[0].throughput_ratio_pytorch_over_aidotnet -le 0 -or
            @($matched[0].paired_loss).Count -ne 12 -or @($matched[0].paired_loss | Where-Object { $_.passed -ne $true }).Count -gt 0) {
            throw "Missing a paired PyTorch result with passing loss endpoints for $($arm.label)."
        }
    }
    $ledger.pytorchComparison = 'measured'
    $ledger.status = 'passed'
}
catch {
    $ledger.error = $_.Exception.Message
    throw
}
finally {
    $ledger.finishedUtc = [DateTime]::UtcNow.ToString('o')
    $ledger | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $out 'run.json')
    foreach ($key in $old.Keys) { [Environment]::SetEnvironmentVariable($key, $old[$key]) }
    Write-Host "Acceptance evidence: $out"
}
