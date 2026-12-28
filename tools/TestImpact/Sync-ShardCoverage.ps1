<#
.SYNOPSIS
  Deterministically assigns unassigned test classes to auto-shards and verifies strict shard inventory.

.DESCRIPTION
  Wraps TypeImpact --assign-unassigned and --inventory --fail-on-duplicates so new test classes
  outside .github/test-shards.yml are automatically discovered and placed into exactly one
  deterministic shard (via stable FNV-1a 64-bit hashing), while preserving strict inventory
  detection (zero unsharded classes, zero duplicate classes across shards).

  Usage:
    pwsh tools/TestImpact/Sync-ShardCoverage.ps1 -Mode Check
    pwsh tools/TestImpact/Sync-ShardCoverage.ps1 -Mode Generate -OutFile auto-shards.json
#>
[CmdletBinding()]
param(
    [ValidateSet('Check', 'Generate')]
    [string] $Mode = 'Check',
    [string] $Repository = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path,
    [int] $AutoShardCount = 2,
    [string] $AutoShardPrefix = 'AutoAssigned - ',
    [string] $OutFile = 'shard-coverage-plan.json',
    [switch] $FailOnDuplicates
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$manifest = Join-Path ([IO.Path]::GetTempPath()) "sync-shard-coverage-$([Guid]::NewGuid().ToString('N')).json"
try {
    $all = @(yq -o=json -I=0 '.shard' (Join-Path $Repository '.github/test-shards.yml') | ConvertFrom-Json)
    if ($all.Count -eq 0) { throw 'test-shards.yml yielded no shards' }
    ConvertTo-Json -InputObject @($all) -Depth 6 | Set-Content -LiteralPath $manifest -Encoding utf8

    $tool = Join-Path $Repository 'tools/TestImpact/TypeImpact/TypeImpact.csproj'
    & dotnet build $tool -c Release --nologo -v quiet
    if ($LASTEXITCODE -ne 0) { throw "building TypeImpact failed (exit $LASTEXITCODE)" }

    $baseArgs = @(
        '--repo', $Repository,
        '--bin', (Join-Path $Repository 'tests/AiDotNet.Tests/bin/Release/net10.0'),
        '--project', 'tests/AiDotNet.Tests/AiDotNetTests.csproj=AiDotNetTests'
    )
    $serving = Join-Path $Repository 'tests/AiDotNet.Serving.Tests/bin/Release/net10.0'
    if (Test-Path -LiteralPath $serving) {
        $baseArgs += @('--bin', $serving, '--project', 'tests/AiDotNet.Serving.Tests/AiDotNet.Serving.Tests.csproj=AiDotNet.Serving.Tests')
    }
    $baseArgs += @(
        '--excluded-category', 'HeavyTimeout',
        '--excluded-category', 'ModelPerformanceCensus',
        '--excluded-category', 'PaperFidelity',
        '--shards', $manifest
    )

    if ($Mode -eq 'Check') {
        $checkArgs = @('--inventory') + $baseArgs + @('--out', $OutFile)
        if ($FailOnDuplicates) { $checkArgs += '--fail-on-duplicates' }
        & dotnet run --project $tool -c Release --no-build -- @checkArgs
        exit $LASTEXITCODE
    }

    $genArgs = @('--assign-unassigned', '--auto-shard-count', "$AutoShardCount", '--auto-shard-prefix', $AutoShardPrefix) +
        $baseArgs + @('--out', $OutFile)
    & dotnet run --project $tool -c Release --no-build -- @genArgs
    exit $LASTEXITCODE
}
finally {
    Remove-Item -LiteralPath $manifest -Force -ErrorAction SilentlyContinue
}
