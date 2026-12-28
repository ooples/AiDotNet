<#
.SYNOPSIS
  Deterministically assigns unassigned test classes/methods to auto-shards and verifies strict shard inventory.

.DESCRIPTION
  Wraps TypeImpact --assign-unassigned and --inventory so new test classes or methods outside
  .github/test-shards.yml are automatically discovered and placed into exactly one deterministic
  shard (via stable FNV-1a 64-bit hashing), while preserving strict inventory detection (zero
  unsharded tests, zero duplicate tests across shards, globally unique shard names).

  Duplicate detection is ON by default; pass -AllowDuplicates only to explicitly opt out.
  In Generate mode, the generated YAML/JSON manifest is immediately re-validated through the
  same consumer parsing path (yq '.shard') and strict --inventory check.

  Usage:
    pwsh tools/TestImpact/Sync-ShardCoverage.ps1 -Mode Check
    pwsh tools/TestImpact/Sync-ShardCoverage.ps1 -Mode Generate -OutFile .github/test-shards.yml
#>
[CmdletBinding()]
param(
    [ValidateSet('Check', 'Generate')]
    [string] $Mode = 'Check',
    [string] $Repository = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path,
    [int] $AutoShardCount = 2,
    [string] $AutoShardPrefix = 'AutoAssigned - ',
    [string] $OutFile = '',
    [switch] $AllowDuplicates,
    [switch] $FailOnDuplicates
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($OutFile)) {
    $OutFile = if ($Mode -eq 'Check') { 'shard-inventory.json' } else { 'test-shards.generated.yml' }
}

$manifest = Join-Path ([IO.Path]::GetTempPath()) "sync-shard-coverage-$([Guid]::NewGuid().ToString('N')).json"
$verifyManifest = Join-Path ([IO.Path]::GetTempPath()) "sync-shard-verify-$([Guid]::NewGuid().ToString('N')).json"
$verifyOut = Join-Path ([IO.Path]::GetTempPath()) "sync-shard-verify-out-$([Guid]::NewGuid().ToString('N')).json"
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
        '--excluded-category', 'PaperFidelity'
    )

    if ($Mode -eq 'Check') {
        $checkArgs = @('--inventory') + $baseArgs + @('--shards', $manifest, '--out', $OutFile)
        if ($AllowDuplicates -and -not $FailOnDuplicates) { $checkArgs += '--allow-duplicates' }
        & dotnet run --project $tool -c Release --no-build -- @checkArgs
        exit $LASTEXITCODE
    }

    $genArgs = @('--assign-unassigned', '--auto-shard-count', "$AutoShardCount", '--auto-shard-prefix', $AutoShardPrefix) +
        $baseArgs + @('--shards', $manifest, '--out', $OutFile)
    & dotnet run --project $tool -c Release --no-build -- @genArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # Immediately re-validate the generated output through the exact consumer parsing path.
    if ($OutFile -match '\.ya?ml$') {
        $generated = @(yq -o=json -I=0 '.shard' $OutFile | ConvertFrom-Json)
        if ($generated.Count -eq 0) { throw "generated YAML '$OutFile' yielded no shards under '.shard'" }
        ConvertTo-Json -InputObject @($generated) -Depth 6 | Set-Content -LiteralPath $verifyManifest -Encoding utf8
        $shardsToVerify = $verifyManifest
    }
    else {
        $shardsToVerify = $OutFile
    }

    $verifyArgs = @('--inventory') + $baseArgs + @('--shards', $shardsToVerify, '--out', $verifyOut)
    & dotnet run --project $tool -c Release --no-build -- @verifyArgs
    exit $LASTEXITCODE
}
finally {
    Remove-Item -LiteralPath $manifest -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $verifyManifest -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $verifyOut -Force -ErrorAction SilentlyContinue
}
