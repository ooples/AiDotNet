<#
.SYNOPSIS
  Fails when a test class in a sharded project is selected by no shard in .github/test-shards.yml.

.DESCRIPTION
  check-shard-coverage.ps1 guards the generated ModelFamily classes only. Hand-written classes had no
  guard, and on 2026-09-30 269 of them matched no shard filter and never ran anywhere. This runs
  TypeImpact --inventory over the assemblies the Build job just produced: every test method is
  evaluated against every shard filter of its project, and a class with a method no filter selects
  (and no deliberately excluded category) fails the step with the clause that assigns it.

  Run it locally after a Release build:
    pwsh tools/TestImpact/Assert-ShardInventory.ps1
#>
[CmdletBinding()]
param(
    [string] $Repository = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path,
    [string] $OutFile = 'shard-inventory.json'
)

$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'Sync-ShardCoverage.ps1') -Mode Check -Repository $Repository -OutFile $OutFile
exit $LASTEXITCODE
