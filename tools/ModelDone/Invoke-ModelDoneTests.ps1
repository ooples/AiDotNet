<#
.SYNOPSIS
    Runs every test the model records rest on, leaving results for Update-ModelRecords.ps1.

.DESCRIPTION
    That is every Category=ModelDone test, the paper-defaults tests, and the generated option tests of each model that
    has a record. All of them run each time: a change to shared code can break any recorded model.
    Exits 1 when a test failed.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $ResultsDirectory,
    [string] $RecordDirectory = 'verification/',
    [string] $Project = 'tests/AiDotNet.Tests/AiDotNetTests.csproj',
    [string] $Framework = 'net10.0'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $ResultsDirectory | Out-Null
$results = (Resolve-Path -LiteralPath $ResultsDirectory).Path
$env:AIDOTNET_PAPER_FIDELITY_RESULTS = $results

$classes = @('GeneratedPaperDefaultsTests')
if (Test-Path -LiteralPath $RecordDirectory) {
    foreach ($file in (Get-ChildItem -LiteralPath $RecordDirectory -File -Filter '*.json')) {
        $model = (Get-Content -Raw -LiteralPath $file.FullName | ConvertFrom-Json).model
        $classes += "$($model.Split('.')[-1].Split('`')[0])Tests"
    }
}
$options = "Category=PaperFidelity&(" + (($classes | ForEach-Object { "FullyQualifiedName~.Generated.$_." }) -join '|') + ')'

$failed = $false
foreach ($run in @(@{ Name = 'model-done'; Filter = 'Category=ModelDone' }, @{ Name = 'options'; Filter = $options })) {
    & dotnet test $Project -c Release --framework $Framework --no-build --no-restore --filter $run.Filter `
        --blame-hang --blame-hang-timeout 60m --blame-hang-dump-type none `
        --logger "trx;LogFileName=$($run.Name).trx" --logger 'console;verbosity=normal' --results-directory $results
    if ($LASTEXITCODE -ne 0) { $failed = $true }
}
exit $(if ($failed) { 1 } else { 0 })
