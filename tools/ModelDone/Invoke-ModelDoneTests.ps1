<#
.SYNOPSIS
    Runs every test the model records rest on, leaving results for Update-ModelRecords.ps1.

.DESCRIPTION
    Run Category=ModelDone first. Its inventory selects the generated option tests even before a model has a
    committed record. Run those tests, the options of all previously recorded models and the paper-defaults tests.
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
if (Get-ChildItem -LiteralPath $results -File -Recurse | Where-Object { $_.Extension -in '.trx', '.jsonl' }) {
    throw "Use a fresh results directory. $results already contains test evidence."
}
$env:AIDOTNET_PAPER_FIDELITY_RESULTS = $results

function Invoke-ModelTests([string] $Name, [string] $Filter) {
    & dotnet test $Project -c Release --framework $Framework --no-build --no-restore --filter $Filter `
        --blame-hang --blame-hang-timeout 60m --blame-hang-dump-type none `
        --logger "trx;LogFileName=$Name.trx" --logger 'console;verbosity=normal' --results-directory $results
    if ($LASTEXITCODE -ne 0) { $script:failed = $true }
}

$failed = $false
Invoke-ModelTests 'model-done' 'Category=ModelDone'

# The model snapshots above prove prediction and fresh training. Exercise a real interruption separately
# so an ordinary reload cannot count as preserving optimizer moments or the dropout stream.
Invoke-ModelTests 'checkpoint-resume' 'FullyQualifiedName~StreamingStepTrainingTests.StoppedAndResumedRun_|FullyQualifiedName~StreamingDistributedEnablersTests.Resume_WithDropout_DrawsTheUninterruptedRunsMasks'
$resume = [xml] [IO.File]::ReadAllText((Join-Path $results 'checkpoint-resume.trx'))
$passed = @($resume.GetElementsByTagName('UnitTestResult') | Where-Object { $_.GetAttribute('outcome') -ceq 'Passed' } |
    ForEach-Object { $_.GetAttribute('testName') })
foreach ($case in @(
    'StreamingStepTrainingTests.StoppedAndResumedRun_MatchesUninterruptedRun',
    'StreamingStepTrainingTests.StoppedAndResumedRun_OnTheFusedPath_ContinuesTheOptimizerExactly',
    'StreamingDistributedEnablersTests.Resume_WithDropout_DrawsTheUninterruptedRunsMasks(worldSize: 1)',
    'StreamingDistributedEnablersTests.Resume_WithDropout_DrawsTheUninterruptedRunsMasks(worldSize: 2)'
)) {
    if (-not ($passed | Where-Object { $_.EndsWith(".$case", [StringComparison]::Ordinal) })) {
        Write-Host "::error title=Checkpoint resume::$case missing or did not pass"
        $failed = $true
    }
}

# The same test must run when a record is first generated and when CI subsequently verifies that record.
$models = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($file in (Get-ChildItem -LiteralPath $results -File -Recurse -Filter '*.jsonl')) {
    foreach ($line in [IO.File]::ReadLines($file.FullName)) {
        if (-not $line.Trim()) { continue }
        $row = $line | ConvertFrom-Json
        if ($row.check -cin 'ModelDoneInventory', 'ModelDone') { [void] $models.Add($row.model) }
    }
}
if ($models.Count -eq 0) { throw 'The ModelDone tests did not produce a model inventory.' }
if (Test-Path -LiteralPath $RecordDirectory) {
    foreach ($file in (Get-ChildItem -LiteralPath $RecordDirectory -File -Filter '*.json')) {
        [void] $models.Add((Get-Content -Raw -LiteralPath $file.FullName | ConvertFrom-Json).model)
    }
}
$classes = @('GeneratedPaperDefaultsTests')
foreach ($model in ($models | Sort-Object -CaseSensitive)) {
    if ($model -cnotmatch '^(?:[\w.]+\.)?(?<class>[\p{L}_]\w*)(?:`\d+)?$') { throw "Invalid model name in test filter: $model" }
    $classes += "$($Matches['class'])Tests"
}
$options = "Category=PaperFidelity&(" + (($classes | ForEach-Object { "FullyQualifiedName~.Generated.$_." }) -join '|') + ')'
Invoke-ModelTests 'options' $options
exit $(if ($failed) { 1 } else { 0 })
