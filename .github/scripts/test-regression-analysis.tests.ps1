$ErrorActionPreference = 'Stop'

$analyzer = Join-Path $PSScriptRoot 'test-regression-analysis.ps1'
$matrixParser = Join-Path $PSScriptRoot 'get-selected-shard-names.ps1'
$retrySelector = Join-Path $PSScriptRoot 'find-pr-new-failures.ps1'
$testRoot = Join-Path ([IO.Path]::GetTempPath()) ("aidotnet-trx-analysis-" + [Guid]::NewGuid().ToString('N'))

function Assert-Equal {
    param($Expected, $Actual, [string] $Because)
    if ($Expected -ne $Actual) {
        throw "Expected '$Expected', got '$Actual': $Because"
    }
}

function Assert-Matches {
    param([string] $Pattern, [string] $Actual, [string] $Because)
    if ($Actual -notmatch $Pattern) {
        throw "Expected '$Actual' to match '$Pattern': $Because"
    }
}

function Write-SyntheticShard {
    param(
        [string] $Root,
        [string] $Sha,
        [string] $Name,
        [string] $TestName,
        [ValidateSet('Passed', 'Failed')] [string] $Outcome,
        [int] $Total = 1,
        [int] $Executed = 1,
        [int] $NotExecuted = 0,
        [string] $FileName = 'test-results.trx',
        [string] $ClassName = 'Synthetic.Fixture',
        [string] $RunInfoText = ''
    )

    $slug = $Name -replace '[\\/:*?"<>|\s-]+', '_'
    $directory = Join-Path $Root "coverage-$Sha-$slug/TestResults/$slug"
    New-Item -Path $directory -ItemType Directory -Force | Out-Null
    [PSCustomObject]@{
        shard = $Name
        slug = $slug
        testStepOutcome = if ($Outcome -eq 'Failed') { 'failure' } else { 'success' }
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path (Split-Path $directory -Parent) 'shard-metadata.json') -Encoding utf8

    $failed = if ($Outcome -eq 'Failed') { 1 } else { 0 }
    $errorXml = if ($Outcome -eq 'Failed') {
        '<Output><ErrorInfo><Message>synthetic assertion</Message></ErrorInfo></Output>'
    } else { '' }
    $escapedClassName = [Security.SecurityElement]::Escape($ClassName)
    $escapedTestName = [Security.SecurityElement]::Escape($TestName)
    $escapedRunInfoText = [Security.SecurityElement]::Escape($RunInfoText)
    $runInfosXml = if ($RunInfoText) {
        "<RunInfos><RunInfo outcome=`"Error`"><Text>$escapedRunInfoText</Text></RunInfo></RunInfos>"
    } else { '' }
    $trx = @"
<?xml version="1.0" encoding="utf-8"?>
<TestRun xmlns="http://microsoft.com/schemas/VisualStudio/TeamTest/2010">
  <TestDefinitions>
    <UnitTest name="$escapedTestName" id="test-id">
      <TestMethod className="$escapedClassName" name="$escapedTestName" />
    </UnitTest>
  </TestDefinitions>
  <Results>
    <UnitTestResult executionId="execution-id" testId="test-id" testName="$escapedTestName" outcome="$Outcome">$errorXml</UnitTestResult>
  </Results>
  <ResultSummary outcome="$Outcome">
    <Counters total="$Total" executed="$Executed" passed="$($Executed - $failed)" failed="$failed" notExecuted="$NotExecuted" />
    $runInfosXml
  </ResultSummary>
</TestRun>
"@
    $trx | Set-Content -LiteralPath (Join-Path $directory $FileName) -Encoding utf8
}

function Write-SyntheticMetadataOnlyShard {
    param([string] $Root, [string] $Sha, [string] $Name)

    $slug = $Name -replace '[\\/:*?"<>|\s-]+', '_'
    $directory = Join-Path $Root "coverage-$Sha-$slug/TestResults/$slug"
    New-Item -Path $directory -ItemType Directory -Force | Out-Null
    [PSCustomObject]@{
        shard = $Name
        slug = $slug
        testStepOutcome = 'failure'
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path (Split-Path $directory -Parent) 'shard-metadata.json') -Encoding utf8
}

function Invoke-Git {
    param([string] $Repository, [Parameter(ValueFromRemainingArguments)] [string[]] $Arguments)

    $result = & git -C $Repository @Arguments
    if ($LASTEXITCODE -ne 0) { throw "git $($Arguments -join ' ') failed in $Repository" }
    return $result
}

function Invoke-AnalyzerChild {
    param(
        [string] $Analyzer,
        [string] $CurrentResultsPath,
        [string] $OutputDirectory,
        [string] $CurrentSha,
        [string[]] $ExpectedShardNames,
        [string] $BaselineLedgerPath,
        [string] $BaselineSha,
        [string] $RepositoryPath,
        [switch] $FailOnPolicy
    )

    # pwsh -File cannot faithfully bind multiple command-line tokens to a string[] script
    # parameter. Marshal the array as JSON through the child environment, then invoke the analyzer
    # from inside that isolated process so its intentional `exit 1` cannot end this test runner.
    $env:AIDOTNET_TEST_ANALYZER = $Analyzer
    $env:AIDOTNET_TEST_CURRENT_RESULTS = $CurrentResultsPath
    $env:AIDOTNET_TEST_OUTPUT = $OutputDirectory
    $env:AIDOTNET_TEST_CURRENT_SHA = $CurrentSha
    $env:AIDOTNET_TEST_EXPECTED_SHARDS = $ExpectedShardNames | ConvertTo-Json -Compress
    $env:AIDOTNET_TEST_BASELINE_LEDGER = $BaselineLedgerPath
    $env:AIDOTNET_TEST_BASELINE_SHA = $BaselineSha
    $env:AIDOTNET_TEST_REPOSITORY = $RepositoryPath
    $env:AIDOTNET_TEST_FAIL_ON_POLICY = if ($FailOnPolicy) { '1' } else { '0' }

    try {
        $childScript = @'
$arguments = @{
    CurrentResultsPath = $env:AIDOTNET_TEST_CURRENT_RESULTS
    OutputDirectory = $env:AIDOTNET_TEST_OUTPUT
    CurrentSha = $env:AIDOTNET_TEST_CURRENT_SHA
    ExpectedShardNames = @($env:AIDOTNET_TEST_EXPECTED_SHARDS | ConvertFrom-Json)
}
if (-not [string]::IsNullOrWhiteSpace($env:AIDOTNET_TEST_BASELINE_LEDGER)) {
    $arguments.BaselineLedgerPath = $env:AIDOTNET_TEST_BASELINE_LEDGER
}
if (-not [string]::IsNullOrWhiteSpace($env:AIDOTNET_TEST_BASELINE_SHA)) {
    $arguments.BaselineSha = $env:AIDOTNET_TEST_BASELINE_SHA
}
if (-not [string]::IsNullOrWhiteSpace($env:AIDOTNET_TEST_REPOSITORY)) {
    $arguments.RepositoryPath = $env:AIDOTNET_TEST_REPOSITORY
}
if ($env:AIDOTNET_TEST_FAIL_ON_POLICY -eq '1') {
    $arguments.FailOnPolicy = $true
}
& $env:AIDOTNET_TEST_ANALYZER @arguments
'@
        $childOutput = & pwsh -NoLogo -NoProfile -Command $childScript 2>&1
        return [PSCustomObject]@{
            ExitCode = $LASTEXITCODE
            Output = @($childOutput)
        }
    }
    finally {
        'AIDOTNET_TEST_ANALYZER',
        'AIDOTNET_TEST_CURRENT_RESULTS',
        'AIDOTNET_TEST_OUTPUT',
        'AIDOTNET_TEST_CURRENT_SHA',
        'AIDOTNET_TEST_EXPECTED_SHARDS',
        'AIDOTNET_TEST_BASELINE_LEDGER',
        'AIDOTNET_TEST_BASELINE_SHA',
        'AIDOTNET_TEST_REPOSITORY',
        'AIDOTNET_TEST_FAIL_ON_POLICY' |
            ForEach-Object { Remove-Item -LiteralPath "Env:$_" -ErrorAction SilentlyContinue }
    }
}

try {
    $baselineRoot = Join-Path $testRoot 'baseline'
    $currentRoot = Join-Path $testRoot 'current'
    $baselineOutput = Join-Path $testRoot 'baseline-output'
    $comparisonOutput = Join-Path $testRoot 'comparison-output'
    $roundTripOutput = Join-Path $testRoot 'roundtrip-output'

    Write-SyntheticShard $baselineRoot 'aaaa' 'Shard Green' 'GreenTest' 'Passed' -Total 2 -Executed 1 -NotExecuted 1
    Write-SyntheticShard $baselineRoot 'aaaa' 'Shard Existing Red' 'ExistingFailure' 'Failed'
    Write-SyntheticShard $currentRoot 'bbbb' 'Shard Green' 'NewFailure' 'Failed'
    Write-SyntheticShard $currentRoot 'bbbb' 'Shard Existing Red' 'ExistingFailure' 'Passed' -Total 2 -Executed 1

    & $analyzer -CurrentResultsPath $baselineRoot -OutputDirectory $baselineOutput -CurrentSha 'aaaa'
    & $analyzer -CurrentResultsPath $currentRoot -BaselineResultsPath $baselineRoot `
        -OutputDirectory $comparisonOutput -CurrentSha 'bbbb'

    $comparison = Get-Content -LiteralPath (Join-Path $comparisonOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 1 $comparison.counts.baselineDistinctFailures 'baseline failure count comes from TRX'
    Assert-Equal 1 $comparison.counts.currentDistinctFailures 'current failure count comes from TRX'
    Assert-Equal 1 $comparison.counts.baselinePassedShards 'baseline passed-shard count comes from TRX'
    Assert-Equal 0 $comparison.counts.currentPassedShards 'an incomplete or failed shard is not counted as passed'
    Assert-Equal 1 $comparison.counts.currentReportedFailureResults 'reported failing results remain visible separately from distinct tests'
    Assert-Equal 1 $comparison.counts.newFailures 'a failure absent from the baseline is classified as new'
    Assert-Equal 1 $comparison.counts.fixedFailures 'an explicit current pass classifies the old failure as fixed'
    Assert-Equal 1 $comparison.counts.greenToRedShards 'a previously-green shard becoming red is a hard regression'
    Assert-Equal 1 $comparison.counts.currentIncompleteShards 'executed < total is never treated as a complete shard'
    Assert-Equal $false $comparison.policyPassed 'the hybrid policy blocks the synthetic regression'
    Assert-Equal $false $comparison.touchedTokenDiscovery.success 'missing git comparison inputs are reported as unknown'
    Assert-Equal $false $comparison.criteria.noTouchedSurfaceRegression 'unknown discovery cannot clear a confirmed new failure'
    Assert-Equal 1 $comparison.currentFailureCategories[0].count 'failures are grouped into error categories'
    Assert-Equal 'synthetic assertion' $comparison.currentFailureCategories[0].message 'the first error line names the category'
    Assert-Equal $true (Test-Path -LiteralPath (Join-Path $comparisonOutput 'failures.csv')) 'a spreadsheet-ready failure inventory is emitted'
    Assert-Equal $true (Test-Path -LiteralPath (Join-Path $comparisonOutput 'shards.csv')) 'a spreadsheet-ready shard inventory is emitted'

    $failedPolicyOutput = Join-Path $testRoot 'fail-on-policy-output'
    $null = & pwsh -NoLogo -NoProfile -File $analyzer `
        -CurrentResultsPath $currentRoot -BaselineResultsPath $baselineRoot `
        -OutputDirectory $failedPolicyOutput -CurrentSha 'bbbb' -FailOnPolicy 2>&1
    $failedPolicyExitCode = $LASTEXITCODE
    Assert-Equal 1 $failedPolicyExitCode '-FailOnPolicy returns a nonzero process exit for a failed comparison'
    Assert-Equal $true (Test-Path -LiteralPath (Join-Path $failedPolicyOutput 'summary.md')) `
        '-FailOnPolicy still publishes the diagnostic summary before exiting'

    $retryOutput = Join-Path $testRoot 'retry-candidates.json'
    $actionOutput = Join-Path $testRoot 'github-output.txt'
    $previousActionOutput = $env:GITHUB_OUTPUT
    try {
        $env:GITHUB_OUTPUT = $actionOutput
        & $retrySelector -CurrentResultsPath $currentRoot -BaselineResultsPath $baselineRoot `
            -OutputFile $retryOutput
    }
    finally {
        $env:GITHUB_OUTPUT = $previousActionOutput
    }
    $retry = Get-Content -LiteralPath $retryOutput -Raw | ConvertFrom-Json
    Assert-Equal 1 $retry.candidateCount 'only the PR-new failure is selected for retry'
    Assert-Equal 'Synthetic.Fixture.NewFailure' $retry.candidates[0].fullyQualifiedName 'retry uses the TRX definition FQN'
    Assert-Equal $true ((Get-Content -LiteralPath $actionOutput -Raw) -match 'rerun_count=1') 'retry count is published to Actions'

    $escapedBaselineRoot = Join-Path $testRoot 'escaped-baseline'
    $escapedCurrentRoot = Join-Path $testRoot 'escaped-current'
    $escapedRetryOutput = Join-Path $testRoot 'escaped-retry.json'
    $escapedActionOutput = Join-Path $testRoot 'escaped-github-output.txt'
    $operatorClassName = 'Synthetic.Fix(ture)!&|=~\With,Comma'
    Write-SyntheticShard $escapedBaselineRoot 'fa11' 'Shard Operators' 'OperatorTest' 'Passed' -ClassName $operatorClassName
    Write-SyntheticShard $escapedCurrentRoot 'fa12' 'Shard Operators' 'OperatorTest' 'Failed' -ClassName $operatorClassName
    try {
        $env:GITHUB_OUTPUT = $escapedActionOutput
        & $retrySelector -CurrentResultsPath $escapedCurrentRoot -BaselineResultsPath $escapedBaselineRoot `
            -OutputFile $escapedRetryOutput
    }
    finally {
        $env:GITHUB_OUTPUT = $previousActionOutput
    }
    $escapedActionText = Get-Content -LiteralPath $escapedActionOutput -Raw
    $expectedFilter = 'filter=FullyQualifiedName~Synthetic.Fix\(ture\)\!\&\|\=\~\\With,Comma.OperatorTest'
    Assert-Equal $true $escapedActionText.Contains($expectedFilter) 'VSTest operators are escaped while commas are preserved'

    $cappedBaselineRoot = Join-Path $testRoot 'capped-baseline'
    $cappedCurrentRoot = Join-Path $testRoot 'capped-current'
    $cappedRetryOutput = Join-Path $testRoot 'capped-retry.json'
    $cappedActionOutput = Join-Path $testRoot 'capped-github-output.txt'
    Write-SyntheticShard $cappedBaselineRoot 'ca11' 'Shard Cap' 'FirstNewFailure' 'Passed' -FileName 'first.trx'
    Write-SyntheticShard $cappedBaselineRoot 'ca11' 'Shard Cap' 'SecondNewFailure' 'Passed' -FileName 'second.trx'
    Write-SyntheticShard $cappedCurrentRoot 'ca12' 'Shard Cap' 'FirstNewFailure' 'Failed' -FileName 'first.trx'
    Write-SyntheticShard $cappedCurrentRoot 'ca12' 'Shard Cap' 'SecondNewFailure' 'Failed' -FileName 'second.trx'
    try {
        $env:GITHUB_OUTPUT = $cappedActionOutput
        & $retrySelector -CurrentResultsPath $cappedCurrentRoot -BaselineResultsPath $cappedBaselineRoot `
            -OutputFile $cappedRetryOutput -MaxRerunMethods 1
    }
    finally {
        $env:GITHUB_OUTPUT = $previousActionOutput
    }
    $cappedRetry = Get-Content -LiteralPath $cappedRetryOutput -Raw | ConvertFrom-Json
    $cappedActionText = Get-Content -LiteralPath $cappedActionOutput -Raw
    Assert-Equal $true $cappedRetry.retrySkipped 'oversized retry selections are explicitly skipped'
    Assert-Matches 'exceed.*cap' $cappedRetry.retrySkipReason 'the candidate inventory explains why retry was skipped'
    Assert-Equal $true $cappedActionText.Contains('rerun_count=0') 'oversized retry selections publish zero rerun methods'
    Assert-Equal $true ($cappedActionText -match '(?m)^filter=\r?$') 'oversized retry selections publish an empty filter'

    & $analyzer -CurrentResultsPath $currentRoot `
        -BaselineLedgerPath (Join-Path $baselineOutput 'ledger.json') `
        -OutputDirectory $roundTripOutput -CurrentSha 'bbbb'
    $roundTrip = Get-Content -LiteralPath (Join-Path $roundTripOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal $comparison.counts.newFailures $roundTrip.counts.newFailures 'serialized ledger comparison matches direct TRX comparison'
    Assert-Equal $comparison.counts.greenToRedShards $roundTrip.counts.greenToRedShards 'shard transitions survive ledger round-trip'

    $invalidLedgerPath = Join-Path $testRoot 'unsupported-ledger.json'
    $invalidLedger = Get-Content -LiteralPath (Join-Path $baselineOutput 'ledger.json') -Raw | ConvertFrom-Json
    $invalidLedger.schemaVersion = 999
    $invalidLedger | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $invalidLedgerPath -Encoding utf8
    $schemaRejected = $false
    $schemaError = ''
    try {
        & $analyzer -CurrentResultsPath $currentRoot -BaselineLedgerPath $invalidLedgerPath `
            -OutputDirectory (Join-Path $testRoot 'unsupported-ledger-output') -CurrentSha 'bbbb'
    }
    catch {
        $schemaRejected = $true
        $schemaError = $_.Exception.Message
    }
    Assert-Equal $true $schemaRejected 'unsupported ledger schema versions are rejected'
    Assert-Matches 'Unsupported baseline ledger schema' $schemaError 'schema rejection identifies the incompatibility'

    $emptyBaselineRoot = Join-Path $testRoot 'empty-baseline'
    New-Item -Path $emptyBaselineRoot -ItemType Directory -Force | Out-Null
    $emptyBaselineRejected = $false
    $emptyBaselineError = ''
    try {
        & $analyzer -CurrentResultsPath $currentRoot -BaselineResultsPath $emptyBaselineRoot `
            -BaselineSha 'empty' -OutputDirectory (Join-Path $testRoot 'empty-baseline-output') `
            -CurrentSha 'bbbb'
    }
    catch {
        $emptyBaselineRejected = $true
        $emptyBaselineError = $_.Exception.Message
    }
    Assert-Equal $true $emptyBaselineRejected 'an empty downloaded baseline is rejected'
    Assert-Matches 'contains zero measured test shards' $emptyBaselineError 'empty baseline rejection explains the invalid comparison'

    $missingOutput = Join-Path $testRoot 'missing-output'
    $missingRoot = Join-Path $testRoot 'missing-current'
    Write-SyntheticShard $missingRoot 'cccc' 'Shard Green' 'GreenTest' 'Passed'
    & $analyzer -CurrentResultsPath $missingRoot -BaselineResultsPath $baselineRoot `
        -OutputDirectory $missingOutput -CurrentSha 'cccc'
    $missing = Get-Content -LiteralPath (Join-Path $missingOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 1 $missing.counts.missingCurrentShardArtifacts 'an absent red shard artifact is explicitly counted'
    Assert-Equal 1 $missing.counts.currentIncompleteShards 'a missing artifact cannot hide a baseline failure'
    Assert-Equal 0 $missing.counts.fixedFailures 'a missing failure result does not earn fix credit'
    Assert-Equal $false $missing.policyPassed 'the incomplete missing shard still fails the overall policy'

    $flakeBaselineRoot = Join-Path $testRoot 'flake-baseline'
    $flakeCurrentRoot = Join-Path $testRoot 'flake-current'
    $flakeOutput = Join-Path $testRoot 'flake-output'
    Write-SyntheticShard $flakeBaselineRoot 'dddd' 'Shard Retry' 'RetryTest' 'Passed'
    Write-SyntheticShard $flakeCurrentRoot 'eeee' 'Shard Retry' 'RetryTest' 'Failed'
    Write-SyntheticShard $flakeCurrentRoot 'eeee' 'Shard Retry' 'RetryTest' 'Passed' -FileName 'rerun.trx'
    & $analyzer -CurrentResultsPath $flakeCurrentRoot -BaselineResultsPath $flakeBaselineRoot `
        -OutputDirectory $flakeOutput -CurrentSha 'eeee'
    $flake = Get-Content -LiteralPath (Join-Path $flakeOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 1 $flake.counts.newFailures 'the original failure remains visible in the report'
    Assert-Equal 0 $flake.counts.confirmedNewFailures 'an identical explicit retry pass clears reproducibility'
    Assert-Equal 1 $flake.counts.rerunPassedNewFailures 'the retry pass is classified as a one-run failure'
    Assert-Equal 0 $flake.counts.greenToRedShards 'a successful targeted retry keeps a green shard green for policy'

    $repository = Join-Path $testRoot 'touched-repository'
    New-Item -Path $repository -ItemType Directory -Force | Out-Null
    Invoke-Git -Repository $repository -Arguments @('init', '--quiet') | Out-Null
    Invoke-Git -Repository $repository -Arguments @('config', 'user.name', 'AiDotNet CI Test') | Out-Null
    Invoke-Git -Repository $repository -Arguments @('config', 'user.email', 'ci-test@aidotnet.invalid') | Out-Null
    $touchedSource = Join-Path $repository 'TouchedRegressionProbe.cs'
    @"
internal static class TouchedRegressionProbe
{
    internal static int TouchedRegressionProbeMethod() => 1;
}
"@ | Set-Content -LiteralPath $touchedSource -Encoding utf8
    Invoke-Git -Repository $repository -Arguments @('add', 'TouchedRegressionProbe.cs') | Out-Null
    Invoke-Git -Repository $repository -Arguments @('commit', '--quiet', '-m', 'baseline') | Out-Null
    $repositoryBaseSha = ([string] (Invoke-Git -Repository $repository -Arguments @('rev-parse', 'HEAD'))).Trim()
    @"
internal static class TouchedRegressionProbe
{
    internal static int TouchedRegressionProbeMethod() => 2;
}
"@ | Set-Content -LiteralPath $touchedSource -Encoding utf8
    Invoke-Git -Repository $repository -Arguments @('add', 'TouchedRegressionProbe.cs') | Out-Null
    Invoke-Git -Repository $repository -Arguments @('commit', '--quiet', '-m', 'current') | Out-Null
    $repositoryHeadSha = ([string] (Invoke-Git -Repository $repository -Arguments @('rev-parse', 'HEAD'))).Trim()

    $touchedBaselineRoot = Join-Path $testRoot 'touched-baseline'
    $touchedCurrentRoot = Join-Path $testRoot 'touched-current'
    $touchedOutput = Join-Path $testRoot 'touched-output'
    Write-SyntheticShard $touchedBaselineRoot 'to11' 'Shard Touched' 'TouchedRegressionProbeMethod' 'Passed' `
        -ClassName 'Synthetic.TouchedRegressionProbeTests'
    Write-SyntheticShard $touchedCurrentRoot 'to12' 'Shard Touched' 'TouchedRegressionProbeMethod' 'Failed' `
        -ClassName 'Synthetic.TouchedRegressionProbeTests'
    & $analyzer -CurrentResultsPath $touchedCurrentRoot -BaselineResultsPath $touchedBaselineRoot `
        -OutputDirectory $touchedOutput -CurrentSha $repositoryHeadSha -BaselineSha $repositoryBaseSha `
        -RepositoryPath $repository
    $touched = Get-Content -LiteralPath (Join-Path $touchedOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal $true $touched.touchedTokenDiscovery.success 'real git history produces a known touched surface'
    Assert-Equal 1 $touched.counts.touchedNewFailures 'a new failure matching a changed method/type is detected'
    Assert-Equal $false $touched.criteria.noTouchedSurfaceRegression 'a touched-surface regression fails its criterion'

    $neutralBaselineRoot = Join-Path $testRoot 'neutral-baseline'
    $neutralCurrentRoot = Join-Path $testRoot 'neutral-current'
    $neutralOutput = Join-Path $testRoot 'neutral-output'
    Write-SyntheticShard $neutralBaselineRoot 'ne11' 'Shard Neutral' 'StableTest' 'Passed'
    Write-SyntheticShard $neutralCurrentRoot 'ne12' 'Shard Neutral' 'StableTest' 'Passed'
    & $analyzer -CurrentResultsPath $neutralCurrentRoot -BaselineResultsPath $neutralBaselineRoot `
        -OutputDirectory $neutralOutput -CurrentSha $repositoryHeadSha -BaselineSha $repositoryBaseSha `
        -RepositoryPath $repository
    $neutral = Get-Content -LiteralPath (Join-Path $neutralOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal $true $neutral.criteria.verifiedFailureBalanceShrank 'a clean neutral comparison does not require an unrelated fixed failure'
    Assert-Equal $true $neutral.policyPassed 'a complete clean neutral comparison passes policy'

    $passingPolicyOutput = Join-Path $testRoot 'passing-fail-on-policy-output'
    $null = & pwsh -NoLogo -NoProfile -File $analyzer `
        -CurrentResultsPath $neutralCurrentRoot -BaselineResultsPath $neutralBaselineRoot `
        -OutputDirectory $passingPolicyOutput -CurrentSha $repositoryHeadSha `
        -BaselineSha $repositoryBaseSha -RepositoryPath $repository -FailOnPolicy 2>&1
    $passingPolicyExitCode = $LASTEXITCODE
    Assert-Equal 0 $passingPolicyExitCode '-FailOnPolicy returns zero for a passing neutral comparison'
    Assert-Equal $true (Test-Path -LiteralPath (Join-Path $passingPolicyOutput 'summary.md')) `
        'a passing enforced comparison publishes its diagnostic summary'

    $matrixBaselineRoot = Join-Path $testRoot 'matrix-baseline'
    $matrixCurrentRoot = Join-Path $testRoot 'matrix-current'
    $matrixOutput = Join-Path $testRoot 'matrix-output'
    $matrixManifest = Join-Path $testRoot 'matrix-shard-changes.json'
    Write-SyntheticShard $matrixBaselineRoot 'aa11' 'Old Rename' 'RenameTest' 'Passed'
    Write-SyntheticShard $matrixBaselineRoot 'aa11' 'Old Split' 'SplitTest' 'Passed'
    Write-SyntheticShard $matrixBaselineRoot 'aa11' 'Old Removed' 'RemovedTest' 'Passed'
    Write-SyntheticShard $matrixCurrentRoot 'aa12' 'New Rename' 'RenameTest' 'Passed'
    Write-SyntheticShard $matrixCurrentRoot 'aa12' 'New Split A' 'SplitTestA' 'Passed'
    Write-SyntheticShard $matrixCurrentRoot 'aa12' 'New Split B' 'SplitTestB' 'Passed'
    [PSCustomObject]@{
        schemaVersion = 1
        changes = @(
            [PSCustomObject]@{ baselineKey = 'Old_Rename'; currentKeys = @('New_Rename'); reason = 'renamed' }
            [PSCustomObject]@{ baselineKey = 'Old_Split'; currentKeys = @('New_Split_A', 'New_Split_B'); reason = 'split' }
            [PSCustomObject]@{ baselineKey = 'Old_Removed'; currentKeys = @(); reason = 'removed intentionally' }
        )
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $matrixManifest -Encoding utf8
    & $analyzer -CurrentResultsPath $matrixCurrentRoot -BaselineResultsPath $matrixBaselineRoot `
        -OutputDirectory $matrixOutput -CurrentSha $repositoryHeadSha -BaselineSha $repositoryBaseSha `
        -RepositoryPath $repository -ApprovedShardChangesPath $matrixManifest
    $matrix = Get-Content -LiteralPath (Join-Path $matrixOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 3 $matrix.counts.approvedShardChanges 'declared rename, split, and removal changes are inventoried'
    Assert-Equal 0 $matrix.counts.missingCurrentShardArtifacts 'complete declared matrix changes are not missing artifacts'
    Assert-Equal 0 $matrix.counts.greenToRedShards 'passing replacements do not create false green-to-red regressions'
    Assert-Equal $true $matrix.policyPassed 'intentional complete matrix changes pass the comparison policy'

    $missingTrxBaselineRoot = Join-Path $testRoot 'missing-trx-baseline'
    $missingTrxCurrentRoot = Join-Path $testRoot 'missing-trx-current'
    $missingTrxOutput = Join-Path $testRoot 'missing-trx-output'
    Write-SyntheticShard $missingTrxBaselineRoot 'mt11' 'Shard Missing TRX' 'StableTest' 'Passed'
    Write-SyntheticMetadataOnlyShard $missingTrxCurrentRoot 'mt12' 'Shard Missing TRX'
    & $analyzer -CurrentResultsPath $missingTrxCurrentRoot -BaselineResultsPath $missingTrxBaselineRoot `
        -OutputDirectory $missingTrxOutput -CurrentSha $repositoryHeadSha -BaselineSha $repositoryBaseSha `
        -RepositoryPath $repository
    $missingTrx = Get-Content -LiteralPath (Join-Path $missingTrxOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 'Incomplete' $missingTrx.currentIncompleteShards[0].status 'a shard with metadata but no TRX is incomplete'
    Assert-Equal $false $missingTrx.policyPassed 'a missing TRX cannot pass comparison policy'

    $invalidTrxBaselineRoot = Join-Path $testRoot 'invalid-trx-baseline'
    $invalidTrxCurrentRoot = Join-Path $testRoot 'invalid-trx-current'
    $invalidTrxOutput = Join-Path $testRoot 'invalid-trx-output'
    Write-SyntheticShard $invalidTrxBaselineRoot 'it11' 'Shard Invalid TRX' 'StableTest' 'Passed'
    Write-SyntheticShard $invalidTrxCurrentRoot 'it12' 'Shard Invalid TRX' 'StableTest' 'Passed'
    $invalidTrxPath = Get-ChildItem -LiteralPath $invalidTrxCurrentRoot -Recurse -Filter '*.trx' -File | Select-Object -First 1
    '<not-valid-trx' | Set-Content -LiteralPath $invalidTrxPath.FullName -Encoding utf8
    & $analyzer -CurrentResultsPath $invalidTrxCurrentRoot -BaselineResultsPath $invalidTrxBaselineRoot `
        -OutputDirectory $invalidTrxOutput -CurrentSha $repositoryHeadSha -BaselineSha $repositoryBaseSha `
        -RepositoryPath $repository
    $invalidTrx = Get-Content -LiteralPath (Join-Path $invalidTrxOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 'Incomplete' $invalidTrx.currentIncompleteShards[0].status 'an unparseable TRX is incomplete'
    Assert-Equal $false $invalidTrx.policyPassed 'an unparseable TRX cannot pass comparison policy'

    # VSTest can flush every result before its host dies. This is the failure
    # shape that made a model shard appear to contain only its visible
    # assertions even though the overall run was explicitly aborted.
    $hostAbortBaselineRoot = Join-Path $testRoot 'host-abort-baseline'
    $hostAbortCurrentRoot = Join-Path $testRoot 'host-abort-current'
    $hostAbortOutput = Join-Path $testRoot 'host-abort-output'
    Write-SyntheticShard $hostAbortBaselineRoot 'ha11' 'Shard Host Abort' 'StableTest' 'Passed'
    Write-SyntheticShard $hostAbortCurrentRoot 'ha12' 'Shard Host Abort' 'VisibleFailure' 'Failed' `
        -RunInfoText 'The active test run was aborted. Reason: Test host process crashed'
    & $analyzer -CurrentResultsPath $hostAbortCurrentRoot -BaselineResultsPath $hostAbortBaselineRoot `
        -OutputDirectory $hostAbortOutput -CurrentSha $repositoryHeadSha -BaselineSha $repositoryBaseSha `
        -RepositoryPath $repository
    $hostAbort = Get-Content -LiteralPath (Join-Path $hostAbortOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 'Incomplete' $hostAbort.currentIncompleteShards[0].status `
        'a host abort is incomplete even when executed equals total'
    Assert-Equal $true $hostAbort.currentIncompleteShards[0].hostLifecycleFailed `
        'the ledger preserves the host lifecycle failure independently of counters'
    Assert-Matches 'active test run was aborted' $hostAbort.currentIncompleteShards[0].runDiagnostics[0] `
        'the ledger preserves the RunInfo diagnostic'
    Assert-Equal $false $hostAbort.policyPassed 'a post-test host abort cannot pass comparison policy'

    $reporterRoot = Join-Path $testRoot 'reporter-host-abort'
    Write-SyntheticShard $reporterRoot 'ha13' 'Shard Reporter Host Abort' 'VisibleFailure' 'Failed' `
        -RunInfoText 'The active test run was aborted. Reason: Test host process crashed'
    $reporterWorkingDirectory = Join-Path $reporterRoot 'coverage-ha13-Shard_Reporter_Host_Abort'
    $reporter = Join-Path $PSScriptRoot 'report-failed-tests.ps1'
    $reporterOutput = & pwsh -NoLogo -NoProfile -Command `
        "Set-Location -LiteralPath '$($reporterWorkingDirectory.Replace("'", "''"))'; & '$($reporter.Replace("'", "''"))'" 2>&1 | Out-String
    Assert-Equal 0 $LASTEXITCODE 'the failure reporter remains non-gating for a host abort'
    Assert-Matches 'test host terminated abnormally' $reporterOutput `
        'the failure digest explicitly reports a lifecycle failure'
    Assert-Matches 'VisibleFailure' $reporterOutput `
        'the failure digest still reports every recorded assertion alongside the lifecycle failure'

    # Skipped tests are counted as notExecuted: the digest must not call them tests that never ran.
    $skipRoot = Join-Path $testRoot 'reporter-skipped'
    Write-SyntheticShard $skipRoot 'sk01' 'Shard Reporter Skipped' 'VisibleFailure' 'Failed' -Total 65 -Executed 1 -NotExecuted 64
    $skipWorkingDirectory = Join-Path $skipRoot 'coverage-sk01-Shard_Reporter_Skipped'
    $skipOutput = & pwsh -NoLogo -NoProfile -Command `
        "Set-Location -LiteralPath '$($skipWorkingDirectory.Replace("'", "''"))'; & '$($reporter.Replace("'", "''"))'" 2>&1 | Out-String
    Assert-Equal 0 $LASTEXITCODE 'the failure reporter stays non-gating'
    if ($skipOutput -match 'never ran') { throw "Skipped tests were reported as never run: $skipOutput" }
    Assert-Matches 'VisibleFailure' $skipOutput 'the recorded failure is still reported'

    # ---- #2086: a dispatched shard that uploaded nothing must not read as success ----
    # Before this, inventory mode (no baseline) had no expected set: counts were taken over
    # whatever artifacts arrived, so a shard whose runner died was simply absent and the run
    # reported "N shards, N passed, 0 failed, 0 incomplete". Integration D died twice in a row
    # on master and the gate still published "Regression status: improved".
    $missingShardRoot = Join-Path $testRoot 'missing-shard'
    Write-SyntheticShard $missingShardRoot 'ac01' 'Shard Alpha' 'AlphaTest' 'Passed'
    Write-SyntheticShard $missingShardRoot 'ac01' 'Shard Beta' 'BetaTest' 'Passed'

    # Control arm: with every dispatched shard present, inventory mode still passes and the
    # ledger is publishable. Without this, the assertions below could pass simply because the
    # new code failed everything.
    $completeOutput = Join-Path $testRoot 'missing-shard-complete'
    & $analyzer -CurrentResultsPath $missingShardRoot -OutputDirectory $completeOutput -CurrentSha 'ac01' `
        -ExpectedShardNames @('Shard Alpha', 'Shard Beta')
    $complete = Get-Content -LiteralPath (Join-Path $completeOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 'inventory' $complete.mode 'no baseline means inventory mode'
    Assert-Equal $true $complete.policyPassed 'every dispatched shard uploaded an artifact'
    Assert-Equal $true $complete.baselinePublishable 'a complete ledger is publishable as the baseline'
    Assert-Equal 0 @($complete.missingExpectedShards).Count 'nothing is missing when all shards reported'

    # The real case: the matrix dispatched three shards and only two uploaded.
    $incompleteOutput = Join-Path $testRoot 'missing-shard-incomplete'
    $incompleteRun = Invoke-AnalyzerChild -Analyzer $analyzer `
        -CurrentResultsPath $missingShardRoot -OutputDirectory $incompleteOutput -CurrentSha 'ac01' `
        -ExpectedShardNames @('Shard Alpha', 'Shard Beta', 'Shard Gamma')
    Assert-Equal 1 $incompleteRun.ExitCode 'a missing dispatched shard fails inventory mode'
    $incomplete = Get-Content -LiteralPath (Join-Path $incompleteOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal $false $incomplete.policyPassed 'a dispatched shard that uploaded nothing fails the policy'
    Assert-Equal $false $incomplete.baselinePublishable 'an incomplete ledger is not publishable as the baseline'
    Assert-Equal 1 @($incomplete.missingExpectedShards).Count 'exactly the absent shard is reported'
    Assert-Equal 'Shard Gamma' @($incomplete.missingExpectedShards)[0] 'the absent shard is named'

    # It must appear in the shard inventory as Missing, not be silently omitted -- that omission
    # is what let the aggregate report "0 failing shards" while a shard had died.
    $missingShardRows = @(Import-Csv -LiteralPath (Join-Path $incompleteOutput 'shards.csv') |
        Where-Object { $_.name -eq 'Shard Gamma' })
    Assert-Equal 1 $missingShardRows.Count 'the dead shard is present in shards.csv rather than dropped'
    Assert-Equal 'Missing' $missingShardRows[0].status 'the dead shard is recorded as Missing, never as Passed'

    $missingSummary = Get-Content -LiteralPath (Join-Path $incompleteOutput 'summary.md') -Raw
    Assert-Matches 'Shard Gamma' $missingSummary 'the summary names the shard that produced no artifact'
    Assert-Matches 'not.*published as the' $missingSummary 'the summary states the baseline is withheld'

    # Enforcement: this must be a nonzero process exit even though there is no baseline. The
    # pre-existing -FailOnPolicy gate only fired when a baseline existed, which is precisely why
    # a baseline-establishing master run could go green with a dead shard.
    $missingExitOutput = Join-Path $testRoot 'missing-shard-exit'
    $missingExitRun = Invoke-AnalyzerChild -Analyzer $analyzer `
        -CurrentResultsPath $missingShardRoot -OutputDirectory $missingExitOutput -CurrentSha 'ac01' `
        -ExpectedShardNames @('Shard Alpha', 'Shard Beta', 'Shard Gamma') -FailOnPolicy
    Assert-Equal 1 $missingExitRun.ExitCode `
        'a missing dispatched shard fails the run even with no baseline present'

    # Comparison mode must enforce the same authoritative matrix. Shard Gamma is not in the
    # baseline, so a baseline-only missing-key walk cannot discover it; ExpectedShardNames must.
    $comparisonMissingOutput = Join-Path $testRoot 'missing-shard-comparison'
    $comparisonMissingRun = Invoke-AnalyzerChild -Analyzer $analyzer `
        -CurrentResultsPath $missingShardRoot `
        -BaselineLedgerPath (Join-Path $completeOutput 'ledger.json') `
        -OutputDirectory $comparisonMissingOutput -CurrentSha $repositoryHeadSha `
        -BaselineSha $repositoryBaseSha -RepositoryPath $repository `
        -ExpectedShardNames @('Shard Alpha', 'Shard Beta', 'Shard Gamma') -FailOnPolicy
    Assert-Equal 1 $comparisonMissingRun.ExitCode 'a newly dispatched missing shard fails comparison mode'
    $comparisonMissing = Get-Content -LiteralPath (Join-Path $comparisonMissingOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal $false $comparisonMissing.policyPassed 'comparison policy records the missing expected shard'
    Assert-Equal $false $comparisonMissing.criteria.allDispatchedShardsReported `
        'comparison criteria identify the incomplete dispatched matrix'
    Assert-Equal 1 @($comparisonMissing.currentIncompleteShards).Count `
        'the new missing shard is included exactly once in comparison incompleteness'
    Assert-Equal 'Shard Gamma' @($comparisonMissing.currentIncompleteShards)[0].name `
        'comparison incompleteness names the newly dispatched missing shard'

    # The hole must be recorded in the ledger artifact itself, not only in shards.csv --
    # find-test-baseline.ps1 picks baselines without filtering on run conclusion, so a failed run's
    # ledger can still be adopted later. The artifact has to carry its own evidence.
    $incompleteLedger = Get-Content -LiteralPath (Join-Path $incompleteOutput 'ledger.json') -Raw | ConvertFrom-Json
    Assert-Equal 1 @($incompleteLedger.missingExpectedShards).Count 'the ledger artifact records its own hole'
    Assert-Equal 'Shard Gamma' @($incompleteLedger.missingExpectedShards)[0] 'the recorded hole names the absent shard'

    $completeLedger = Get-Content -LiteralPath (Join-Path $completeOutput 'ledger.json') -Raw | ConvertFrom-Json
    Assert-Equal 0 @($completeLedger.missingExpectedShards).Count 'a complete ledger records no holes'

    # And a baseline carrying a hole must be refused outright: comparing against it would inherit
    # the blind spot, since the absent shard is in neither side and its failures could never be
    # classified as new.
    $holedBaselineOutput = Join-Path $testRoot 'holed-baseline'
    $holedBaselineError = $null
    try {
        & $analyzer -CurrentResultsPath $missingShardRoot `
            -BaselineLedgerPath (Join-Path $incompleteOutput 'ledger.json') `
            -OutputDirectory $holedBaselineOutput -CurrentSha 'ac02' -BaselineSha 'ac01'
    } catch { $holedBaselineError = $_.Exception.Message }
    Assert-Matches 'incomplete' $holedBaselineError 'a baseline with a missing shard is refused, not silently used'

    # Advisory mode (-AllowIncompleteBaseline without -FailOnPolicy) renders the comparison table over
    # measured shards while never certifying policyPassed, and still throws if -FailOnPolicy is requested.
    $holedEnforcedError = $null
    try {
        & $analyzer -CurrentResultsPath $missingShardRoot `
            -BaselineLedgerPath (Join-Path $incompleteOutput 'ledger.json') `
            -OutputDirectory $holedBaselineOutput -CurrentSha 'ac02' -BaselineSha 'ac01' `
            -AllowIncompleteBaseline -FailOnPolicy
    } catch { $holedEnforcedError = $_.Exception.Message }
    Assert-Matches 'incomplete' $holedEnforcedError 'an incomplete baseline still cannot enforce policy'

    $advisoryBaselineOutput = Join-Path $testRoot 'holed-baseline-advisory'
    & $analyzer -CurrentResultsPath $missingShardRoot `
        -BaselineLedgerPath (Join-Path $incompleteOutput 'ledger.json') `
        -OutputDirectory $advisoryBaselineOutput -CurrentSha 'ac02' -BaselineSha 'ac01' `
        -AllowIncompleteBaseline
    $advisoryComparison = Get-Content -LiteralPath (Join-Path $advisoryBaselineOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal 'comparison' $advisoryComparison.mode 'advisory mode emits comparison output'
    Assert-Equal $false $advisoryComparison.policyPassed 'advisory comparison against an incomplete baseline never certifies policyPassed'
    $advisorySummary = Get-Content -LiteralPath (Join-Path $advisoryBaselineOutput 'summary.md') -Raw
    Assert-Matches 'ADVISORY \(incomplete baseline' $advisorySummary 'summary header marks advisory incomplete-baseline status'
    Assert-Matches '\| Metric \| Baseline \| Current \| Delta \|' $advisorySummary 'summary renders the Baseline | Current | Delta table'

    # Backward compatibility: callers that pass no expected set keep the old behaviour, so the
    # change cannot break local or ad-hoc invocations of the analyzer.
    $legacyOutput = Join-Path $testRoot 'missing-shard-legacy'
    & $analyzer -CurrentResultsPath $missingShardRoot -OutputDirectory $legacyOutput -CurrentSha 'ac01'
    $legacy = Get-Content -LiteralPath (Join-Path $legacyOutput 'comparison.json') -Raw | ConvertFrom-Json
    Assert-Equal $true $legacy.policyPassed 'with no expected set supplied, inventory mode behaves as before'

    # Expected names are artifact keys after normalization. Two distinct display names must not
    # be allowed to alias one uploaded artifact, and validation must happen before report output.
    $collidingOutput = Join-Path $testRoot 'colliding-shard-names'
    $collidingRun = Invoke-AnalyzerChild -Analyzer $analyzer `
        -CurrentResultsPath $missingShardRoot -OutputDirectory $collidingOutput -CurrentSha 'ac01' `
        -ExpectedShardNames @('Shard A-B', 'Shard A B')
    Assert-Equal 1 $collidingRun.ExitCode 'normalized expected shard keys must be unique'
    Assert-Matches 'collide after normalization' ($collidingRun.Output -join "`n") `
        'the collision failure identifies the violated key contract'
    Assert-Equal $false (Test-Path -LiteralPath (Join-Path $collidingOutput 'ledger.json')) `
        'an ambiguous expected inventory is rejected before any reusable ledger is written'

    # The workflow output is an array of shard objects, not an object with a `shard` property.
    # Parse that exact shape and fail closed for every form that cannot prove a nonempty inventory.
    $validMatrix = '[{"name":"Shard Alpha","framework":"net10.0"},{"name":"Shard Beta","framework":"net10.0"}]'
    $parsedNames = @(& $matrixParser -MatrixJson $validMatrix)
    Assert-Equal 2 $parsedNames.Count 'the selected-shard array yields every dispatched name'
    Assert-Equal 'Shard Alpha' $parsedNames[0] 'the first selected shard is preserved'
    Assert-Equal 'Shard Beta' $parsedNames[1] 'the second selected shard is preserved'

    foreach ($invalidMatrix in @('', '{not-json', '[]', '{"name":"not-an-array"}', '[{"framework":"net10.0"}]',
            '[{"name":"Shard A-B"},{"name":"Shard A B"}]')) {
        $matrixError = $null
        try { $null = & $matrixParser -MatrixJson $invalidMatrix }
        catch { $matrixError = $_.Exception.Message }
        Assert-Equal $false ([string]::IsNullOrWhiteSpace($matrixError)) `
            "an unverifiable selected matrix fails closed: $invalidMatrix"
    }

    Write-Host 'test-regression-analysis.tests.ps1: all assertions passed.'
}
finally {
    $resolvedTemp = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
    $resolvedTestRoot = [IO.Path]::GetFullPath($testRoot)
    if ($resolvedTestRoot.StartsWith($resolvedTemp, [StringComparison]::OrdinalIgnoreCase) -and
        (Test-Path -LiteralPath $resolvedTestRoot)) {
        Remove-Item -LiteralPath $resolvedTestRoot -Recurse -Force
    }
}

# Native child processes used for expected-failure cases intentionally leave LASTEXITCODE=1.
# This file is a standalone test executable; reaching here means every assertion passed.
exit 0
