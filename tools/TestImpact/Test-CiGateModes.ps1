<#
.SYNOPSIS
    Executes the typed validation and complete gate in every reuse mode.
#>
[CmdletBinding()]
param([string] $Gate = (Join-Path $PSScriptRoot 'Assert-CiGate.ps1'))

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$failures = [System.Collections.Generic.List[string]]::new()

function Invoke-GateCase {
    param(
        [string] $Name,
        [string] $Stage = 'Complete',
        [string] $ReuseScope = 'None',
        [string] $RequiresValidation = 'true',
        [string] $RequiresTests = 'true',
        [string] $Source = 'success',
        [string] $Select = 'success',
        [string] $Build = 'success',
        [string] $BuildCompat = 'success',
        [string] $Tests = 'success',
        [string] $Regression = 'success',
        [string] $Verdict = 'true',
        [string] $Aggregate = 'success',
        [string] $SizeCheck = 'success',
        [string] $Promotion = 'skipped',
        [string] $Sonar = 'success',
        [string] $ValidationGate = 'success',
        [string] $RequiresPaperFidelity = 'false',
        [string] $PaperFidelityPlan = 'skipped',
        [string] $PaperFidelityMode = '',
        [string] $PaperFidelity = 'skipped',
        [string] $RequiresNet471Tests = 'true',
        [string] $Net471Tests = 'success',
        [string] $RequiresModelDone = 'false',
        [string] $ModelDone = 'skipped',
        [string] $RequiresKnownProblems = 'false',
        [string] $KnownProblems = 'skipped',
        [int] $ExpectedExit
    )

    & $Gate -Stage $Stage -ReuseScope $ReuseScope -SourceResult $Source `
        -RequiresValidation $RequiresValidation -SelectResult $Select `
        -RequiresTests $RequiresTests `
        -BuildResult $Build -BuildCompatResult $BuildCompat -TestsResult $Tests `
        -RegressionAnalysisResult $Regression -VerdictEnforced $Verdict `
        -AggregateAnalysisResult $Aggregate -SizeCheckResult $SizeCheck `
        -PromotionResult $Promotion -SonarResult $Sonar `
        -ValidationGateResult $ValidationGate -RequiresPaperFidelity $RequiresPaperFidelity `
        -PaperFidelityPlanResult $PaperFidelityPlan -PaperFidelityMode $PaperFidelityMode `
        -PaperFidelityResult $PaperFidelity -RequiresNet471Tests $RequiresNet471Tests `
        -Net471TestsResult $Net471Tests -RequiresKnownProblems $RequiresKnownProblems `
        -RequiresModelDone $RequiresModelDone -ModelDoneResult $ModelDone `
        -KnownProblemsResult $KnownProblems *> $null
    if ($LASTEXITCODE -ne $ExpectedExit) {
        [void] $failures.Add("$Name expected exit $ExpectedExit, got $LASTEXITCODE")
    }
}

# Validation evidence is independent of quality jobs.
Invoke-GateCase -Name validation_runtime_success -Stage Validation -ExpectedExit 0
Invoke-GateCase -Name validation_selective_auxiliary_skip -Stage Validation -ExpectedExit 0
# The parameter-enumeration sweep and the model-shape conformance windows used to be bespoke jobs
# the gate required by name. They are shards now, so a missing or failed one is caught where every
# other shard is: Import-PullRequestShardArtifacts reports a listed shard with no artifact, and
# New-ShardMapCertificate refuses outcomes that do not cover the map's shard universe. Both land on
# test-regression-analysis, which this gate still requires to succeed.
Invoke-GateCase -Name validation_auxiliary_only -Stage Validation `
    -RequiresTests false -Tests skipped -Verdict false -ExpectedExit 0
Invoke-GateCase -Name validation_required_tests_missing -Stage Validation `
    -Tests skipped -Verdict false -ExpectedExit 1
# The Windows net471 tests are required whenever the change reaches tests, and the regression verdict
# (which judges only the net10.0 shards) cannot excuse their failure.
Invoke-GateCase -Name validation_net471_failure -Stage Validation `
    -Net471Tests failure -ExpectedExit 1
Invoke-GateCase -Name validation_net471_missing -Stage Validation `
    -Net471Tests skipped -ExpectedExit 1
Invoke-GateCase -Name validation_net471_not_owed -Stage Validation `
    -RequiresNet471Tests false -Net471Tests skipped -ExpectedExit 0
Invoke-GateCase -Name validation_net471_not_owed_but_failed -Stage Validation `
    -RequiresNet471Tests false -Net471Tests failure -ExpectedExit 1
Invoke-GateCase -Name validation_ignores_quality_failure -Stage Validation `
    -Sonar failure -ExpectedExit 0
Invoke-GateCase -Name validation_known_test_failure -Stage Validation `
    -Tests failure -Verdict true -ExpectedExit 0
Invoke-GateCase -Name validation_unenforced_test_failure -Stage Validation `
    -Tests failure -Verdict false -ExpectedExit 1
Invoke-GateCase -Name validation_build_failure -Stage Validation -Build failure -ExpectedExit 1
Invoke-GateCase -Name validation_non_runtime -Stage Validation -RequiresValidation false `
    -Build skipped -BuildCompat skipped -Tests skipped `
    -Regression skipped -Aggregate skipped -SizeCheck skipped -Verdict false -ExpectedExit 0

# Paper fidelity is required on pull requests. A plan with nothing to run skips the slices on purpose and
# passes; a plan that selected slices requires them; the plan itself is always required.
Invoke-GateCase -Name paper_fidelity_none_passes_with_skipped_slices -Stage Validation `
    -RequiresPaperFidelity true -PaperFidelityPlan success -PaperFidelityMode None -PaperFidelity skipped -ExpectedExit 0
foreach ($mode in 'Impact', 'Full') {
    Invoke-GateCase -Name "paper_fidelity_${mode}_success" -Stage Validation `
        -RequiresPaperFidelity true -PaperFidelityPlan success -PaperFidelityMode $mode -PaperFidelity success -ExpectedExit 0
    Invoke-GateCase -Name "paper_fidelity_${mode}_failure" -Stage Validation `
        -RequiresPaperFidelity true -PaperFidelityPlan success -PaperFidelityMode $mode -PaperFidelity failure -ExpectedExit 1
    Invoke-GateCase -Name "paper_fidelity_${mode}_skipped_slices" -Stage Validation `
        -RequiresPaperFidelity true -PaperFidelityPlan success -PaperFidelityMode $mode -PaperFidelity skipped -ExpectedExit 1
}
Invoke-GateCase -Name paper_fidelity_plan_failure -Stage Validation `
    -RequiresPaperFidelity true -PaperFidelityPlan failure -PaperFidelityMode '' -ExpectedExit 1
Invoke-GateCase -Name paper_fidelity_plan_skipped_on_pull_request -Stage Validation `
    -RequiresPaperFidelity true -PaperFidelityPlan skipped -ExpectedExit 1
foreach ($badMode in '', 'none', '1', 'Everything') {
    Invoke-GateCase -Name "paper_fidelity_unknown_mode_'$badMode'" -Stage Validation `
        -RequiresPaperFidelity true -PaperFidelityPlan success -PaperFidelityMode $badMode -PaperFidelity skipped -ExpectedExit 1
}
Invoke-GateCase -Name paper_fidelity_not_owed_off_pull_request -Stage Validation `
    -RequiresPaperFidelity false -PaperFidelityPlan skipped -PaperFidelity skipped -ExpectedExit 0
Invoke-GateCase -Name paper_fidelity_not_owed_without_runtime_validation -Stage Validation -RequiresValidation false `
    -Build skipped -BuildCompat skipped -Tests skipped -Regression skipped -Aggregate skipped -SizeCheck skipped `
    -Verdict false -RequiresPaperFidelity true -PaperFidelityPlan skipped -PaperFidelity skipped -ExpectedExit 0

# The model records are owed whenever a pull request owes runtime validation.
Invoke-GateCase -Name model_done_success -Stage Validation -RequiresModelDone true -ModelDone success -ExpectedExit 0
foreach ($outcome in 'failure', 'skipped', 'cancelled') {
    Invoke-GateCase -Name "model_done_$outcome" -Stage Validation -RequiresModelDone true -ModelDone $outcome -ExpectedExit 1
}
Invoke-GateCase -Name model_done_not_owed_without_runtime_validation -Stage Validation -RequiresValidation false `
    -Build skipped -BuildCompat skipped -Tests skipped -Regression skipped -Aggregate skipped -SizeCheck skipped `
    -Verdict false -RequiresModelDone true -ModelDone skipped -ExpectedExit 0

# No reuse requires current validation. CodeQL runs after merge and is not a gate input.
Invoke-GateCase -Name complete_current_success -ExpectedExit 0
Invoke-GateCase -Name complete_current_validation_failure -ValidationGate failure -ExpectedExit 1
Invoke-GateCase -Name complete_current_validation_cancelled -ValidationGate cancelled -ExpectedExit 1
# A pull request owes the known-problem comparison, also when its test evidence is reused.
foreach ($reuseScope in 'None', 'Validation', 'Complete') {
    Invoke-GateCase -Name "known_problems_success_$reuseScope" -ReuseScope $reuseScope -Promotion success `
        -RequiresKnownProblems true -KnownProblems success -ExpectedExit 0
    foreach ($outcome in 'failure', 'skipped', 'cancelled') {
        Invoke-GateCase -Name "known_problems_${outcome}_$reuseScope" -ReuseScope $reuseScope -Promotion success `
            -RequiresKnownProblems true -KnownProblems $outcome -ExpectedExit 1
    }
}
Invoke-GateCase -Name known_problems_not_owed_off_pull_request -RequiresKnownProblems false `
    -KnownProblems skipped -ExpectedExit 0
# SonarCloud is advisory: no Sonar outcome may block, and none may stand in for a required job.
foreach ($sonarOutcome in 'failure', 'cancelled', 'timed_out', 'skipped') {
    Invoke-GateCase -Name "complete_current_sonar_$sonarOutcome" -Sonar $sonarOutcome -ExpectedExit 0
}
Invoke-GateCase -Name complete_current_sonar_success_does_not_cover_validation -ValidationGate failure -ExpectedExit 1

# Validation-only reuse skips the matrix but still requires runtime promotion.
Invoke-GateCase -Name partial_reuse_success -ReuseScope Validation -Promotion success `
    -ValidationGate skipped -ExpectedExit 0
Invoke-GateCase -Name partial_reuse_sonar_failure_is_advisory -ReuseScope Validation -Promotion success `
    -ValidationGate skipped -Sonar failure -ExpectedExit 0
Invoke-GateCase -Name partial_reuse_missing_promotion -ReuseScope Validation -Promotion skipped `
    -ValidationGate skipped -ExpectedExit 1
Invoke-GateCase -Name partial_non_runtime_reuse -ReuseScope Validation -RequiresValidation false `
    -Promotion skipped -ValidationGate skipped -ExpectedExit 0

# Complete reuse needs no repeated quality job, but runtime data still has to be promoted.
Invoke-GateCase -Name complete_reuse_success -ReuseScope Complete -Promotion success `
    -Sonar skipped -ValidationGate skipped -ExpectedExit 0
Invoke-GateCase -Name complete_reuse_missing_promotion -ReuseScope Complete -Promotion skipped `
    -Sonar skipped -ValidationGate skipped -ExpectedExit 1
Invoke-GateCase -Name complete_non_runtime_reuse -ReuseScope Complete -RequiresValidation false `
    -Promotion skipped -Sonar skipped -ValidationGate skipped -ExpectedExit 0
Invoke-GateCase -Name source_failure_always_blocks -ReuseScope Complete -Source failure `
    -Promotion success -Sonar skipped -ValidationGate skipped -ExpectedExit 1

# #2131: a select job that never got a runner reports the undocumented conclusion 'abandoned'. The gate
# must fail on it (no job ran) without throwing, and so must any conclusion it does not recognise.
Invoke-GateCase -Name validation_select_abandoned -Stage Validation -Select abandoned -ExpectedExit 1
Invoke-GateCase -Name validation_select_unrecognized -Stage Validation -Select mystery_state -ExpectedExit 1
Invoke-GateCase -Name complete_validation_gate_abandoned -ValidationGate abandoned -ExpectedExit 1

# The summary must say when nothing failed and jobs merely did not run, and must not say it when one failed.
$summaryPath = [System.IO.Path]::GetTempFileName()
try {
    & $Gate -Stage Validation -ReuseScope None -SourceResult success -RequiresValidation true `
        -SelectResult abandoned -BuildResult skipped -BuildCompatResult skipped -TestsResult skipped `
        -RegressionAnalysisResult skipped -AggregateAnalysisResult skipped -SizeCheckResult skipped `
        -SummaryFile $summaryPath *> $null
    if ($LASTEXITCODE -ne 1) {
        [void] $failures.Add("summary_abandoned_select: expected exit 1, got $LASTEXITCODE")
    }
    $text = Get-Content -LiteralPath $summaryPath -Raw
    if ($text -notmatch 'No required job reported a failure') {
        [void] $failures.Add('summary_names_incomplete: an abandoned select job was not described as not having run')
    }
    & $Gate -Stage Validation -ReuseScope None -SourceResult success -RequiresValidation true `
        -SelectResult success -BuildResult failure -SummaryFile $summaryPath *> $null
    if ($LASTEXITCODE -ne 1) {
        [void] $failures.Add("summary_build_failure: expected exit 1, got $LASTEXITCODE")
    }
    $text = Get-Content -LiteralPath $summaryPath -Raw
    if ($text -match 'No required job reported a failure') {
        [void] $failures.Add('summary_names_incomplete: a real build failure was described as not having run')
    }
    # A Skipped required job with nothing incomplete upstream is a real failure (required work not done), so
    # it must not be excused. The abandoned-select case above cannot show this: there the select job is the
    # incomplete one, and the skipped jobs downstream of it are excused for that reason.
    & $Gate -Stage Validation -ReuseScope None -SourceResult success -RequiresValidation true `
        -SelectResult success -BuildResult skipped -BuildCompatResult success -TestsResult success `
        -RegressionAnalysisResult success -VerdictEnforced true -AggregateAnalysisResult success `
        -SizeCheckResult success -SummaryFile $summaryPath *> $null
    if ($LASTEXITCODE -ne 1) {
        [void] $failures.Add("summary_skipped_required_job: expected exit 1, got $LASTEXITCODE")
    }
    $text = Get-Content -LiteralPath $summaryPath -Raw
    if ($text -match 'No required job reported a failure') {
        [void] $failures.Add('summary_skipped_required_job: a skipped required job was described as not having run')
    }
    # An empty result means the gate was called without that job's input: a wiring fault. It fails, it is not
    # excused as a job that did not run, and the summary says what it is.
    & $Gate -Stage Validation -ReuseScope None -SourceResult success -RequiresValidation true `
        -SelectResult '' -BuildResult skipped -BuildCompatResult skipped -TestsResult skipped `
        -RegressionAnalysisResult skipped -AggregateAnalysisResult skipped -SizeCheckResult skipped `
        -SummaryFile $summaryPath *> $null
    if ($LASTEXITCODE -ne 1) {
        [void] $failures.Add("summary_empty_result: expected exit 1, got $LASTEXITCODE")
    }
    $text = Get-Content -LiteralPath $summaryPath -Raw
    if ($text -match 'No required job reported a failure') {
        [void] $failures.Add('summary_empty_result: a missing result was excused as a job that did not run')
    }
    if ($text -notmatch 'select-shards reported no result') {
        [void] $failures.Add('summary_empty_result: the summary did not name the job with no result')
    }
    # A timeout can be a hang the change introduced, and a startup failure an invalid workflow it edited:
    # neither may be excused as "did not run".
    foreach ($implicated in 'timed_out', 'startup_failure') {
        & $Gate -Stage Validation -ReuseScope None -SourceResult success -RequiresValidation true `
            -SelectResult success -BuildResult $implicated -BuildCompatResult success -TestsResult success `
            -RegressionAnalysisResult success -VerdictEnforced true -AggregateAnalysisResult success `
            -SizeCheckResult success -SummaryFile $summaryPath *> $null
        # Every other job passed, so the exit code is decided by the build's outcome alone.
        if ($LASTEXITCODE -ne 1) {
            [void] $failures.Add("validation_build_${implicated}: expected exit 1, got $LASTEXITCODE")
        }
        $text = Get-Content -LiteralPath $summaryPath -Raw
        if ($text -match 'No required job reported a failure') {
            [void] $failures.Add("summary_names_incomplete: a build that reported '$implicated' was excused as not having run")
        }
    }
    & $Gate -Stage Validation -ReuseScope None -SourceResult success -RequiresValidation true `
        -SelectResult mystery_state -BuildResult skipped -BuildCompatResult skipped -TestsResult skipped `
        -RegressionAnalysisResult skipped -AggregateAnalysisResult skipped -SizeCheckResult skipped `
        -SummaryFile $summaryPath *> $null
    if ($LASTEXITCODE -ne 1) {
        [void] $failures.Add("summary_names_unrecognized: expected exit 1, got $LASTEXITCODE")
    }
    $text = Get-Content -LiteralPath $summaryPath -Raw
    if ($text -notmatch '\*\*Gate FAILED\*\*' -or $text -notmatch "select-shards reported an unrecognized conclusion 'mystery_state', treated as not passing") {
        [void] $failures.Add('summary_names_unrecognized: an unrecognized select conclusion was not named in a failed summary')
    }
}
finally {
    Remove-Item -LiteralPath $summaryPath -ErrorAction SilentlyContinue
}

Invoke-GateCase -Name deferred_validation_is_not_passing -Source failure -Select skipped `
    -Build skipped -BuildCompat skipped -Tests skipped `
    -Regression skipped -Aggregate skipped -SizeCheck skipped -Sonar skipped `
    -ValidationGate skipped -ExpectedExit 1

if ($failures.Count -gt 0) {
    Write-Host 'CI Gate mode proof FAILED:'
    foreach ($failure in $failures) { Write-Host "  - $failure" }
    exit 1
}

Write-Host 'CI Gate mode proof passed (validation/current/partial/complete and fail-closed controls).'
exit 0
