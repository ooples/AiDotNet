<#
.SYNOPSIS
    Evaluates the validation-only or complete CI gate with typed states.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [ValidateSet('Validation', 'Complete')] [string] $Stage,
    [Parameter(Mandatory)] [ValidateSet('None', 'Validation', 'Complete')] [string] $ReuseScope,
    [Parameter(Mandatory)] [string] $SourceResult,
    [Parameter(Mandatory)] [string] $RequiresValidation,
    [string] $RequiresTests = 'true',
    [string] $RequiresGpu = 'false',
    [string] $GpuResult = 'skipped',
    [string] $SelectResult = 'skipped',
    [string] $BuildResult = 'skipped',
    [string] $BuildCompatResult = 'skipped',
    [string] $TestsResult = 'skipped',
    [string] $RegressionAnalysisResult = 'skipped',
    [string] $VerdictEnforced = 'false',
    [string] $AggregateAnalysisResult = 'skipped',
    [string] $SizeCheckResult = 'skipped',
    [string] $PromotionResult = 'skipped',
    [string] $SonarResult = 'skipped',
    [string] $ValidationGateResult = 'skipped',
    # Paper fidelity runs on pull requests only (the nightly sweep covers everything else), so the
    # caller says whether this run owes it. Its plan decides whether there is anything to run.
    [string] $RequiresPaperFidelity = 'false',
    [string] $PaperFidelityPlanResult = 'skipped',
    [string] $PaperFidelityMode = '',
    [string] $PaperFidelityResult = 'skipped',
    # The Windows net471 test job (test-net471) runs only when the change reaches tests at all, so the
    # caller says whether this run owes it; the shard selector's requires_shards and requires_tests decide.
    [string] $RequiresNet471Tests = 'false',
    [string] $Net471TestsResult = 'skipped',
    # On a push: the newest earlier commit of the branch with test results, and its run.
    [string] $LastTestedSha = '',
    [string] $LastTestedRunUrl = '',
    # The lists of known problems may only shrink (tools/ModelDone/Compare-KnownProblems.ps1). Compared on pull requests.
    # The model records match this run's results (tools/ModelDone/Update-ModelRecords.ps1). Owed like paper fidelity.
    [string] $RequiresModelDone = 'false',
    [string] $ModelDoneResult = 'skipped',
    [string] $RequiresKnownProblems = 'false',
    [string] $KnownProblemsResult = 'skipped',
    [string] $SummaryFile = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

enum CiGateStage {
    Validation
    Complete
}

enum CiValidationReuseScope {
    None
    Validation
    Complete
}

enum CiJobConclusion {
    Unknown
    Success
    Failure
    Cancelled
    Skipped
    Neutral
    TimedOut
    ActionRequired
    StartupFailure
    Stale
    # Undocumented, but reported for a job that never got a runner (it sat queued until GitHub gave up).
    Abandoned
    # A result this gate does not know. Still not a pass; the raw value is reported, never thrown.
    Unrecognized
}

# What the paper-fidelity plan decided (tools/PaperFidelity/PaperFidelity.ps1). None means the change
# reaches no paper-fidelity test: the slices are skipped by design and the requirement is the plan alone.
enum PaperFidelityPlanMode {
    None
    Impact
    Full
}

# The raw value behind every Unrecognized conclusion, so the summary can name it.
$script:UnrecognizedConclusions = @{}

function ConvertTo-CiJobConclusion {
    param([AllowEmptyString()] [string] $Value, [string] $Name)
    switch -CaseSensitive ($Value) {
        'success' { return [CiJobConclusion]::Success }
        'failure' { return [CiJobConclusion]::Failure }
        'cancelled' { return [CiJobConclusion]::Cancelled }
        'skipped' { return [CiJobConclusion]::Skipped }
        'neutral' { return [CiJobConclusion]::Neutral }
        'timed_out' { return [CiJobConclusion]::TimedOut }
        'action_required' { return [CiJobConclusion]::ActionRequired }
        'startup_failure' { return [CiJobConclusion]::StartupFailure }
        'stale' { return [CiJobConclusion]::Stale }
        'abandoned' { return [CiJobConclusion]::Abandoned }
        '' { return [CiJobConclusion]::Unknown }
        default {
            # Throwing here crashed the gate itself (#2131): a PR whose select job never got a runner
            # showed a script exception instead of the job that did not run.
            $script:UnrecognizedConclusions[$Name] = $Value
            return [CiJobConclusion]::Unrecognized
        }
    }
}

function ConvertTo-RequiredBoolean {
    param([string] $Value, [string] $Name)
    if ($Value -ceq 'true') { return $true }
    if ($Value -ceq 'false') { return $false }
    throw "$Name must be the JSON boolean text true or false"
}

function Add-RequiredSuccess {
    param(
        [System.Collections.Generic.List[object]] $Requirements,
        [string] $Name,
        [CiJobConclusion] $Conclusion
    )
    [void] $Requirements.Add([pscustomobject]@{ Name = $Name; Conclusion = $Conclusion })
}

$gateStage = [CiGateStage] $Stage
$reuse = [CiValidationReuseScope] $ReuseScope
$requiresRuntimeValidation = ConvertTo-RequiredBoolean $RequiresValidation 'RequiresValidation'
$requiresTestsNow = ConvertTo-RequiredBoolean $RequiresTests 'RequiresTests'
$requiresGpuNow = ConvertTo-RequiredBoolean $RequiresGpu 'RequiresGpu'
$gpu = ConvertTo-CiJobConclusion $GpuResult 'required-gpu-contracts'
$verdictIsEnforced = ConvertTo-RequiredBoolean $VerdictEnforced 'VerdictEnforced'
$requiresPaperFidelityNow = ConvertTo-RequiredBoolean $RequiresPaperFidelity 'RequiresPaperFidelity'
$requiresNet471TestsNow = ConvertTo-RequiredBoolean $RequiresNet471Tests 'RequiresNet471Tests'

$requiresModelDoneNow = ConvertTo-RequiredBoolean $RequiresModelDone 'RequiresModelDone'
$modelDone = ConvertTo-CiJobConclusion $ModelDoneResult 'model-done'
$requiresKnownProblemsNow = ConvertTo-RequiredBoolean $RequiresKnownProblems 'RequiresKnownProblems'
$knownProblems = ConvertTo-CiJobConclusion $KnownProblemsResult 'known-problem-lists'

$source = ConvertTo-CiJobConclusion $SourceResult 'validation-source'
$select = ConvertTo-CiJobConclusion $SelectResult 'select-shards'
$build = ConvertTo-CiJobConclusion $BuildResult 'build'
$buildCompat = ConvertTo-CiJobConclusion $BuildCompatResult 'build-compat'
$tests = ConvertTo-CiJobConclusion $TestsResult 'reconcile-shard-attempts'
$regression = ConvertTo-CiJobConclusion $RegressionAnalysisResult 'test-regression-analysis'
$aggregate = ConvertTo-CiJobConclusion $AggregateAnalysisResult 'ci-test-analysis'
$sizeCheck = ConvertTo-CiJobConclusion $SizeCheckResult 'size-check'
$promotion = ConvertTo-CiJobConclusion $PromotionResult 'promote-ci-test-analysis'
$sonar = ConvertTo-CiJobConclusion $SonarResult 'sonarcloud'
$validationGate = ConvertTo-CiJobConclusion $ValidationGateResult 'validation-gate'
$paperFidelityPlan = ConvertTo-CiJobConclusion $PaperFidelityPlanResult 'paper-fidelity-plan'
$paperFidelity = ConvertTo-CiJobConclusion $PaperFidelityResult 'paper-fidelity'
$net471Tests = ConvertTo-CiJobConclusion $Net471TestsResult 'test-net471'

$requirements = [System.Collections.Generic.List[object]]::new()
Add-RequiredSuccess $requirements 'validation-source' $source

if ($gateStage -eq [CiGateStage]::Validation) {
    if ($reuse -ne [CiValidationReuseScope]::None) {
        throw 'the validation gate cannot mint new evidence from reused evidence'
    }
    Add-RequiredSuccess $requirements 'select-shards' $select
    if ($requiresRuntimeValidation) {
        Add-RequiredSuccess $requirements 'build' $build
        Add-RequiredSuccess $requirements 'build-compat' $buildCompat
        Add-RequiredSuccess $requirements 'test-regression-analysis' $regression
        Add-RequiredSuccess $requirements 'ci-test-analysis' $aggregate
        Add-RequiredSuccess $requirements 'size-check' $sizeCheck
        # net471 is the only framework whose runtime behaviour no shard exercises (#2855); a failure here is
        # never waved through by the regression verdict, which only judges the net10.0 shards.
        if ($requiresNet471TestsNow -or $net471Tests -ne [CiJobConclusion]::Skipped) {
            Add-RequiredSuccess $requirements 'test-net471' $net471Tests
        }
        if (-not $verdictIsEnforced -and ($requiresTestsNow -or $tests -ne [CiJobConclusion]::Skipped)) {
            Add-RequiredSuccess $requirements 'test-net10-sharded' $tests
        }
        if ($requiresModelDoneNow) { Add-RequiredSuccess $requirements 'model-done' $modelDone }
        if ($requiresPaperFidelityNow) {
            Add-RequiredSuccess $requirements 'paper-fidelity-plan' $paperFidelityPlan
            # Only a plan that succeeded has a mode worth reading. A plan with nothing to run skips the
            # slices on purpose; that skip is the success, so the slices are not required. A mode the
            # gate does not know is a wiring fault and is required (and reported) rather than waved through.
            if ($paperFidelityPlan -eq [CiJobConclusion]::Success) {
                $planMode = [PaperFidelityPlanMode]::None
                if (-not [Enum]::TryParse([PaperFidelityPlanMode], $PaperFidelityMode, $false, [ref] $planMode) -or
                    -not [Enum]::IsDefined([PaperFidelityPlanMode], $planMode) -or
                    $PaperFidelityMode -cnotmatch '^[A-Za-z]+$') {
                    $script:UnrecognizedConclusions['paper-fidelity-mode'] = $PaperFidelityMode
                    Add-RequiredSuccess $requirements 'paper-fidelity-mode' ([CiJobConclusion]::Unrecognized)
                }
                elseif ($planMode -ne [PaperFidelityPlanMode]::None) {
                    Add-RequiredSuccess $requirements 'paper-fidelity' $paperFidelity
                }
            }
        }
    }
}
else {
    switch ($reuse) {
        # SonarCloud is advisory: it is reported below but never required. Its instrumented build
        # did not finish on any PR or master push checked in 2026-09 (timeouts and lost runners),
        # so requiring it blocked every merge without ever producing an analysis.
        # CodeQL is not an input at all: it runs after merge from .github/workflows/codeql.yml,
        # never in the run this gate judges.
        ([CiValidationReuseScope]::None) {
            Add-RequiredSuccess $requirements 'validation-gate' $validationGate
        }
        ([CiValidationReuseScope]::Validation) {
            if ($requiresRuntimeValidation) {
                Add-RequiredSuccess $requirements 'promote-ci-test-analysis' $promotion
            }
        }
        ([CiValidationReuseScope]::Complete) {
            if ($requiresRuntimeValidation) {
                Add-RequiredSuccess $requirements 'promote-ci-test-analysis' $promotion
            }
        }
    }
}

# Outside the reuse switch: reused test evidence says nothing about what this change added to a list.
if ($gateStage -eq [CiGateStage]::Complete -and $requiresKnownProblemsNow) {
    Add-RequiredSuccess $requirements 'known-problem-lists' $knownProblems
}

# Kept outside the reuse switch: neither FullReuse nor a diagnostic report can satisfy a GPU
# requirement declared for this run. Certified exact-tree reuse declares no new execution obligation.
if ($requiresGpuNow) { Add-RequiredSuccess $requirements 'required-gpu-contracts' $gpu }
$failed = @($requirements | Where-Object Conclusion -ne ([CiJobConclusion]::Success))

# A job that was cancelled or never ran is not a job that failed. Telling them apart is the point of
# #2131: a run cancelled for lack of runners otherwise reads as a broken PR. TimedOut and StartupFailure are
# NOT in this set: a hang the change introduced times out, and an invalid workflow the change edited fails to
# start, so both stay failures the change may have caused. Unknown is NOT in it either: needs.<job>.result is
# never empty for a job that exists, so an empty value means the gate was called without that input -- a
# wiring fault to report as one, not a run to re-try.
$didNotComplete = @([CiJobConclusion]::Cancelled, [CiJobConclusion]::Abandoned, [CiJobConclusion]::Stale)
$incomplete = @($failed | Where-Object { $didNotComplete -contains $_.Conclusion })
# Jobs downstream of one that never ran report Skipped; they are not failures either. A Skipped required
# job with no incomplete job upstream is still a real gate failure (for example, required tests not run).
$hardFailures = @($failed | Where-Object {
        ($didNotComplete -notcontains $_.Conclusion) -and $_.Conclusion -ne [CiJobConclusion]::Skipped })
$onlyIncomplete = $incomplete.Count -gt 0 -and $hardFailures.Count -eq 0
$mode = if ($gateStage -eq [CiGateStage]::Validation) {
    if ($requiresRuntimeValidation) { 'runtime validation' } else { 'non-runtime validation' }
}
else {
    switch ($reuse) {
        ([CiValidationReuseScope]::None) { 'current-run validation' }
        ([CiValidationReuseScope]::Validation) { 'reused validation' }
        ([CiValidationReuseScope]::Complete) { 'reused complete CI' }
    }
}

$summary = [System.Collections.Generic.List[string]]::new()
[void] $summary.Add("## $Stage CI Gate")
[void] $summary.Add('')
[void] $summary.Add("Mode: $mode")
[void] $summary.Add('')
[void] $summary.Add('| Required job | Result |')
[void] $summary.Add('|---|---|')
foreach ($requirement in $requirements) {
    [void] $summary.Add("| $($requirement.Name) | $($requirement.Conclusion.ToString()) |")
}
if ($gateStage -eq [CiGateStage]::Complete) {
    [void] $summary.Add('')
    [void] $summary.Add("Advisory (not required): sonarcloud $($sonar.ToString())")
}
[void] $summary.Add('')
[void] $summary.Add($(if ($failed.Count -eq 0) { '**Gate PASSED**' } else { '**Gate FAILED**' }))
if ($failed.Count -eq 0 -and $gateStage -eq [CiGateStage]::Complete -and -not ($requiresRuntimeValidation -and $requiresTestsNow)) {
    # A green check on such a run says nothing about the code, so it says that itself.
    $notTested = 'No tests ran: this change reaches none.' + $(if ($LastTestedSha) { " Last tested commit: $($LastTestedSha.Substring(0, 10)), $LastTestedRunUrl" })
    [void] $summary.Add('')
    [void] $summary.Add("**$notTested**")
    Write-Host "::notice title=Tests not run::$notTested"
}
if ($onlyIncomplete) {
    [void] $summary.Add('')
    [void] $summary.Add("No required job reported a failure: $($incomplete.Count) did not run to completion " +
        '(cancelled, never assigned a runner, or stale). Re-run the failed jobs; nothing in the change is implicated yet.')
}
# In the requirements' own order, and only for required jobs, so the summary is stable from run to run and
# never names an advisory job that this stage does not gate on.
foreach ($requirement in $requirements) {
    if ($requirement.Conclusion -eq [CiJobConclusion]::Unknown) {
        [void] $summary.Add('')
        [void] $summary.Add("$($requirement.Name) reported no result: the gate was called without it, which is a " +
            'workflow wiring fault rather than a job that did not run.')
    }
    elseif ($requirement.Conclusion -eq [CiJobConclusion]::Unrecognized) {
        $raw = $script:UnrecognizedConclusions[$requirement.Name]
        [void] $summary.Add('')
        [void] $summary.Add("$($requirement.Name) reported an unrecognized conclusion '$raw', treated as not passing.")
    }
}

if ($SummaryFile) {
    $summary -join "`n" | Set-Content -LiteralPath $SummaryFile -Encoding utf8
}
else {
    $summary | Write-Host
}

if ($failed.Count -gt 0) {
    foreach ($failure in $failed) {
        $why = if ($didNotComplete -contains $failure.Conclusion) {
            'did not run to completion; re-run it'
        }
        elseif ($onlyIncomplete -and $failure.Conclusion -eq [CiJobConclusion]::Skipped) {
            'skipped because a job it needs did not run'
        }
        else {
            'expected Success'
        }
        Write-Host "::error title=$Stage CI Gate::Required job '$($failure.Name)' reported '$($failure.Conclusion)' ($why)."
    }
    exit 1
}
exit 0
