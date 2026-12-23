<#
.SYNOPSIS
    Narrows the shard selection to the test classes a change can reach, from the Build job's output.

.DESCRIPTION
    select-shards chooses whole shards from line coverage, and every shard executes the shared base
    classes, so in practice it ran 50-164 of 164 shards on every pull request. This runs in the Build
    job, where the compiled assemblies already are, and asks TypeImpact (tools/TestImpact/TypeImpact)
    which test classes the change can reach through the type-reference graph. Each shard is narrowed
    to the selected classes it owns and a shard owning none is skipped.

    It only ever narrows a decision select-shards has already made to run tests. It passes that
    decision through unchanged when:
      - the event is not a pull request or a push (schedules, dispatches and the coverage run
        feed the nightly and the map, which need everything);
      - a post-merge push is re-running a delta select-shards computed from the pull request run;
      - a stacked pull request selected with master's map (MAP_LINEAGE_REF): that selection covers
        everything the stack adds to master, which the diff against the base branch cannot see;
      - TypeImpact cannot map every changed file (a non-C# file, a generator input, a source with
        no compiled type) or fails in any way. Paths select-shards classifies as NonRuntime or
        BuildOnly (documentation, analyzer and pack baselines, benchmark projects, reference-data
        scripts) are left out of its input first, so they never cause this; a non-C# file
        select-shards itself escalates on (a project, props or data file) still does, because
        narrowing would undo that escalation.
    The nightly full matrix on master is the net for what static reachability cannot see
    (reflection over a type name).

    Writes matrix, ledger_matrix, skipped and impact_mode to GITHUB_OUTPUT.

    Layer 2 (ShardPacking.ps1, repository variable TEST_IMPACT_REPACK). With `on`, a pull request or merge
    queue run's slices - narrowed or passed through - are packed into time-balanced jobs and the matrix
    output holds the packed jobs; ledger_matrix and skipped still list shards. With `report` the packing
    is computed and written to -PackPlanFile and the matrix is untouched. Unset or `off`, none of it runs.
    Any failure while packing leaves the matrix one job per shard.
#>
[CmdletBinding()]
param(
    [string] $Repository = (Get-Location).Path,
    # Where the built test output lives; the checkout itself unless testing against another build.
    [string] $BuildRoot = '',
    [string] $PlanFile = 'type-impact-plan.json',
    # What actually runs after this script's post-processing (for the selection report). The plan file lists
    # candidates for every manifest shard; this records the chosen intersection, passthrough, and any narrowing
    # undone to fit the output limit.
    [string] $EffectiveFile = 'type-impact-effective.json',
    # Job outputs are capped at 1 MB in total, measured in UTF-16 (two bytes per ASCII character), and
    # matrix and ledger_matrix carry the same shards; narrowed filters are un-narrowed, largest first,
    # until both together fit under this. 400,000 characters is ~800 KB, which leaves room for the job's
    # other outputs. The former 800,000 counted characters as bytes: #2272's plan passed it and still
    # failed the job with "Job outputs exceed 1,048,576 bytes".
    [int] $MaxMatrixCharacters = 400000,
    # Layer 2 (ShardPacking.ps1): what repacking does, or would do, to this run's matrix. Written only when
    # TEST_IMPACT_REPACK is report or on and the run is in scope; the Build job uploads it as shard-pack-plan.
    [string] $PackPlanFile = 'shard-pack-plan.json'
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# select-shards' chosen matrix. CI passes it as a file (SELECTED_MATRIX_PATH): a large selection outgrows Linux's
# 128 KiB limit on one environment string. SELECTED_MATRIX still works for callers that pass it inline. An unreadable
# file reads as empty, which falls through to the same passthrough as an empty or unparsable matrix.
$selectedMatrixJson = if ($env:SELECTED_MATRIX_PATH) {
    try { Get-Content -LiteralPath $env:SELECTED_MATRIX_PATH -Raw -ErrorAction Stop } catch { '' }
} else { $env:SELECTED_MATRIX }

function Get-RepackedMatrix {
    <#
        Layer 2: the matrix with its slices packed into time-balanced jobs, as JSON, or $null to leave the matrix one
        job per shard. $null whenever TEST_IMPACT_REPACK is not 'on' (unset and 'off' compute nothing; 'report'
        computes the packing and records it), the run is out of scope, nothing would share a job, the packed matrix
        does not fit a job output beside -OtherOutputCharacters, or anything at all goes wrong.
    #>
    param([object[]] $Slices, [hashtable] $PlanShards = @{}, [int] $OtherOutputCharacters = 0)
    # Unset or off: nothing below runs, not even loading the packing code.
    if ("$($env:TEST_IMPACT_REPACK)".Trim().ToLowerInvariant() -cnotin @('report', 'on')) { return $null }
    try {
        . (Join-Path $PSScriptRoot 'ShardPacking.ps1')
        $mode = Get-ShardRepackMode $env:TEST_IMPACT_REPACK
        if ($mode -ceq 'off') { return $null }
        $scope = Get-ShardRepackScope -EventName $env:GITHUB_EVENT_NAME -CoverageEverywhere $env:COLLECT_COVERAGE_EVERYWHERE
        if (-not $scope.InScope) { Write-Host "shard repacking: $($scope.Why)"; return $null }
        if (@($Slices).Count -eq 0) { return $null }

        $tablePath = if ($env:SHARD_TIMING_TABLE) { $env:SHARD_TIMING_TABLE } else { Join-Path $Repository 'shard-timing-table.json' }
        $weights = Get-ShardPackWeights -ShardScriptPath (Join-Path $Repository '.github/scripts/Invoke-Shard.ps1')
        $result = New-ShardPackPlan -Slices @($Slices) -Table (Read-ShardTimingTable -Path $tablePath) -PlanShards $PlanShards `
            -HeavyNames $weights.Heavy -AloneNames $weights.Timing -Mode $mode -EventName ([string] $env:GITHUB_EVENT_NAME)
        $plan = $result.Plan
        $json = $null
        $applied = ''
        if ($mode -cne 'on') { $applied = 'would run as' }
        elseif ($plan.packedJobs -eq 0) { $applied = 'run unpacked (no two slices fit one job) as' }
        else {
            $candidate = ConvertTo-Json -InputObject @($result.Matrix) -Depth 8 -Compress
            if (($candidate.Length + $OtherOutputCharacters) -gt $MaxMatrixCharacters) {
                Write-Host "::warning::the packed matrix ($($candidate.Length) characters) does not fit a job output - one job per shard"
                $applied = 'run unpacked (the packed matrix does not fit a job output), but would run as'
            }
            else {
                # A packed matrix is trusted only after the packing rules pass their own known-answer checks here,
                # as narrowing is trusted only after TypeImpact passes its own.
                & pwsh -NoProfile -File (Join-Path $PSScriptRoot 'Test-ShardPacking.ps1') -RulesOnly | Out-Host
                $rules = $LASTEXITCODE
                $global:LASTEXITCODE = 0
                if ($rules -ne 0) { throw 'the packing rules failed their self-test' }
                $json = $candidate
                $applied = 'run as'
            }
        }
        $plan['applied'] = [bool] $json
        ConvertTo-Json -InputObject $plan -Depth 8 | Set-Content -LiteralPath (Join-Path $Repository $PackPlanFile) -Encoding utf8
        $summary = Get-ShardPackSummary -Plan $plan -Applied $applied
        if ($env:GITHUB_STEP_SUMMARY) { "`n$summary" | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8 }
        Write-Host "shard repacking ($mode): $($plan.slices) slice(s) $applied $(@($plan.jobs).Count) job(s), $($plan.packedJobs) packed"
        return $json
    }
    catch {
        Write-Host "::warning::shard repacking unavailable ($($_.Exception.Message)) - one job per shard"
        return $null
    }
}

function Write-Output-Value([string] $Name, [string] $Value) {
    "$Name=$Value" | Out-File -FilePath $env:GITHUB_OUTPUT -Append -Encoding utf8
}

function Write-Effective([string] $Mode, [string] $Why, $Shards) {
    # Report-only and never fatal: the matrix outputs above are what the workflow consumes.
    try {
        # A pass-through with no matrix hands $null (or entries without a name); under strict mode reading .name
        # off those threw, so the report was lost with a "property 'name' cannot be found" warning.
        $rows = @(foreach ($shard in @($Shards | Where-Object { $null -ne $_ })) {
            $narrowed = [bool] ($shard.PSObject.Properties['narrowed'] -and $shard.narrowed)
            [pscustomobject]@{
                name = $(if ($shard.PSObject.Properties['name']) { [string] $shard.name } else { '' })
                narrowed = $narrowed
                classes = $(if ($narrowed -and $shard.PSObject.Properties['narrowedClasses']) { [int] $shard.narrowedClasses } else { $null })
            }
        })
        ConvertTo-Json -InputObject ([pscustomobject]@{ schemaVersion = 1; mode = $Mode; reason = $Why; shards = $rows }) -Depth 4 |
            Set-Content -LiteralPath (Join-Path $Repository $EffectiveFile) -Encoding utf8
    }
    catch { Write-Host "::warning::effective test-level selection not recorded: $($_.Exception.Message)" }
}

function Write-Passthrough([string] $Why) {
    # Passing through is a success. A native command this script tolerated (TypeImpact, yq) leaves its exit code in
    # $LASTEXITCODE, and the Actions pwsh wrapper ends the step with `exit $LASTEXITCODE`, so without this reset
    # the step failed after deliberately falling back.
    $global:LASTEXITCODE = 0
    Write-Host "test-level selection not applied: $Why - keeping the shard selection as chosen"
    # Publish nothing for the selection itself: every consumer reads `needs.build.outputs.X || needs.select-shards
    # .outputs.X`, so an empty value IS the passthrough. Re-publishing select-shards' matrices here added their full
    # size to this job's outputs, which a large selection pushes past GitHub's 1,048,576-byte (UTF-16) job cap.
    $passed = @(try { @($selectedMatrixJson | ConvertFrom-Json) } catch { @() })
    # The one exception, and only with TEST_IMPACT_REPACK=on: the chosen selection repacked into time-balanced jobs
    # (Layer 2). It carries the same shards once, so it is the size select-shards' own matrix already was, and
    # ledger_matrix and skipped still fall back to select-shards. Empty in every other case, as before.
    $repacked = $null
    if ($env:REQUIRES_SHARDS -eq 'true' -and $passed.Count -gt 0) { $repacked = Get-RepackedMatrix -Slices $passed }
    Write-Output-Value 'matrix' $(if ($repacked) { $repacked } else { '' })
    Write-Output-Value 'ledger_matrix' ''
    Write-Output-Value 'skipped' ''
    Write-Output-Value 'impact_mode' 'passthrough'
    Write-Effective 'passthrough' $Why $passed
    "### Test-level selection`n`nNot applied: $Why." | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}

function Get-InertChangedPaths([string] $Base) {
    # Select-Shards' path classifier, the same one the Select shards job applies. NonRuntime and BuildOnly paths
    # cannot change what any test executes; every other category (and any failure) keeps the path.
    $classifier = Join-Path $Repository 'tools/TestImpact/Select-Shards.ps1'
    if (-not (Test-Path -LiteralPath $classifier)) { return @() }
    $out = Join-Path ([IO.Path]::GetTempPath()) 'type-impact-path-classification.json'
    try {
        & pwsh -NoProfile -File $classifier -ClassifyOnly -BaseSha $Base -OutFile $out | Out-Host
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $out)) { return @() }
        $result = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
        $impacts = $result.PSObject.Properties['pathImpacts']
        if ($null -eq $impacts -or $null -eq $impacts.Value) { return @() }
        return @($impacts.Value.PSObject.Properties |
            Where-Object { [string] $_.Value -cin @('NonRuntime', 'BuildOnly') } | ForEach-Object Name)
    }
    catch {
        Write-Host "path classification unavailable ($($_.Exception.Message)); every changed path stays a type-impact input"
        return @()
    }
    finally { $global:LASTEXITCODE = 0 }
}

if (-not $BuildRoot) { $BuildRoot = $Repository }
$eventName = [string] $env:GITHUB_EVENT_NAME
if ($env:COLLECT_COVERAGE_EVERYWHERE -eq 'true') { Write-Passthrough 'coverage-everywhere run'; return }
if ($eventName -notin @('pull_request', 'push')) { Write-Passthrough "event '$eventName' runs the full selection"; return }
if ($env:FULL_MATRIX -ceq 'true') { Write-Passthrough 'an earlier commit holds untested code'; return }
if ($eventName -eq 'push' -and $env:DELTA_MODE -ceq 'Partial') { Write-Passthrough 'post-merge delta re-run'; return }
if ($env:REQUIRES_SHARDS -ne 'true') { Write-Passthrough 'no test shards were required'; return }
# A stacked pull request selected with another branch's map (MAP_LINEAGE_REF, Download the shard map): select-shards
# chose for everything the stack adds to that branch, but the diff below is against this pull request's own base, so
# TypeImpact would drop the shards only the base branch's changes reach while the rest kept the matrix nonempty.
if (-not [string]::IsNullOrWhiteSpace($env:MAP_LINEAGE_REF)) {
    Write-Passthrough "the shard selection used the map of '$($env:MAP_LINEAGE_REF)' for a stacked pull request and covers what the stack adds to it, which a diff against this pull request's base cannot see"
    return
}

try {
    # The change is the merge commit against its first parent: for a pull request, refs/pull/N/merge
    # against the base actually tested; for a push, the landed commit against the previous tip.
    $parents = @(((& git rev-list --parents -n 1 HEAD) -join ' ').Split(' ', [StringSplitOptions]::RemoveEmptyEntries))
    if ($LASTEXITCODE -ne 0 -or $parents.Count -lt 2) { throw 'HEAD has no parent to diff against' }
    if ($eventName -eq 'pull_request' -and ($parents.Count -ne 3 -or $parents[2] -cne $env:PR_HEAD_SHA)) {
        throw 'the checkout is not the pull request merge commit'
    }

    # Written with WriteAllLines, not piped to Set-Content: a pipeline with no input never runs Set-Content, so a
    # change with no C# edits (a workflow-only PR) left no diff file at all and TypeImpact died opening it.
    $changes = Join-Path ([IO.Path]::GetTempPath()) 'type-impact-changes.txt'
    $changeLines = @(& git -c core.quotepath=false diff --no-renames --name-status $parents[1] HEAD)
    if ($LASTEXITCODE -ne 0) { throw 'git diff failed' }
    # A path the shard selector proves cannot affect a test (documentation, an unreferenced tool or test project,
    # a .github file only GitHub reads, .editorconfig, a public API or element-wise baseline, a benchmark source) is
    # not a type-impact input: TypeImpact cannot map a non-C#
    # file, so one such file used to pass the whole decision through. Classification that fails removes nothing.
    $inert = @(Get-InertChangedPaths -Base $parents[1])
    if ($inert.Count -gt 0) {
        $inertSet = [Collections.Generic.HashSet[string]]::new([string[]] $inert, [StringComparer]::Ordinal)
        $changeLines = @($changeLines | Where-Object { -not $inertSet.Contains(([string] $_).Split("`t")[-1]) })
        Write-Host "left out $($inert.Count) path(s) that cannot affect a test: $(@($inert | Select-Object -First 5) -join ', ')"
    }
    [IO.File]::WriteAllLines($changes, [string[]] $changeLines)
    # Line-level diff, for the const edits the type graph cannot follow.
    $diff = Join-Path ([IO.Path]::GetTempPath()) 'type-impact-changes.diff'
    $diffLines = @(& git -c core.quotepath=false diff --no-renames -U0 $parents[1] HEAD -- '*.cs')
    if ($LASTEXITCODE -ne 0) { throw 'git diff -U0 failed' }
    [IO.File]::WriteAllLines($diff, [string[]] $diffLines)

    $all = @(yq -o=json -I=0 '.shard' (Join-Path $Repository '.github/test-shards.yml') | ConvertFrom-Json)
    if ($all.Count -eq 0) { throw 'test-shards.yml yielded no shards' }
    $manifest = Join-Path ([IO.Path]::GetTempPath()) 'type-impact-shards.json'
    # The paper-fidelity lane is planned alongside the shards so its pull-request jobs can run only the
    # classes this change reaches (tools/PaperFidelity/PaperFidelity.ps1). It is not a test-shards.yml shard:
    # the matrix below is built from $all, so the ordinary test jobs never run it.
    . (Join-Path $PSScriptRoot '../PaperFidelity/PaperFidelity.ps1')
    ConvertTo-Json -InputObject (@($all) + @(Get-PaperFidelityImpactEntry)) -Depth 6 | Set-Content -LiteralPath $manifest -Encoding utf8

    # Known-answer cases over a compiled fixture; a selector that fails them must not narrow anything.
    & pwsh -NoProfile -File (Join-Path $Repository 'tools/TestImpact/TypeImpact/Test-TypeImpact.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'TypeImpact failed its self-test' }
    # A generator change maps through its generated output when Build-GeneratorBase.ps1 built the merge base;
    # without that build it stays unmappable and the coverage selection is kept.
    $generatorArguments = @('--unmappable', 'src/AiDotNet.Generators/')
    if ($env:TYPE_IMPACT_BASE_BIN -and (Test-Path -LiteralPath $env:TYPE_IMPACT_BASE_BIN)) {
        $generatorArguments = @('--base-bin', $env:TYPE_IMPACT_BASE_BIN, '--base-repo', $env:TYPE_IMPACT_BASE_REPO,
            '--generator-root', 'src/AiDotNet.Generators/', '--generator-tests', 'AiDotNet.Tests.Generators.')
    }
    $tool = Join-Path $Repository 'tools/TestImpact/TypeImpact/TypeImpact.csproj'
    & dotnet run --project $tool -c Release --no-build -- `
        --repo $BuildRoot `
        --bin (Join-Path $BuildRoot 'tests/AiDotNet.Tests/bin/Release/net10.0') `
        --bin (Join-Path $BuildRoot 'tests/AiDotNet.Serving.Tests/bin/Release/net10.0') `
        --project 'tests/AiDotNet.Tests/AiDotNetTests.csproj=AiDotNetTests' `
        --project 'tests/AiDotNet.Serving.Tests/AiDotNet.Serving.Tests.csproj=AiDotNet.Serving.Tests' `
        @generatorArguments `
        --unmappable "tools/" `
        --changes $changes --diff $diff --shards $manifest --out $PlanFile
    if ($LASTEXITCODE -ne 0) { throw "TypeImpact exited $LASTEXITCODE" }
    $plan = Get-Content -LiteralPath $PlanFile -Raw | ConvertFrom-Json
}
catch {
    Write-Host "::warning::test-level selection unavailable ($($_.Exception.Message))"
    Write-Passthrough 'TypeImpact could not produce a plan'
    return
}

if (-not $plan.resolved) {
    $first = @($plan.unresolved | Select-Object -First 3 | ForEach-Object { "$($_.path) ($($_.reason))" }) -join '; '
    Write-Passthrough "$(@($plan.unresolved).Count) changed file(s) cannot be mapped to types, e.g. $first"
    return
}

# Only ever narrow: a shard select-shards did not choose (a deferred nightly sweep, one outside the
# coverage selection) never runs here, however TypeImpact reaches it.
try {
    $chosen = [Collections.Generic.HashSet[string]]::new(
        [string[]] @($selectedMatrixJson | ConvertFrom-Json | ForEach-Object { [string] $_.name } | Where-Object { $_ }),
        [StringComparer]::Ordinal)
}
catch { $chosen = $null }
if ($null -eq $chosen -or $chosen.Count -eq 0) { Write-Passthrough 'the chosen shard matrix is empty or unreadable'; return }

$byName = @{}
foreach ($entry in @($plan.shards)) { $byName[[string] $entry.name] = $entry }
$narrowedShards = [Collections.Generic.List[object]]::new()
foreach ($shard in $all) {
    if (-not $chosen.Contains([string] $shard.name)) { continue }
    $entry = $byName[[string] $shard.name]
    if ($null -eq $entry -or -not $entry.run) { continue }
    $copy = $shard.PSObject.Copy()
    if ($entry.narrowed) {
        $copy.filter = [string] $entry.filter
        $copy | Add-Member -NotePropertyName narrowed -NotePropertyValue $true -Force
        $copy | Add-Member -NotePropertyName narrowedClasses -NotePropertyValue ([int] $entry.classes) -Force
    }
    $narrowedShards.Add($copy)
}

if ($narrowedShards.Count -eq 0) {
    # Nothing the change touches is reachable from a test. Rare enough (dead code, an unused
    # option) that running the chosen selection is cheaper than proving the empty plan right.
    Write-Passthrough 'no test class reaches the changed types'
    return
}

. (Join-Path $Repository 'tools/TestImpact/CiWorkloadKinds.ps1')
$runnable = Complete-CiWorkloadSelection -All $all -Selected @($narrowedShards) -RequiresValidation $true -Escalated $false
if ($runnable.Escalated) { Write-Passthrough 'the narrowed selection has no ordinary ledger-producing shard'; return }
$workloads = Split-CiWorkloads -Shards @($runnable.Shards)

function ConvertTo-MatrixJson($Shards) { ConvertTo-Json -InputObject @($Shards) -Depth 6 -Compress }
function Measure-Outputs { (ConvertTo-MatrixJson $tests).Length + (ConvertTo-MatrixJson $runnable.LedgerShards).Length }
$selfHostedCount = if ([string]::IsNullOrWhiteSpace($env:SELF_HOSTED_LABEL)) { 0 } else { [int] $env:SELF_HOSTED_SHARDS }
$selfHostedHeavy = if ([string]::IsNullOrWhiteSpace($env:SELF_HOSTED_HEAVY_LABEL)) { 0 } else { [int] $env:SELF_HOSTED_HEAVY_SHARDS }
$tests = @(Set-CiShardRunners -Shards @($workloads.Tests) -Count $selfHostedCount -Label $env:SELF_HOSTED_LABEL `
    -HeavyCount $selfHostedHeavy -HeavyLabel $env:SELF_HOSTED_HEAVY_LABEL -HeavyNames (Get-CanonicalHeavyShardNames))
while ((Measure-Outputs) -gt $MaxMatrixCharacters) {
    $widest = $tests | Where-Object { $_.PSObject.Properties['narrowed'] -and $_.narrowed } |
        Sort-Object { $_.narrowedClasses } -Descending | Select-Object -First 1
    if ($null -eq $widest) { break }
    $original = $all | Where-Object { $_.name -ceq $widest.name } | Select-Object -First 1
    $widest.filter = $original.filter
    $widest.narrowed = $false
}
$json = ConvertTo-MatrixJson $tests
if ((Measure-Outputs) -gt $MaxMatrixCharacters) { Write-Passthrough 'the narrowed matrix does not fit a job output'; return }

$running = [Collections.Generic.HashSet[string]]::new([string[]] @($runnable.Shards.name), [StringComparer]::Ordinal)
$skipped = @($all | Where-Object { -not $running.Contains([string] $_.name) } | ForEach-Object { $_.name -replace '[\\/:*?"<>|\s-]+', '_' })

# Layer 2: with TEST_IMPACT_REPACK=on the narrowed slices are packed into time-balanced jobs. Everything below still
# describes shards - ledger_matrix, skipped, the effective file and the summary - because a packed job reports each
# slice under its own shard name. Unset, 'off' and 'report' leave $json exactly as it is.
$ledgerJson = ConvertTo-Json -InputObject @($runnable.LedgerShards) -Depth 6 -Compress
$repacked = Get-RepackedMatrix -Slices $tests -PlanShards $byName -OtherOutputCharacters $ledgerJson.Length
if ($repacked) { $json = $repacked }

Write-Output-Value 'matrix' $json
Write-Output-Value 'ledger_matrix' $ledgerJson
Write-Output-Value 'skipped' (ConvertTo-Json -InputObject @($skipped) -Depth 3 -Compress)
Write-Output-Value 'impact_mode' 'narrowed'
Write-Effective 'narrowed' '' $tests

$narrowedCount = @($tests | Where-Object { $_.PSObject.Properties['narrowed'] -and $_.narrowed }).Count
$lines = @(
    '### Test-level selection', '',
    "**$($tests.Count)** of $($all.Count) shards run ($narrowedCount narrowed to the affected classes); " +
        "$($plan.selectedTestClasses) of $($plan.totalTestClasses) test classes selected from $($plan.changedTypes) changed type(s).", '',
    '| Shard | Classes |', '|---|---|'
)
foreach ($shard in $tests) {
    $classes = if ($shard.PSObject.Properties['narrowed'] -and $shard.narrowed) { [string] $shard.narrowedClasses } else { 'whole shard' }
    $lines += "| $($shard.name) | $classes |"
}
($lines -join "`n") | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
Write-Host "test-level selection: $($tests.Count) of $($all.Count) shard(s), $narrowedCount narrowed"
