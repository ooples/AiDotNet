<#
.SYNOPSIS
    Cancels workflow runs whose commit has been replaced: older runs of open pull requests, runs of closed ones, and
    older Build & SonarCloud runs of master.
.DESCRIPTION
    Concurrency groups evict most outdated runs the moment a newer one is queued. They cannot do it when no newer run
    joins the group: GitHub starts no pull_request run, not even for `closed`, on a pull request that conflicts with its
    base; a workflow may key its group differently; and a re-run of a master push has a group of its own. This compares
    every active run with the live state instead.

    Never cancelled: a run of an open pull request's head commit, a push run of master's tip, the newest master push run,
    a push run whose newer push run does not itself run every test (that would leave its code untested),
    the newest nightly run (only a newer nightly replaces a nightly; pushes and age do not), and a merged pull request's
    Build & SonarCloud run (a master push may reuse its results; cancel-superseded-merged-runs.yml decides about those).
    Anything that cannot be read is left alone.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory, ParameterSetName = 'Sweep')] [string] $Repository,
    [Parameter(ParameterSetName = 'Sweep')] [switch] $DryRun,
    [Parameter(Mandatory, ParameterSetName = 'SelfTest')] [switch] $SelfTest
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$buildWorkflow = '.github/workflows/sonarcloud.yml'
# These act on the close itself, so their runs always belong to a closed pull request.
$closeWorkflows = @('.github/workflows/cancel-on-pr-close.yml')
# A run younger than this is left for the next sweep: the pull request API may still show the previous head.
$graceMinutes = 2

function ConvertTo-Instant($Value) {
    if ($Value -is [datetime]) { return $Value.ToUniversalTime() }
    return [datetimeoffset]::Parse([string] $Value, [cultureinfo]::InvariantCulture).UtcDateTime
}

function Test-ValidationBranch([string] $Ref) { $Ref -ceq 'master' -or $Ref -ceq 'main' -or $Ref.StartsWith('ci-proof/', [StringComparison]::Ordinal) }

# Why a pull request run is outdated, or $null to keep it. $Pulls: every pull request, open or closed, from the run's
# head repository and branch.
function Get-PullRequestVerdict {
    param($Run, [AllowEmptyCollection()] [object[]] $Pulls, [datetime] $Now)
    if ($closeWorkflows -ccontains $Run.path) { return $null }
    if (($Now - (ConvertTo-Instant $Run.created_at)).TotalMinutes -lt $graceMinutes) { return $null }
    $own = @($Pulls | Where-Object { $_.head.sha -ceq $Run.head_sha })
    # Before the open pull requests: a merged one's branch may already carry the next one.
    if ($Run.path -ceq $buildWorkflow -and @($own | Where-Object { $_.merged_at -and (Test-ValidationBranch $_.base.ref) }).Count -gt 0) { return $null }
    $open = @($Pulls | Where-Object { $_.state -ceq 'open' })
    if ($open.Count -gt 0) {
        if (@($open | Where-Object { $_.head.sha -ceq $Run.head_sha }).Count -gt 0) { return $null }
        return "#$($open[0].number) is now at $($open[0].head.sha.Substring(0, 9))"
    }
    # No pull request found is missing evidence, not a closed one.
    if ($Pulls.Count -eq 0) { return $null }
    $closed = if ($own.Count -gt 0) { $own[0] } else { $Pulls[0] }
    return "#$($closed.number) is closed"
}

# Why a Build & SonarCloud run of master is outdated, or $null. $Newest: the newest run of master started by the same
# event, finished or not. $NewestTestsAll: that run executes every test, so it also tests the code of the runs before it.
function Get-MasterVerdict {
    param($Run, $Newest, [string] $Tip, [bool] $NewestTestsAll)
    if ($null -eq $Newest -or $Run.event -cnotin @('push', 'schedule') -or $Run.event -cne $Newest.event) { return $null }
    # A re-run keeps its creation time, so a retried old push is older than the push that replaced it.
    if ((ConvertTo-Instant $Run.created_at) -ge (ConvertTo-Instant $Newest.created_at)) { return $null }
    if ($Run.event -ceq 'push' -and ($Run.head_sha -ceq $Tip -or -not $NewestTestsAll)) { return $null }
    return "master has a newer $($Run.event) run, $($Newest.id) for $($Newest.head_sha.Substring(0, 9))"
}

# Whether a push run executes every test, from its own state and its jobs. Not once it ended without passing: its tests
# may never have started.
function Test-RunsEveryTest {
    param($Run, [AllowEmptyCollection()] [object[]] $Jobs)
    if ($Run.status -ceq 'completed' -and $Run.conclusion -cne 'success') { return $false }
    return @($Jobs | Where-Object { $_.name -ceq 'Resolve certified PR validation' } | ForEach-Object { $_.steps } |
        Where-Object { $_.name -ceq 'Run every test' -and $_.conclusion -ceq 'success' }).Count -gt 0
}

if ($SelfTest) {
    $now = [datetime]::new(2026, 12, 22, 18, 0, 0, [DateTimeKind]::Utc)
    $old = $now.AddHours(-9).ToString('o')
    $a = 'a' * 40; $b = 'b' * 40; $c = 'c' * 40
    function New-Run([long] $Id, [string] $Sha, [string] $Event = 'pull_request', [string] $Created = $old, [string] $Path = $buildWorkflow) {
        [pscustomobject]@{ id = $Id; head_sha = $Sha; event = $Event; created_at = $Created; path = $Path }
    }
    function New-Pull([int] $Number, [string] $State, [string] $Sha, $MergedAt = $null, [string] $Base = 'master') {
        [pscustomobject]@{ number = $Number; state = $State; merged_at = $MergedAt
            head = [pscustomobject]@{ sha = $Sha }; base = [pscustomobject]@{ ref = $Base } }
    }
    function Assert-Verdict([string] $Name, [bool] $Cancelled, $Verdict) {
        if (($null -ne $Verdict) -ne $Cancelled) { throw "${Name}: expected cancelled=$Cancelled, got '$Verdict'" }
    }
    $pr = { param($Run, $Pulls) Get-PullRequestVerdict -Run $Run -Pulls @($Pulls) -Now $now }
    Assert-Verdict 'the head of an open PR' $false (& $pr (New-Run 1 $a) (New-Pull 1 'open' $a))
    Assert-Verdict 'a replaced commit' $true (& $pr (New-Run 1 $a) (New-Pull 1 'open' $b))
    Assert-Verdict 'a head shared by a second open PR' $false (& $pr (New-Run 1 $a) @((New-Pull 1 'open' $b), (New-Pull 2 'open' $a)))
    Assert-Verdict 'a branch reused after a close' $true (& $pr (New-Run 1 $a) @((New-Pull 2 'open' $b), (New-Pull 1 'closed' $a)))
    Assert-Verdict 'a run too young to judge' $false (& $pr (New-Run 1 $a 'pull_request' $now.AddMinutes(-1).ToString('o')) (New-Pull 1 'open' $b))
    Assert-Verdict 'a closed PR' $true (& $pr (New-Run 1 $a) (New-Pull 1 'closed' $a))
    Assert-Verdict 'no PR found' $false (& $pr (New-Run 1 $a) @())
    Assert-Verdict 'a build master may reuse' $false (& $pr (New-Run 1 $a) (New-Pull 1 'closed' $a $old))
    Assert-Verdict 'a build master may reuse, its branch reused' $false (& $pr (New-Run 1 $a) @((New-Pull 2 'open' $b), (New-Pull 1 'closed' $a $old)))
    Assert-Verdict 'an older build of a merged PR, its branch reused' $true (& $pr (New-Run 1 $c) @((New-Pull 2 'open' $b), (New-Pull 1 'closed' $a $old)))
    Assert-Verdict 'an older build of a merged PR' $true (& $pr (New-Run 1 $b) (New-Pull 1 'closed' $a $old))
    Assert-Verdict 'a build merged into a feature branch' $true (& $pr (New-Run 1 $a) (New-Pull 1 'closed' $a $old 'feat/x'))
    Assert-Verdict 'another workflow of a merged PR' $true (& $pr (New-Run 1 $a 'pull_request' $old '.github/workflows/codacy.yml') (New-Pull 1 'closed' $a $old))
    Assert-Verdict 'the close workflow itself' $false (& $pr (New-Run 1 $a 'pull_request' $old $closeWorkflows[0]) (New-Pull 1 'closed' $a))
    $newest = New-Run 9 $c 'push' $now.AddHours(-2).ToString('o')
    $master = { param($Run, $Newer = $newest, $TestsAll = $true) Get-MasterVerdict -Run $Run -Newest $Newer -Tip $c -NewestTestsAll $TestsAll }
    # A code commit's run, then a documentation push: replaced only when that push runs every test.
    $resolver = { param($Conclusion) [pscustomobject]@{ name = 'Resolve certified PR validation'; steps = @([pscustomobject]@{ name = 'Run every test'; conclusion = $Conclusion }) } }
    $running = [pscustomobject]@{ status = 'in_progress'; conclusion = $null }
    $docs = { param($State, $Jobs) & $master (New-Run 1 $a 'push') $newest (Test-RunsEveryTest $State @($Jobs)) }
    Assert-Verdict 'code, then a docs push that skips the tests' $false (& $docs $running (& $resolver 'skipped'))
    Assert-Verdict 'code, then a docs push that has not decided yet' $false (& $docs $running @())
    Assert-Verdict 'code, then a docs push that runs every test' $true (& $docs $running (& $resolver 'success'))
    Assert-Verdict 'code, then a full run that was cancelled' $false (& $docs ([pscustomobject]@{ status = 'completed'; conclusion = 'cancelled' }) (& $resolver 'success'))
    Assert-Verdict 'a retried old push' $true (& $master (New-Run 1 $a 'push'))
    Assert-Verdict 'the newest push' $false (& $master $newest)
    Assert-Verdict 'a retry of the tip' $false (& $master (New-Run 1 $c 'push'))
    $nightly = New-Run 8 $c 'schedule' $now.AddHours(-1).ToString('o')
    Assert-Verdict 'a nightly replaced by a newer nightly' $true (& $master (New-Run 1 $a 'schedule') $nightly)
    Assert-Verdict 'a nightly of the same commit as the newer one' $true (& $master (New-Run 1 $c 'schedule') $nightly)
    Assert-Verdict 'the newest nightly' $false (& $master $nightly $nightly)
    Assert-Verdict 'an old nightly behind newer pushes only' $false (& $master (New-Run 1 $a 'schedule' $now.AddDays(-3).ToString('o')))
    Assert-Verdict 'the newest nightly unknown' $false (& $master (New-Run 1 $a 'schedule') $null)
    Assert-Verdict 'a push older than the newest nightly' $false (& $master (New-Run 1 $a 'push') $nightly)
    Assert-Verdict 'a manual run' $false (& $master (New-Run 1 $a 'workflow_dispatch'))
    Assert-Verdict 'the newest push unknown' $false (& $master (New-Run 1 $a 'push') $null)
    Write-Host 'Stop-OutdatedRuns self-test passed.'
    exit 0
}

function Get-Api([string] $Path, [string] $Query) {
    for ($try = 1; ; $try++) {
        $json = gh api --paginate $Path --jq $Query
        if ($LASTEXITCODE -eq 0) { return @($json | Where-Object { $_ } | ForEach-Object { $_ | ConvertFrom-Json }) }
        if ($try -ge 4) { throw "GitHub API request failed: $Path" }
        Start-Sleep -Seconds (5 * $try)
    }
}

# Every pull request, open or closed, from the run's head repository and branch.
function Get-RunPulls($Run) {
    $head = [uri]::EscapeDataString("$($Run.owner):$($Run.head_branch)")
    Get-Api "repos/$Repository/pulls?state=all&head=$head&sort=updated&direction=desc&per_page=100" `
        '.[] | {number, state, merged_at, repo: .head.repo.full_name, head: {ref: .head.ref, sha: .head.sha}, base: {ref: .base.ref}} | tojson' |
        Where-Object { $_.repo -ceq $Run.repo -and $_.head.ref -ceq $Run.head_branch }
}

$now = [datetime]::UtcNow
$fields = '.workflow_runs[] | {id, name, path, event, status, head_sha, head_branch, created_at, repo: .head_repository.full_name, owner: .head_repository.owner.login} | tojson'
$active = @(foreach ($status in 'in_progress', 'queued', 'pending', 'waiting', 'requested') {
        Get-Api "repos/$Repository/actions/runs?status=$status&per_page=100" $fields
    }) | Sort-Object id -Unique
$outdated = [System.Collections.Generic.List[object]]::new()

# Ordinal, unlike @{}: branches may differ only in case.
$pullsByHead = [System.Collections.Generic.Dictionary[string, object[]]]::new([StringComparer]::Ordinal)
foreach ($run in @($active | Where-Object { $_.event -ceq 'pull_request' })) {
    # A deleted fork leaves no head repository to look the pull request up by.
    if (-not $run.repo -or -not $run.head_branch) { continue }
    $key = "$($run.repo):$($run.head_branch)"
    if (-not $pullsByHead.ContainsKey($key)) { $pullsByHead[$key] = @(Get-RunPulls $run) }
    $reason = Get-PullRequestVerdict -Run $run -Pulls $pullsByHead[$key] -Now $now
    if ($reason) { $outdated.Add([pscustomobject]@{ Run = $run; Reason = $reason }) }
}

$masterRuns = @($active | Where-Object { $_.path -ceq $buildWorkflow -and $_.head_branch -ceq 'master' -and $_.event -cin @('push', 'schedule') })
if ($masterRuns.Count -gt 0) {
    $tip = @(Get-Api "repos/$Repository/commits/master" '{sha} | tojson')[0].sha
    $newest = @{}
    foreach ($trigger in 'push', 'schedule') {
        # Not paginated: the runs come newest first, and only the first is needed.
        $json = gh api "repos/$Repository/actions/workflows/sonarcloud.yml/runs?branch=master&event=$trigger&per_page=1" --jq '.workflow_runs[] | {id, event, head_sha, created_at, status, conclusion} | tojson'
        if ($LASTEXITCODE -ne 0) { throw "Could not read the newest $trigger run of master." }
        $newest[$trigger] = if ($json) { $json | ConvertFrom-Json } else { $null }
    }
    $testsAll = $false
    if ($newest['push'] -and @($masterRuns | Where-Object { $_.event -ceq 'push' -and $_.id -ne $newest['push'].id }).Count -gt 0) {
        $testsAll = Test-RunsEveryTest $newest['push'] @(Get-Api "repos/$Repository/actions/runs/$($newest['push'].id)/jobs?per_page=100" `
                '.jobs[] | {name, steps: [.steps[]? | {name, conclusion}]} | tojson')
    }
    foreach ($run in $masterRuns) {
        $reason = Get-MasterVerdict -Run $run -Newest $newest[$run.event] -Tip $tip -NewestTestsAll $testsAll
        if ($reason) { $outdated.Add([pscustomobject]@{ Run = $run; Reason = $reason }) }
    }
}

Write-Host "$(@($active).Count) active runs, $($outdated.Count) outdated."
foreach ($item in $outdated) {
    $run = $item.Run
    # Since the list was made, the pull request may have been reopened or its head moved back to this run's commit.
    if ($run.event -ceq 'pull_request' -and -not (Get-PullRequestVerdict -Run $run -Pulls @(Get-RunPulls $run) -Now $now)) {
        Write-Host "Keeping $($run.id): it is current again."
        continue
    }
    $verb = if ($DryRun) { 'Would cancel' } else { 'Cancelling' }
    Write-Host "$verb $($run.id) ($($run.name), $($run.event), $($run.head_branch) at $($run.head_sha.Substring(0, 9))): $($item.Reason)."
    if ($DryRun) { continue }
    gh run cancel $run.id --repo $Repository
    if ($LASTEXITCODE -ne 0) { Write-Host "::warning::Could not cancel run $($run.id); it may have just finished." }
}
exit 0
