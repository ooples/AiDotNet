<#
.SYNOPSIS
    Cancels workflow runs whose commit has been replaced: older runs of open pull requests, runs of closed ones, and
    older Build & SonarCloud runs of master.
.DESCRIPTION
    Concurrency groups evict most outdated runs the moment a newer one is queued. They cannot do it when no newer run
    joins the group: GitHub starts no pull_request run, not even for `closed`, on a pull request that conflicts with its
    base; a workflow may key its group differently; and a re-run of a master push has a group of its own. This compares
    every active run with the live state instead.

    Never cancelled: a run of an open pull request's head commit, a run of master's tip, the newest master push run, and
    a merged pull request's Build & SonarCloud run (a master push may reuse its results; cancel-superseded-merged-runs.yml
    decides about those). Anything that cannot be read is left alone.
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
# The nightly full matrix takes about 100 minutes. One still unfinished after this long is waiting for runners, and is
# cancelled once master has moved on; a younger one is left, or an evening merge would cost the night its full run.
$nightlyHours = 6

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
    $open = @($Pulls | Where-Object { $_.state -ceq 'open' })
    if ($open.Count -gt 0) {
        if (@($open | Where-Object { $_.head.sha -ceq $Run.head_sha }).Count -gt 0) { return $null }
        return "#$($open[0].number) is now at $($open[0].head.sha.Substring(0, 9))"
    }
    # No pull request found is missing evidence, not a closed one.
    if ($Pulls.Count -eq 0) { return $null }
    $own = @($Pulls | Where-Object { $_.head.sha -ceq $Run.head_sha })
    if ($Run.path -ceq $buildWorkflow -and @($own | Where-Object { $_.merged_at -and (Test-ValidationBranch $_.base.ref) }).Count -gt 0) { return $null }
    $closed = if ($own.Count -gt 0) { $own[0] } else { $Pulls[0] }
    return "#$($closed.number) is closed"
}

# Why a Build & SonarCloud run of master is outdated, or $null. $Newest: the newest push run of master, finished or not.
function Get-MasterVerdict {
    param($Run, $Newest, [string] $Tip, [datetime] $Now)
    if ($null -eq $Newest -or $Run.head_sha -ceq $Tip -or $Run.id -eq $Newest.id) { return $null }
    $created = ConvertTo-Instant $Run.created_at
    # A re-run keeps its creation time, so a retried old push is older than the push that replaced it.
    if ($created -ge (ConvertTo-Instant $Newest.created_at)) { return $null }
    if ($Run.event -ceq 'schedule' -and ($Now - $created).TotalHours -lt $nightlyHours) { return $null }
    if ($Run.event -cnotin @('push', 'schedule')) { return $null }
    return "master has a newer push run, $($Newest.id) for $($Newest.head_sha.Substring(0, 9))"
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
    Assert-Verdict 'an older build of a merged PR' $true (& $pr (New-Run 1 $b) (New-Pull 1 'closed' $a $old))
    Assert-Verdict 'a build merged into a feature branch' $true (& $pr (New-Run 1 $a) (New-Pull 1 'closed' $a $old 'feat/x'))
    Assert-Verdict 'another workflow of a merged PR' $true (& $pr (New-Run 1 $a 'pull_request' $old '.github/workflows/codacy.yml') (New-Pull 1 'closed' $a $old))
    Assert-Verdict 'the close workflow itself' $false (& $pr (New-Run 1 $a 'pull_request' $old $closeWorkflows[0]) (New-Pull 1 'closed' $a))
    $newest = New-Run 9 $c 'push' $now.AddHours(-2).ToString('o')
    $master = { param($Run, $Newer = $newest) Get-MasterVerdict -Run $Run -Newest $Newer -Tip $c -Now $now }
    Assert-Verdict 'a retried old push' $true (& $master (New-Run 1 $a 'push'))
    Assert-Verdict 'the newest push' $false (& $master $newest)
    Assert-Verdict 'a nightly stuck behind a newer push' $true (& $master (New-Run 1 $a 'schedule'))
    Assert-Verdict 'a nightly that may still be running' $false (& $master (New-Run 1 $a 'schedule' $now.AddHours(-3).ToString('o')))
    Assert-Verdict 'a nightly of the tip' $false (& $master (New-Run 1 $c 'schedule'))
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

$now = [datetime]::UtcNow
$fields = '.workflow_runs[] | {id, name, path, event, status, head_sha, head_branch, created_at, repo: .head_repository.full_name, owner: .head_repository.owner.login} | tojson'
$active = @(foreach ($status in 'in_progress', 'queued', 'pending', 'waiting', 'requested') {
        Get-Api "repos/$Repository/actions/runs?status=$status&per_page=100" $fields
    }) | Sort-Object id -Unique
$outdated = [System.Collections.Generic.List[object]]::new()

$pullsByHead = @{}
foreach ($run in @($active | Where-Object { $_.event -ceq 'pull_request' })) {
    # A deleted fork leaves no head repository to look the pull request up by.
    if (-not $run.repo -or -not $run.head_branch) { continue }
    $key = "$($run.repo):$($run.head_branch)"
    if (-not $pullsByHead.ContainsKey($key)) {
        $head = [uri]::EscapeDataString("$($run.owner):$($run.head_branch)")
        $pullsByHead[$key] = @(Get-Api "repos/$Repository/pulls?state=all&head=$head&sort=updated&direction=desc&per_page=100" `
                '.[] | {number, state, merged_at, repo: .head.repo.full_name, head: {sha: .head.sha}, base: {ref: .base.ref}} | tojson' |
            Where-Object { $_.repo -ceq $run.repo })
    }
    $reason = Get-PullRequestVerdict -Run $run -Pulls $pullsByHead[$key] -Now $now
    if ($reason) { $outdated.Add([pscustomobject]@{ Run = $run; Reason = $reason }) }
}

$masterRuns = @($active | Where-Object { $_.path -ceq $buildWorkflow -and $_.head_branch -ceq 'master' -and $_.event -cin @('push', 'schedule') })
if ($masterRuns.Count -gt 0) {
    $tip = @(Get-Api "repos/$Repository/commits/master" '{sha} | tojson')[0].sha
    # Not paginated: the runs come newest first, and only the first is needed.
    $newest = gh api "repos/$Repository/actions/workflows/sonarcloud.yml/runs?branch=master&event=push&per_page=1" --jq '.workflow_runs[] | {id, head_sha, created_at} | tojson'
    if ($LASTEXITCODE -ne 0) { throw 'Could not read the newest master push run.' }
    $newest = if ($newest) { $newest | ConvertFrom-Json } else { $null }
    foreach ($run in $masterRuns) {
        $reason = Get-MasterVerdict -Run $run -Newest $newest -Tip $tip -Now $now
        if ($reason) { $outdated.Add([pscustomobject]@{ Run = $run; Reason = $reason }) }
    }
}

Write-Host "$(@($active).Count) active runs, $($outdated.Count) outdated."
foreach ($item in $outdated) {
    $run = $item.Run
    $verb = if ($DryRun) { 'Would cancel' } else { 'Cancelling' }
    Write-Host "$verb $($run.id) ($($run.name), $($run.event), $($run.head_branch) at $($run.head_sha.Substring(0, 9))): $($item.Reason)."
    if ($DryRun) { continue }
    gh run cancel $run.id --repo $Repository
    if ($LASTEXITCODE -ne 0) { Write-Host "::warning::Could not cancel run $($run.id); it may have just finished." }
}
exit 0
