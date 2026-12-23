<#
.SYNOPSIS
    Decides whether the first jobs of new runs may use our own control runner, and frees runs that wait for it while it
    is offline or busy for too long.
.DESCRIPTION
    The first job of a run has no earlier job that could look for a free runner, so its runs-on can only read a
    repository variable. A variable that names a runner goes stale: in #2845 dozens of runs queued behind one machine
    (#2866). This one names a run instead: CI_CONTROL_LEASE_UNTIL_RUN holds a run id, and only runs with a lower id use
    the control runner. Run ids only rise, so the lease ends by itself, even when nothing is left to withdraw it.

    -Renew runs on the control runner, so a renewal proves that the machine works. It withdraws the lease when its own
    job had to wait too long, because the runner is then busy.
    -Rescue runs on a hosted runner. When all control runners are offline or occupied past the grace period it withdraws the lease and restarts the runs whose
    first job is waiting there. A second attempt never uses the lease.

    Whether a run may use the runner at all (never a fork's or a bot's) is decided in the workflows; the self-test
    checks that each of them has the same condition. Any failure leaves the lease to end, and the jobs run hosted.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory, ParameterSetName = 'Renew')] [switch] $Renew,
    [Parameter(Mandatory, ParameterSetName = 'Rescue')] [switch] $Rescue,
    [Parameter(Mandatory, ParameterSetName = 'Renew')] [Parameter(Mandatory, ParameterSetName = 'Rescue')] [string] $Repository,
    [Parameter(Mandatory, ParameterSetName = 'Renew')] [long] $RunId,
    [Parameter(Mandatory, ParameterSetName = 'SelfTest')] [switch] $SelfTest
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$variable = 'CI_CONTROL_LEASE_UNTIL_RUN'
$controlLabel = 'aidotnet-control'
$leaseMinutes = 45
$maxWaitMinutes = 5
$rescueAfterMinutes = 10
# The jobs that read the lease, by workflow.
$leasedJobs = @{
    '.github/workflows/sonarcloud.yml'          = 'Resolve certified PR validation'
    '.github/workflows/copilot-review-gate.yml' = 'select-runner'
    '.github/workflows/pr-title-lint.yml'       = 'select-runner'
    '.github/workflows/website-claims.yml'      = 'select-runner'
}
$leaseExpression = '${{ fromJSON((!github.event.pull_request || (github.event.pull_request.head.repo.full_name == github.repository && ' +
    "github.event.pull_request.user.type != 'Bot')) && github.run_attempt == 1 && github.run_id < fromJSON(vars.$variable || '0') && " +
    "'[`"self-hosted`",`"linux`",`"x64`",`"$controlLabel`"]' || '`"ubuntu-latest`"') }}"

function ConvertTo-Instant($Value) {
    if ($Value -is [datetime]) { return $Value.ToUniversalTime() }
    return [datetimeoffset]::Parse([string] $Value, [cultureinfo]::InvariantCulture).UtcDateTime
}

# The run id the lease ends at, or 0 for no lease. $Runs: recent runs, whose ids and times give the current rate of ids.
function Get-Lease {
    param([AllowEmptyCollection()] [object[]] $Runs, [datetime] $Now, [double] $WaitedMinutes)
    if ($WaitedMinutes -gt $maxWaitMinutes -or $Runs.Count -lt 2) { return [long] 0 }
    $sorted = @($Runs | Sort-Object { [long] $_.id })
    $first = $sorted[0]; $last = $sorted[-1]
    $seconds = ((ConvertTo-Instant $last.created_at) - (ConvertTo-Instant $first.created_at)).TotalSeconds
    if ($seconds -lt 60) { return [long] 0 }
    $rate = ([long] $last.id - [long] $first.id) / $seconds
    $sinceLast = [Math]::Max(0, ($Now - (ConvertTo-Instant $last.created_at)).TotalSeconds)
    return [long] ([long] $last.id + $rate * ($sinceLast + 60 * $leaseMinutes))
}

# Whether a queued run's first job is waiting for the control runner.
function Test-Stranded {
    param($Run, [AllowEmptyCollection()] [object[]] $Jobs, [datetime] $Now)
    if ([int] $Run.run_attempt -ne 1 -or -not $leasedJobs.ContainsKey([string] $Run.path)) { return $false }
    if (($Now - (ConvertTo-Instant $Run.created_at)).TotalMinutes -lt $rescueAfterMinutes) { return $false }
    return @($Jobs | Where-Object { $_.name -ceq $leasedJobs[[string] $Run.path] -and $_.status -ceq 'queued' -and
            @($_.labels) -ccontains $controlLabel }).Count -gt 0
}

function Test-AvailableControl([object[]] $Runners) {
    return @($Runners | Where-Object { $_.status -ceq 'online' -and $_.busy -eq $false -and @($_.labels) -ccontains $controlLabel }).Count -gt 0
}

if ($SelfTest) {
    function Assert-Equal([string] $Name, $Expected, $Actual) {
        if ($Expected -cne $Actual) { throw "${Name}: expected '$Expected', got '$Actual'" }
    }
    $now = [datetime]::new(2026, 12, 23, 4, 0, 0, [DateTimeKind]::Utc)
    $runs = @(
        [pscustomobject]@{ id = 51000600000; created_at = $now.AddMinutes(-10).ToString('o') }
        [pscustomobject]@{ id = 51000000000; created_at = $now.AddMinutes(-20).ToString('o') }
    )
    # 1,000 ids a second: 10 minutes since the last run, then 45 minutes of lease.
    Assert-Equal 'a lease of 45 minutes' ([long] 51003900000) (Get-Lease $runs $now 0.5)
    Assert-Equal 'a busy runner' ([long] 0) (Get-Lease $runs $now 6)
    $busy = @{ status = 'online'; busy = $true; labels = @($controlLabel) }
    $idle = @{ status = 'online'; busy = $false; labels = @($controlLabel) }
    Assert-Equal 'all runners occupied' $false (Test-AvailableControl @($busy))
    Assert-Equal 'one runner free' $true (Test-AvailableControl @($busy, $idle))
    Assert-Equal 'no recent runs' ([long] 0) (Get-Lease @() $now 0.5)
    Assert-Equal 'runs too close together' ([long] 0) (Get-Lease @($runs[0], $runs[0]) $now 0.5)

    $build = '.github/workflows/sonarcloud.yml'
    $stuck = [pscustomobject]@{ path = $build; run_attempt = 1; created_at = $now.AddMinutes(-15).ToString('o') }
    $job = { param($Name, $Status, $Labels) [pscustomobject]@{ name = $Name; status = $Status; labels = $Labels } }
    $own = @('self-hosted', 'linux', 'x64', $controlLabel)
    $waiting = & $job $leasedJobs[$build] 'queued' $own
    Assert-Equal 'a stranded run' $true (Test-Stranded $stuck @($waiting) $now)
    Assert-Equal 'a first job that waits hosted' $false (Test-Stranded $stuck @(& $job $leasedJobs[$build] 'queued' @('ubuntu-latest')) $now)
    Assert-Equal 'a first job that runs' $false (Test-Stranded $stuck @(& $job $leasedJobs[$build] 'in_progress' $own) $now)
    # Restarting a run at a later job would throw away its finished work.
    Assert-Equal 'a later job' $false (Test-Stranded $stuck @(& $job 'Select shards' 'queued' $own) $now)
    $young = [pscustomobject]@{ path = $build; run_attempt = 1; created_at = $now.AddMinutes(-5).ToString('o') }
    Assert-Equal 'a young run' $false (Test-Stranded $young @($waiting) $now)
    $second = [pscustomobject]@{ path = $build; run_attempt = 2; created_at = $stuck.created_at }
    Assert-Equal 'a second attempt' $false (Test-Stranded $second @($waiting) $now)

    $root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $users = @(Get-ChildItem (Join-Path $root '.github/workflows') -File | Where-Object { (Get-Content $_.FullName -Raw).Contains("vars.$variable") } |
        ForEach-Object { ".github/workflows/$($_.Name)" } | Sort-Object)
    Assert-Equal 'the workflows that read the lease' (@($leasedJobs.Keys | Sort-Object) -join ' ') ($users -join ' ')
    foreach ($path in $users) {
        $lines = @(Get-Content (Join-Path $root $path) | Where-Object { $_.Contains("vars.$variable") })
        Assert-Equal "the condition in $path" "    runs-on: $leaseExpression" ($lines -join "`n")
    }
    Write-Host 'Update-ControlLease self-test passed.'
    exit 0
}

function Invoke-Api([string[]] $Arguments) {
    $json = gh api @Arguments
    if ($LASTEXITCODE -ne 0) { throw "GitHub API request failed: $($Arguments -join ' ')" }
    return @($json | Where-Object { $_ } | ForEach-Object { $_ | ConvertFrom-Json })
}

# The workflow token cannot reach repository variables or runners, so these calls use RUNNER_TOKEN.
function Invoke-WithRunnerToken([scriptblock] $Call) {
    $own = $env:GH_TOKEN
    try { $env:GH_TOKEN = $env:RUNNER_TOKEN; & $Call }
    finally { $env:GH_TOKEN = $own }
}

function Set-Lease([long] $Until) {
    Invoke-WithRunnerToken {
        gh api --silent -X PATCH "repos/$Repository/actions/variables/$variable" -f "name=$variable" -f "value=$Until" 2>$null
        if ($LASTEXITCODE -eq 0) { return }
        gh api --silent -X POST "repos/$Repository/actions/variables" -f "name=$variable" -f "value=$Until"
        if ($LASTEXITCODE -ne 0) { throw "Could not write $variable. SELF_HOSTED_RUNNER_TOKEN needs Variables: read and write." }
    }
}

if ([string]::IsNullOrWhiteSpace($env:RUNNER_TOKEN)) { Write-Host 'No SELF_HOSTED_RUNNER_TOKEN: the first jobs stay hosted.'; exit 0 }
$now = [datetime]::UtcNow

if ($Renew) {
    $job = @(Invoke-Api @("repos/$Repository/actions/runs/$RunId/jobs?per_page=100", '--jq',
            '.jobs[] | {status, labels, created_at, started_at} | tojson') |
            Where-Object { $_.status -ceq 'in_progress' -and @($_.labels) -ccontains $controlLabel })
    if ($job.Count -ne 1) { throw 'This job was not found on the control runner, so it cannot renew the lease.' }
    $waited = ((ConvertTo-Instant $job[0].started_at) - (ConvertTo-Instant $job[0].created_at)).TotalMinutes
    $runs = @(Invoke-Api @("repos/$Repository/actions/runs?per_page=100", '--jq', '.workflow_runs[] | {id, created_at} | tojson'))
    $until = Get-Lease -Runs $runs -Now $now -WaitedMinutes $waited
    Set-Lease $until
    $what = if ($until) { "first jobs may use it for $leaseMinutes minutes, up to run $until" } else { 'first jobs run hosted' }
    Write-Host ('This job waited {0:n1} minutes for the control runner: {1}.' -f $waited, $what)
    exit 0
}

$online = @(Invoke-WithRunnerToken {
        Invoke-Api @('--paginate', "repos/$Repository/actions/runners?per_page=100", '--jq', '.runners[] | {status, busy, labels: [.labels[].name]} | tojson')
    } | Where-Object { $_.status -ceq 'online' -and @($_.labels) -ccontains $controlLabel })
if (Test-AvailableControl $online) { Write-Host 'A control runner is idle.'; exit 0 }

$withdrawn = $online.Count -eq 0
if ($withdrawn) {
    Set-Lease 0
    Write-Host '::warning::No control runner is online. First jobs run hosted.'
}
$queued = @(Invoke-Api @('--paginate', "repos/$Repository/actions/runs?status=queued&per_page=100", '--jq',
        '.workflow_runs[] | {id, name, path, run_attempt, created_at, head_branch} | tojson') |
        Where-Object { $leasedJobs.ContainsKey([string] $_.path) })
foreach ($run in $queued) {
    $jobs = @(Invoke-Api @("repos/$Repository/actions/runs/$($run.id)/jobs?per_page=100", '--jq', '.jobs[] | {name, status, labels} | tojson'))
    if (-not (Test-Stranded -Run $run -Jobs $jobs -Now $now)) { continue }
    if (-not $withdrawn) {
        Set-Lease 0
        $withdrawn = $true
    }
    Write-Host "Restarting $($run.id) ($($run.name), $($run.head_branch)): its first job waited for an unavailable control runner."
    gh run cancel $run.id --repo $Repository
    if ($LASTEXITCODE -ne 0) { Write-Host "::warning::Could not cancel run $($run.id)."; continue }
    # Only a completed run can be started again.
    for ($try = 0; $try -lt 12; $try++) {
        Start-Sleep -Seconds 5
        if (@(Invoke-Api @("repos/$Repository/actions/runs/$($run.id)", '--jq', '{status} | tojson'))[0].status -ceq 'completed') { break }
    }
    gh api --silent -X POST "repos/$Repository/actions/runs/$($run.id)/rerun"
    if ($LASTEXITCODE -ne 0) { Write-Host "::error::Run $($run.id) was cancelled but could not be started again. Rerun it by hand." }
}
exit 0
