# Decides, at run time, where the control jobs that need the calling job run, and writes it as the step output
# control_runs_on (a JSON runs-on value). See Get-ControlRunsOn in CiWorkloadKinds.ps1. Untrusted code (a fork or
# bot pull request) and any failure to read the runners or the queue go to '"ubuntu-latest"'; this never fails the
# job, because the hosted pool is always a valid answer.
param(
    [Parameter(Mandatory)] [string] $Repository,
    [Parameter(Mandatory)] [long] $RunId,
    [Parameter(Mandatory)] [bool] $Trusted,
    [string] $Token = '',
    [string] $Config = '',
    [string] $OutputPath = $env:GITHUB_OUTPUT
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/CiWorkloadKinds.ps1"
$hosted = '"ubuntu-latest"'
$value = $hosted
try {
    if (-not $Trusted) {
        Write-Host 'Control jobs: hosted (fork or bot code never runs on a self-hosted machine).'
    }
    elseif ([string]::IsNullOrWhiteSpace($Token)) {
        Write-Host 'Control jobs: hosted (no SELF_HOSTED_RUNNER_TOKEN to read the runners).'
    }
    else {
        $labels = Get-ControlRoutingLabels -Config $Config
        $runners = Get-SelfHostedRunners -Repository $Repository -Token $Token
        $state = Get-ControlRouteState -Repository $Repository -Token $Token -Labels @($labels.Control, $labels.Cpu) -RunId $RunId `
            -RoutingJobNames @('Resolve certified PR validation', 'Plan terminal runner infrastructure recovery')
        $route = Get-ControlRunsOn -Config $Config -Runners $runners -Pending $state.Pending -Claimants $state.Claimants
        $value = $route.Value
        Write-Host "Control jobs: $($route.Tier) -> $value. $($route.Reason)"
    }
}
catch {
    Write-Host "Control routing failed, so the control jobs run hosted: $($_.Exception.Message)"
    $value = $hosted
}
if (-not [string]::IsNullOrWhiteSpace($OutputPath)) { "control_runs_on=$value" | Out-File -FilePath $OutputPath -Append -Encoding utf8 }
else { Write-Output $value }
