# Decides, at run time, where the jobs that need the calling job run, and writes each decision as a step output (a
# JSON runs-on value). -Kind Control: one output for a light control job (Get-ControlRunsOn). -Kind Build: one output
# per build job, each taking a free aidotnet-cpu slot while one is left (Get-BuildRunsOn). See CiWorkloadKinds.ps1.
# Untrusted code (a fork or bot pull request) and any failure to read the runners or the queue go to
# '"ubuntu-latest"'; this never fails the job, because the hosted pool is always a valid answer.
param(
    [Parameter(Mandatory)] [string] $Repository,
    [Parameter(Mandatory)] [long] $RunId,
    [Parameter(Mandatory)] [bool] $Trusted,
    [ValidateSet('Control', 'Build')] [string] $Kind = 'Control',
    [string[]] $Outputs = @('control_runs_on'),
    [string] $Token = '',
    [string] $Config = '',
    [string] $OutputPath = $env:GITHUB_OUTPUT
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/CiWorkloadKinds.ps1"
# The routing steps of sonarcloud.yml and the slots each may take (their names must match the workflow's step names).
$routingSteps = @{ 'Route select-shards' = 1; 'Route builds' = 2; 'Route reconcile-shard-attempts' = 1 }
$hosted = '"ubuntu-latest"'
$values = @($Outputs | ForEach-Object { $hosted })
try {
    if (-not $Trusted) {
        Write-Host 'Routed hosted: fork or bot code never runs on a self-hosted machine.'
    }
    elseif ([string]::IsNullOrWhiteSpace($Token)) {
        Write-Host 'Routed hosted: no SELF_HOSTED_RUNNER_TOKEN to read the runners.'
    }
    else {
        $labels = Get-ControlRoutingLabels -Config $Config
        $runners = Get-SelfHostedRunners -Repository $Repository -Token $Token
        # The runner of this very job is free again before the jobs it routes start.
        foreach ($runner in @($runners | Where-Object { $_ -and $env:RUNNER_NAME -and $_.name -ceq $env:RUNNER_NAME })) { $runner.busy = $false }
        $state = Get-SettledControlRouteState -ScanArguments @{ Repository = $Repository; Token = $Token
            Labels = @($labels.Control, $labels.Cpu); RunId = $RunId; RoutingSteps = $routingSteps
            OwnRunner = [string] $env:RUNNER_NAME }
        $routes = if ($Kind -ceq 'Build') {
            Get-BuildRunsOn -Config $Config -Runners $runners -Pending $state.Pending -Claimants $state.Claimants -Count $Outputs.Count
        }
        else {
            @($Outputs | ForEach-Object { Get-ControlRunsOn -Config $Config -Runners $runners -Pending $state.Pending -Claimants $state.Claimants })
        }
        for ($i = 0; $i -lt $Outputs.Count; $i++) {
            $values[$i] = $routes[$i].Value
            Write-Host "$($Outputs[$i]): $($routes[$i].Tier) -> $($values[$i]). $($routes[$i].Reason)"
        }
    }
}
catch {
    Write-Host "Routing failed, so these jobs run hosted: $($_.Exception.Message)"
    $values = @($Outputs | ForEach-Object { $hosted })
}
for ($i = 0; $i -lt $Outputs.Count; $i++) {
    if (-not [string]::IsNullOrWhiteSpace($OutputPath)) { "$($Outputs[$i])=$($values[$i])" | Out-File -FilePath $OutputPath -Append -Encoding utf8 }
    else { Write-Output "$($Outputs[$i])=$($values[$i])" }
}
