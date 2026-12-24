#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Lets the benchmark lock and release the graphics clock without administrator rights. Run once, as administrator.
.DESCRIPTION
    The driver changes clocks only for an administrator, and the runner service has no such rights and should not get them.
    This registers three tasks that run as SYSTEM and do one fixed thing each:
      <Name>Lock      nvidia-smi --id=<GPU> -lgc <MHz>,<MHz>
      <Name>Reset     nvidia-smi --id=<GPU> -rgc, also at every start of Windows
      <Name>Watchdog  waits -MaximumMinutes, then does the same as Reset. Starting it again starts the wait again.
    Invoke-ClockTask.ps1 starts the watchdog before every lock, so a killed job cannot leave the clock locked for longer.
    The runner account may start all three and change none. -Uninstall removes them.
#>
param(
    [Parameter(Mandatory)] [ValidatePattern('^GPU-[0-9a-fA-F-]+$')] [string] $GpuId,
    [Parameter(Mandatory)] [ValidateRange(300, 3000)] [int] $ClockMhz,
    [ValidateRange(5, 240)] [int] $MaximumMinutes = 60,
    [string] $Name = 'AiDotNetGpuClock',
    # S-1-5-20 is NETWORK SERVICE, the account of the runner services.
    [string] $RunnerSid = 'S-1-5-20',
    [switch] $Uninstall
)
$ErrorActionPreference = 'Stop'
$service = New-Object -ComObject Schedule.Service
$service.Connect()
$folder = $service.GetFolder('\')
if ($Uninstall) {
    foreach ($suffix in 'Lock', 'Reset', 'Watchdog') { $folder.DeleteTask("$Name$suffix", 0) }
    return
}
$smi = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
if (-not (Test-Path -LiteralPath $smi)) { throw "$smi is missing." }
$powershell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$reset = @{ Path = $smi; Arguments = "--id=$GpuId -rgc" }
$tasks = [ordered]@{
    Lock     = @(@{ Path = $smi; Arguments = "--id=$GpuId -lgc $ClockMhz,$ClockMhz" })
    Reset    = @($reset)
    Watchdog = @(@{ Path = $powershell; Arguments = "-NoProfile -NonInteractive -Command Start-Sleep -Seconds $(60 * $MaximumMinutes)" }, $reset)
}
foreach ($suffix in $tasks.Keys) {
    $definition = $service.NewTask(0)
    $definition.RegistrationInfo.Description = 'Fixed graphics clock while AiDotNet measures speed.'
    $definition.Principal.RunLevel = 1
    $definition.Settings.DisallowStartIfOnBatteries = $false
    $definition.Settings.StopIfGoingOnBatteries = $false
    $definition.Settings.ExecutionTimeLimit = if ($suffix -eq 'Watchdog') { "PT$($MaximumMinutes + 5)M" } else { 'PT1M' }
    # 3: a new start replaces the running instance, which restarts the watchdog's wait.
    $definition.Settings.MultipleInstances = 3
    # 8: at the start of Windows.
    if ($suffix -eq 'Reset') { [void] $definition.Triggers.Create(8) }
    foreach ($step in $tasks[$suffix]) {
        $action = $definition.Actions.Create(0)
        $action.Path = $step.Path
        $action.Arguments = $step.Arguments
        Write-Host "$Name${suffix}: $($step.Path) $($step.Arguments)"
    }
    # 6: create or update. 5: log on as a service account. The security descriptor gives the runner read and start only.
    $sddl = "O:BAG:SYD:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;GRGX;;;$RunnerSid)"
    [void] $folder.RegisterTaskDefinition("$Name$suffix", $definition, 6, 'S-1-5-18', $null, 5, $sddl)
}
