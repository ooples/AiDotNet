#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Lets the benchmark lock and release the graphics clock without administrator rights. Run once, as administrator.
.DESCRIPTION
    The driver changes clocks only for an administrator, and the runner service has no such rights and should not get them.
    This registers two tasks that run as SYSTEM and do one fixed thing each:
      <Name>Lock   nvidia-smi --id=<GPU> -lgc <MHz>,<MHz>
      <Name>Reset  nvidia-smi --id=<GPU> -rgc
    The runner account may start both and change neither. They have no schedule. -Uninstall removes them.
#>
param(
    [Parameter(Mandatory)] [ValidatePattern('^GPU-[0-9a-fA-F-]+$')] [string] $GpuId,
    [Parameter(Mandatory)] [ValidateRange(300, 3000)] [int] $ClockMhz,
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
    foreach ($suffix in 'Lock', 'Reset') { $folder.DeleteTask("$Name$suffix", 0) }
    return
}
$smi = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
if (-not (Test-Path -LiteralPath $smi)) { throw "$smi is missing." }
foreach ($action in @{ Suffix = 'Lock'; Arguments = "--id=$GpuId -lgc $ClockMhz,$ClockMhz" }, @{ Suffix = 'Reset'; Arguments = "--id=$GpuId -rgc" }) {
    $definition = $service.NewTask(0)
    $definition.RegistrationInfo.Description = 'Fixed graphics clock while AiDotNet measures speed.'
    $definition.Principal.RunLevel = 1
    $definition.Settings.ExecutionTimeLimit = 'PT1M'
    $definition.Settings.DisallowStartIfOnBatteries = $false
    $step = $definition.Actions.Create(0)
    $step.Path = $smi
    $step.Arguments = $action.Arguments
    # 6: create or update. 5: log on as a service account. The security descriptor gives the runner read and start only.
    $sddl = "O:BAG:SYD:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;GRGX;;;$RunnerSid)"
    [void] $folder.RegisterTaskDefinition("$Name$($action.Suffix)", $definition, 6, 'S-1-5-18', $null, 5, $sddl)
    Write-Host "$Name$($action.Suffix): $smi $($action.Arguments)"
}
