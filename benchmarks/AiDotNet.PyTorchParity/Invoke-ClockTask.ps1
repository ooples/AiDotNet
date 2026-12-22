# Starts one of the two clock tasks that Install-ClockTasks.ps1 registered, waits for it and exits with its result.
param([Parameter(Mandatory)] [string] $Name, [Parameter(Mandatory)] [string] $Expected)
$ErrorActionPreference = 'Stop'
$service = New-Object -ComObject Schedule.Service
$service.Connect()
$task = $service.GetFolder('\').GetTask($Name)
$arguments = $task.Definition.Actions.Item(1).Arguments
if ($arguments -cne $Expected) { Write-Output "The task $Name runs '$arguments', not '$Expected'."; exit 1 }
$before = $task.LastRunTime
[void] $task.Run($null)
$deadline = [DateTime]::UtcNow.AddSeconds(30)
do {
    Start-Sleep -Milliseconds 250
    $task = $service.GetFolder('\').GetTask($Name)
    # 3: ready, so no longer queued (2) or running (4). LastRunTime has a resolution of one second.
    if ($task.State -eq 3 -and $task.LastRunTime -ge $before -and $task.LastTaskResult -ne 267011) {
        Write-Output "$Name exited $($task.LastTaskResult)."
        exit $task.LastTaskResult
    }
} while ([DateTime]::UtcNow -lt $deadline)
Write-Output "$Name did not finish within 30 seconds."
exit 1
