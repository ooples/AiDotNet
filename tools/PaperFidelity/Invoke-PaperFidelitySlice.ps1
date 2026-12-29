<#
.SYNOPSIS
    Runs one slice of the paper-fidelity tests and leaves a machine-readable result for every case.

.DESCRIPTION
    The classes come from -ClassListFile (a pull request's reachable classes) or, without one, from discovering
    every class with a Category=PaperFidelity test (the full sweep). The slice owns every -SliceCount-th class of
    the sorted list, so the slices of one sweep cover each class exactly once.

    The slice's classes run in chunks of -ChunkSize, each chunk in its own test host under a wall-clock cap, the
    way heavy-timeout-nightly.yml runs its lane: a host's memory only grows across models, so a chunk bounds it,
    and a chunk that hangs or dies is reported on its own row instead of taking the slice with it.

    Results, all under -ResultsDirectory:
      paper-fidelity-<pid>.jsonl  one record per case, written by the tests themselves
                                  (tests/AiDotNet.Tests/ModelFamilyTests/Base/PaperFidelityResultLog.cs)
      chunkNNN.trx                the VSTest results of each chunk
      chunkNNN-load.trx           the same chunk's saved models, loaded in a new process
      slice-summary.json          per chunk: classes, exit, seconds; and the slice's wall time

    tools/PaperFidelity/ConvertTo-RuntimeFidelityBaseline.ps1 reads these.

    Exits 1 when any chunk failed (a test failed, timed out or the host died), 0 otherwise.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [int] $Slice,
    [Parameter(Mandatory)] [int] $SliceCount,
    [string] $ClassListFile = '',
    [string] $ResultsDirectory = 'artifacts/paper-fidelity',
    [int] $ChunkSize = 10,
    [int] $ChunkCapMinutes = 90,
    # harden-xunit-runner.ps1 turns theory pre-enumeration off, so a class's whole
    # Options_EachShouldChangeObservableBehaviour theory is ONE VSTest case and blame times all of its rows
    # together. At 15 minutes blame killed TortoiseTTS (23 options, ~18 min) and DreamerAgent mid-theory and the
    # classes queued behind them never ran (sweep 41587771162, slices 1 and 9). Kept under -ChunkCapMinutes so a
    # real hang is still named by blame before the cap kills the chunk.
    [int] $HangTimeoutMinutes = 60,
    # The slice's own budget, inside the job's timeout-minutes; a chunk that could not finish inside it is
    # recorded as not run rather than cancelled mid-way with no summary.
    [int] $BudgetMinutes = 330,
    # Only tests whose names contain one of these; none runs every paper-fidelity test.
    [ValidatePattern('^\w+$')] [string[]] $Tests = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($HangTimeoutMinutes -ge $ChunkCapMinutes) {
    throw "-HangTimeoutMinutes ($HangTimeoutMinutes) must be below -ChunkCapMinutes ($ChunkCapMinutes), or the cap kills a hung chunk before blame names the test."
}
. (Join-Path $PSScriptRoot 'PaperFidelity.ps1')

if ($ChunkSize -lt 1) { throw "ChunkSize must be positive, not $ChunkSize" }
$sliceStarted = Get-Date
$project = $script:PaperFidelityProject
$framework = $script:PaperFidelityFramework
$category = $script:PaperFidelityCategory
New-Item -ItemType Directory -Force -Path $ResultsDirectory | Out-Null
$resultsRoot = (Resolve-Path -LiteralPath $ResultsDirectory).Path

if ($ClassListFile) {
    $all = @(Get-Content -LiteralPath $ClassListFile | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    Write-Host "--- $($all.Count) class(es) from $ClassListFile ---"
}
else {
    Write-Host "--- discovering $category test classes ---"
    $all = @(Find-PaperFidelityClasses)
    Write-Host "--- $($all.Count) class(es) discovered ---"
}

$classes = @(Select-PaperFidelitySlice -Classes $all -Slice $Slice -SliceCount $SliceCount)
Write-Host "--- slice $Slice of ${SliceCount}: $($classes.Count) class(es) in chunks of $ChunkSize ---"

$memTotal = if (Test-Path -LiteralPath '/proc/meminfo') { Select-String -Path '/proc/meminfo' -Pattern '^MemTotal:\s+(\d+) kB' }
if ($null -ne $memTotal) {
    # The managed heap is capped below the runner's memory so an exhausted chunk fails with an
    # OutOfMemoryException in the host instead of the kernel killing the runner (see heavy-timeout-nightly.yml).
    $env:DOTNET_GCHeapHardLimit = '0x{0:X}' -f [long]([long]$memTotal.Matches[0].Groups[1].Value * 1024 * 0.7)
}
# Each option rebuilds several models; reclaim their short-lived heaps before the chunk reaches its cap.
$env:DOTNET_GCConserveMemory = '9'
$env:AIDOTNET_PAPER_FIDELITY_RESULTS = $resultsRoot
# The lifecycle check saves every model here; the second pass of a chunk loads them in a new process (ModelLifecycleGate.cs).
$env:AIDOTNET_LIFECYCLE_DIRECTORY = Join-Path ([IO.Path]::GetTempPath()) "lifecycle-$([guid]::NewGuid().ToString('N'))"

$rows = [Collections.Generic.List[object]]::new()
$failed = 0
$matched = 0
for ($i = 0; $i -lt $classes.Count; $i += $ChunkSize) {
    $chunk = @($classes[$i..([Math]::Min($i + $ChunkSize, $classes.Count) - 1)])
    $label = 'chunk{0:d3}' -f ($rows.Count + 1)
    if (((Get-Date) - $sliceStarted).TotalMinutes + $ChunkCapMinutes -gt $BudgetMinutes) {
        $rows.Add([pscustomobject]@{ chunk = $label; classes = $chunk; exit = 'not run (budget)'; seconds = 0 })
        $failed++
        Write-Host "$label -> not run: the slice's $BudgetMinutes-minute budget is spent"
        continue
    }

    $filter = "Category=$category&(" + (($chunk | ForEach-Object { "FullyQualifiedName~$_." }) -join '|') + ')'
    if ($Tests.Count -gt 0) { $filter += '&(' + (($Tests | ForEach-Object { "FullyQualifiedName~$_" }) -join '|') + ')' }
    $started = Get-Date
    Write-Host "::group::$label ($($chunk.Count)): $($chunk -join ', ')"
    & timeout --kill-after=60s "$($ChunkCapMinutes)m" `
        dotnet test $project -c Release --framework $framework --no-build --no-restore `
        --blame-hang --blame-hang-timeout "$($HangTimeoutMinutes)m" --blame-hang-dump-type none `
        --filter $filter `
        --logger "trx;LogFileName=$label.trx" `
        --logger 'console;verbosity=normal' `
        --results-directory $resultsRoot
    $exit = $LASTEXITCODE
    Write-Host '::endgroup::'
    # A filter that matches no test exits 0 too. Count the TRX's total (not 'executed': a chunk of skipped cases
    # legitimately executes none) and treat zero as a failure, so a renamed trait or class cannot pass silently.
    if ($exit -eq 0) {
        $trx = Join-Path $resultsRoot "$label.trx"
        $total = 0
        if (Test-Path $trx) {
            $counters = ([xml](Get-Content -Raw $trx)).TestRun.ResultSummary.Counters
            if ($counters) { $total = [int]$counters.total }
        }
        $matched += $total
        if ($total -eq 0 -and $Tests.Count -eq 0) {
            Write-Host "::error::$label matched no paper-fidelity test (filter: $filter)"
            $exit = 3
        }
    }
    if (Test-Path -LiteralPath $env:AIDOTNET_LIFECYCLE_DIRECTORY) {
        Write-Host "::group::$label, saved models in a new process"
        $env:AIDOTNET_LIFECYCLE_PHASE = 'load'
        # The first pass was admitted with one cap to spare; the load pass gets what is left of the slice's budget, so
        # that the two together never outlast it.
        $loadCapMinutes = [int][Math]::Floor([Math]::Min($ChunkCapMinutes, $BudgetMinutes - ((Get-Date) - $sliceStarted).TotalMinutes))
        try {
            if ($loadCapMinutes -lt 1) {
                Write-Host "::error::${label}: the slice's $BudgetMinutes-minute budget is spent, so the saved models were not loaded"
                if ($exit -eq 0) { $exit = 4 }
            }
            else {
                & timeout --kill-after=60s "$($loadCapMinutes)m" `
                    dotnet test $project -c Release --framework $framework --no-build --no-restore `
                    --blame-hang --blame-hang-timeout "$($HangTimeoutMinutes)m" --blame-hang-dump-type none `
                    --filter ($filter + '&FullyQualifiedName~AnswersLikeTheOriginal') `
                    --logger "trx;LogFileName=$label-load.trx" `
                    --logger 'console;verbosity=normal' `
                    --results-directory $resultsRoot
                if ($LASTEXITCODE -ne 0 -and $exit -eq 0) { $exit = $LASTEXITCODE }
                # A filter that matches nothing exits 0. Each load leaves a mark beside the saved answers.
                $saved = @(Get-ChildItem -LiteralPath $env:AIDOTNET_LIFECYCLE_DIRECTORY -File -Filter '*.answers')
                $forgotten = @($saved | Where-Object { -not (Test-Path -LiteralPath ($_.FullName -creplace '\.answers$', '.loaded')) })
                if ($forgotten.Count -gt 0) {
                    Write-Host "::error::${label}: $($forgotten.Count) of $($saved.Count) saved models were not loaded in the new process: $(@($forgotten | Select-Object -First 5 | ForEach-Object { $_.Name }) -join ', ')"
                    if ($exit -eq 0) { $exit = 5 }
                }
            }
        }
        finally {
            Remove-Item Env:AIDOTNET_LIFECYCLE_PHASE
            Remove-Item -LiteralPath $env:AIDOTNET_LIFECYCLE_DIRECTORY -Recurse -Force
        }
        Write-Host '::endgroup::'
    }
    $seconds = [int]((Get-Date) - $started).TotalSeconds
    # 124: timeout stopped the chunk at its cap; 137: SIGKILL (the kill-after escalation or the OOM killer).
    $described = switch ($exit) { 0 { '0' } 3 { 'no tests matched' } 4 { 'saved models not loaded (budget)' } 5 { 'saved models not loaded' } 124 { "timeout after $ChunkCapMinutes min" } 137 { 'SIGKILL (timeout escalation or OOM)' } default { [string] $exit } }
    if ($exit -ne 0) { $failed++ }
    $rows.Add([pscustomobject]@{ chunk = $label; classes = $chunk; exit = $described; seconds = $seconds })
    Write-Host "$label -> exit $described in ${seconds}s"
}

# With -Tests a chunk may hold none of the named tests, but a slice without any has a misspelled or renamed name.
if ($Tests.Count -gt 0 -and $classes.Count -gt 0 -and $matched -eq 0 -and $failed -eq 0) {
    Write-Host "::error::slice $Slice matched none of the tests $($Tests -join ', ')"
    $failed++
}

$wall = [int]((Get-Date) - $sliceStarted).TotalSeconds
[pscustomobject]@{
    schemaVersion = 1
    slice = $Slice
    sliceCount = $SliceCount
    classes = $classes.Count
    wallSeconds = $wall
    failedChunks = $failed
    chunks = $rows.ToArray()
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $resultsRoot 'slice-summary.json') -Encoding utf8

if ($env:GITHUB_STEP_SUMMARY) {
    $summary = @("## Paper fidelity - slice $Slice of $SliceCount", '',
        "$($classes.Count) class(es), $($rows.Count) chunk(s), $failed failed, ${wall}s wall.", '',
        '| Chunk | Exit | Seconds | Classes |', '|---|---|---:|---|')
    foreach ($r in $rows) {
        $summary += "| $($r.chunk) | $($r.exit) | $($r.seconds) | $(@($r.classes | ForEach-Object { $_.Substring($_.LastIndexOf('.') + 1) }) -join ', ') |"
    }
    $summary -join "`n" | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}

Write-Host "=== slice ${Slice}: $($rows.Count) chunk(s), $failed failed, ${wall}s ==="
exit $(if ($failed -gt 0) { 1 } else { 0 })
