# Dot-source from both workflow emission and its regression tests.
enum CiWorkloadKind {
    Tests
    ParameterSweep
    ModelShape
}

function Get-CiWorkloadKind {
    param([Parameter(Mandatory)] [object] $Shard)
    if ($Shard -is [Collections.IDictionary]) {
        if (-not $Shard.Contains('workload')) { return [CiWorkloadKind]::Tests }
        $value = $Shard['workload']
    }
    else {
        $property = $Shard.PSObject.Properties['workload']
        if ($null -eq $property) { return [CiWorkloadKind]::Tests }
        $value = $property.Value
    }
    # Reject numeric enum aliases and misspellings instead of silently dropping a workload.
    if ($value -isnot [string] -or
        $value -cnotin [Enum]::GetNames([CiWorkloadKind])) {
        throw "Unknown workload kind for '$($Shard.name)'."
    }
    return [CiWorkloadKind] $value
}

function Split-CiWorkloads {
    param([Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Shards)
    $tests = [Collections.Generic.List[object]]::new()
    $sweeps = [Collections.Generic.List[object]]::new()
    $shapes = [Collections.Generic.List[object]]::new()
    foreach ($shard in $Shards) {
        switch (Get-CiWorkloadKind $shard) {
            ([CiWorkloadKind]::Tests) { $tests.Add($shard) }
            ([CiWorkloadKind]::ParameterSweep) { $sweeps.Add($shard) }
            ([CiWorkloadKind]::ModelShape) { $shapes.Add($shard) }
        }
    }
    return [pscustomobject]@{ Tests = $tests.ToArray(); ParameterSweep = $sweeps.ToArray(); ModelShape = $shapes.ToArray() }
}

function Complete-CiWorkloadSelection {
    param(
        [Parameter(Mandatory)] [object[]] $All,
        [Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Selected,
        [Parameter(Mandatory)] [bool] $RequiresValidation,
        [Parameter(Mandatory)] [bool] $Escalated,
        [string[]] $ImportedNames = @()
    )
    $allPartitions = Split-CiWorkloads $All
    if ($allPartitions.Tests.Count -eq 0) { throw 'The validation catalog has no ordinary ledger-producing workloads.' }
    $partitions = Split-CiWorkloads $Selected
    $imported = @($All | Where-Object { $_.name -cin $ImportedNames })
    if ($imported.Count -ne $ImportedNames.Count -or
        @($ImportedNames | Where-Object { $_ -cin @($Selected | ForEach-Object name) }).Count -gt 0) {
        throw 'Imported workloads must be unique catalog entries disjoint from reruns.'
    }
    if (-not $RequiresValidation -and ($Selected.Count + $imported.Count) -gt 0) { throw 'Non-runtime selection contains workloads.' }
    $ledgerShards = @($partitions.Tests) + @((Split-CiWorkloads $imported).Tests)
    # Imported ordinary results satisfy the ledger requirement without being rerun.
    # They must also be expected downstream, so missing imports cannot produce green evidence.
    if ($RequiresValidation -and ($Escalated -or $ledgerShards.Count -eq 0)) {
        return [pscustomobject]@{ Shards = $All; LedgerShards = $allPartitions.Tests; Escalated = $true }
    }
    return [pscustomobject]@{ Shards = $Selected; LedgerShards = $ledgerShards; Escalated = $false }
}

function Complete-CiMapWorkloads {
    param([Parameter(Mandatory)] [object] $Map, [Parameter(Mandatory)] [object[]] $Manifest)
    $existing = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($name in @($Map.knownShards) + @($Map.alwaysRun)) {
        if (-not $existing.Add([string] $name)) { throw 'Duplicate workload in the source map.' }
    }
    $current = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $added = [Collections.Generic.List[string]]::new()
    foreach ($workload in $Manifest) {
        if (-not $current.Add([string] $workload.name)) { throw 'Duplicate workload in the manifest.' }
        # Validates the kind even for mapped workloads, so a misspelling cannot slip through.
        $null = Get-CiWorkloadKind $workload
        if ($existing.Contains([string] $workload.name)) { continue }
        # A workload the map has never measured runs on every selection until a map includes it.
        # Throwing here instead sent EVERY pull request to the full matrix from the moment any
        # ordinary shard was added until a new map was certified - and certification replays
        # through this same function, so the map could not catch up either (116 -> 209 shards,
        # 2026-09-15..17, zero reduced PRs).
        $added.Add([string] $workload.name)
    }
    # A workload the manifest no longer has is retired. An always-run entry carries no coverage and
    # is simply dropped. An indexed one keeps its place, because the file index addresses shards by
    # position; Select-Shards escalates any change that reaches it, since nothing records where its
    # tests went.
    $retired = @($existing | Where-Object { -not $current.Contains($_) } | Sort-Object)
    $completed = $Map.PSObject.Copy()
    $completed.alwaysRun = @(@($Map.alwaysRun) | Where-Object { $current.Contains([string] $_) }) + $added.ToArray()
    # A retired INDEXED shard cannot leave knownShards - the file index addresses shards by
    # position - but no job will ever report an outcome for it again. Record the retirement so
    # certification can require outcomes for the live shards only. Without this the first
    # retirement wedges every later map: certification demands an outcome that cannot exist, and
    # the previous map only advances when something certifies. (2026-09-17 retirement -> no
    # certified map from 09-20 on -> every PR and every master push ran the full 164-shard matrix.)
    $retiredIndexed = @($retired | Where-Object { $_ -cin @($Map.knownShards) })
    $completed | Add-Member -NotePropertyName retiredShards -NotePropertyValue $retiredIndexed -Force
    # This is a conservative in-memory extension, not newly measured coverage and not
    # a certificate for a larger historical run. The original artifact is untouched.
    if ($added.Count -gt 0) {
        $completed | Add-Member -NotePropertyName requiredWorkloadExtension -NotePropertyValue $added.ToArray() -Force
    }
    return [pscustomobject]@{
        Map = $completed
        Added = $added.ToArray()
        Retired = $retired
        RetiredIndexed = $retiredIndexed
    }
}

function Get-DeferredNightlyShards {
    <#
    .SYNOPSIS
        Names of the selected nightlyOnly shards a pull request or push can leave to the nightly run.
    .DESCRIPTION
        Sweeps and conformance windows (nightlyOnly in test-shards.yml) exercise every model, so the
        coverage map attributes almost any model change to them: 46 of them sat on every pull request
        and every post-merge push. They run nightly instead, in the coverage-everywhere run on master.

        A nightlyOnly shard is KEPT when the change can only be proved by running it:
         - its manifest or execution policy changed. Without this the change that introduced
           nightlyOnly deferred itself: the selector required all 46 for their redefinition and a
           route-blind filter removed exactly those, leaving 2 shards to validate it.
         - it runs a changed test file that no non-nightly selected shard also runs. Sweep filters
           are broad - #2226's new Finance test file was routed to every Conformance window - so that
           route alone does not mean the change touched the sweep. Every owner is kept, because the
           eight ParameterCountContractTests shards each run a different eighth of one sweep.
        Everything else (always-run, coverage attribution, map bookkeeping) defers.

        Routes are the selector's "<shard> <= <why>" lines. Null routes - any selection path other
        than the mapped selector - defer nothing.
    #>
    param(
        [Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Shards,
        [AllowNull()] [string[]] $Routes
    )
    if ($null -eq $Routes) { return @() }
    $isNightly = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    foreach ($shard in $Shards) {
        if ($shard.PSObject.Properties['nightlyOnly'] -and $shard.nightlyOnly -eq $true) {
            [void] $isNightly.Add([string] $shard.name)
        }
    }
    if ($isNightly.Count -eq 0) { return @() }
    $keep = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    $testOwners = @{}
    foreach ($route in $Routes) {
        $m = [regex]::Match([string] $route, '^(?<shard>.+?) <= (?<why>.*)$')
        if (-not $m.Success) { continue }
        $name = $m.Groups['shard'].Value
        $why = $m.Groups['why'].Value
        if ($why -ceq 'its manifest or execution policy changed') { [void] $keep.Add($name) }
        $t = [regex]::Match($why, '^runs tests affected by (?<path>\S+)')
        if ($t.Success) {
            $path = $t.Groups['path'].Value
            if (-not $testOwners.ContainsKey($path)) {
                $testOwners[$path] = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
            }
            [void] $testOwners[$path].Add($name)
        }
    }
    foreach ($path in @($testOwners.Keys)) {
        $owners = $testOwners[$path]
        if (@($owners | Where-Object { -not $isNightly.Contains($_) }).Count -eq 0) {
            foreach ($owner in $owners) { [void] $keep.Add($owner) }
        }
    }
    return @($Shards | Where-Object {
        $isNightly.Contains([string] $_.name) -and -not $keep.Contains([string] $_.name)
    } | ForEach-Object { [string] $_.name })
}

# Fills the self-hosted capacity Get-SelfHostedShardPlan found and leaves only the overflow on the hosted pool
# (the matrix job reads `runner`). The hosted pool is about twenty jobs shared with every other repository of the
# account, and AiDotNet.Tensors' hosted jobs alone saturate it, so a shard queued there can wait hours while an
# idle self-hosted runner would start it at once. $Count is already net of the backlog other runs have queued for
# the label, so filling all of it cannot make a self-hosted runner the slowest path of the run.
#
# Heavy and custom-timeout shards go to the $HeavyLabel runners (super-server), up to $HeavyCount, and to the
# hosted pool past that, never to an ordinary aidotnet-cpu runner. Their job runs on the label array
# self-hosted + $Label + $HeavyLabel: $Label keeps them inside the pool RunnerFailover.ps1 recognises, so a lost
# super-server is re-run on ubuntu-latest like any other self-hosted shard. Why super-server only: heavy shards are
# the ones sized against the hosted 16 GB box (serialized collections, a heap cap at 70% of memory) and still
# among its OOM and lost-runner kills, and custom-timeout shards are the ones that legitimately run past 60
# minutes. A super-server is a dedicated 32-core, 32 GB host (shard logs of 2026-12-11: 31 GiB, nproc 32, 1 TB
# free, nothing else resident at job start), twice the hosted memory. The aidotnet-cpu-N boxes report the same
# 31 GiB but share it - cpu-2 started a shard with 15 GiB already used and 4.4 GiB free - so a heavy shard there
# would have less headroom than on the hosted pool. They are routed first because they gain the most and hold
# the run longest; ordinary shards take what is left of $Count, since heavy ones queue on the same runners.
# "Heavy" is what Invoke-Shard.ps1 runs as heavy: `heavy: true` in the manifest OR a name on the canonical list in
# .github/scripts/Get-ShardCoveragePolicy.ps1 ($HeavyNames; Get-CanonicalHeavyShardNames reads it). Most heavy
# shards are heavy by name only (ModelFamily - Generated Layers A sets neither heavy nor timeout).
# The self-hosted shards come first. GitHub starts matrix jobs in order and counts a job that is still queued against
# max-parallel, so twenty shards waiting for the hosted pool kept the self-hosted ones behind them from being queued
# at all: in run 51055902410 aidotnet-cpu-2 and -3 stood idle from 14:24 to 17:45 while seven shards for them waited.
# Returns copies (wrap the call in @()): the input objects are shared with the ledger matrix and must not change.
function Set-CiShardRunners {
    param(
        [Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Shards,
        [int] $Count,
        [string] $Label = 'aidotnet-cpu',
        [int] $HeavyCount = 0,
        [string] $HeavyLabel = '',
        [AllowEmptyCollection()] [string[]] $HeavyNames = @())
    if ($Count -le 0 -or [string]::IsNullOrWhiteSpace($Label)) { return $Shards }
    $byName = [Collections.Generic.HashSet[string]]::new([string[]] @($HeavyNames | Where-Object { $_ }), [StringComparer]::Ordinal)
    $isHeavy = { param($s) $byName.Contains([string] $s.name) -or
        ($s.PSObject.Properties['heavy'] -and $s.heavy) -or ($s.PSObject.Properties['timeout'] -and $s.timeout) }
    $heavyLimit = if ([string]::IsNullOrWhiteSpace($HeavyLabel)) { 0 } else { [Math]::Min([Math]::Max(0, $HeavyCount), $Count) }
    $heavy = @($Shards | Where-Object { & $isHeavy $_ } | Select-Object -First $heavyLimit)
    $ordinary = @($Shards | Where-Object { -not (& $isHeavy $_) } | Select-Object -First ($Count - $heavy.Count))
    $toHeavy = [Collections.Generic.HashSet[string]]::new([string[]] @($heavy | ForEach-Object { [string] $_.name }), [StringComparer]::Ordinal)
    $toLabel = [Collections.Generic.HashSet[string]]::new([string[]] @($ordinary | ForEach-Object { [string] $_.name }), [StringComparer]::Ordinal)
    $routed = foreach ($shard in $Shards) {
        $runner = if ($toHeavy.Contains([string] $shard.name)) { , @('self-hosted', $Label, $HeavyLabel) }
            elseif ($toLabel.Contains([string] $shard.name)) { $Label }
            else { $null }
        if ($null -eq $runner) { $shard; continue }
        $copy = $shard.PSObject.Copy()
        $copy | Add-Member -NotePropertyName runner -NotePropertyValue $runner -Force
        $copy
    }
    $selfHosted, $rest = @($routed).Where({ $_.PSObject.Properties['runner'] }, 'Split')
    return @($selfHosted) + @($rest)
}

# The canonical heavy-by-name list: the $heavyShards array of .github/scripts/Get-ShardCoveragePolicy.ps1, read
# the way Get-NoCoverageShardLists (RollingShardMap.ps1) reads it, so there is no second list to drift. Throws when
# the list cannot be read: routing a heavy shard to an ordinary runner is the failure this exists to prevent.
function Get-CanonicalHeavyShardNames {
    param([string] $PolicyPath = (Join-Path $PSScriptRoot '../../.github/scripts/Get-ShardCoveragePolicy.ps1'))
    $lines = @(Get-Content -LiteralPath $PolicyPath -ErrorAction Stop)
    $start = -1
    for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i].Trim() -ceq '$heavyShards = @(') { $start = $i; break } }
    if ($start -lt 0) { throw "$PolicyPath no longer defines `$heavyShards = @(" }
    $names = [Collections.Generic.List[string]]::new()
    for ($i = $start + 1; $i -lt $lines.Count; $i++) {
        if ($lines[$i].Trim().StartsWith(')')) { if ($names.Count -eq 0) { break }; return @($names) }
        foreach ($match in [regex]::Matches($lines[$i], "'([^']+)'")) { [void] $names.Add($match.Groups[1].Value) }
    }
    throw "the `$heavyShards list of $PolicyPath could not be read"
}

# Plans self-hosted routing from the SELF_HOSTED_RUNNERS secret, e.g. {"label":"aidotnet-cpu","shardsPerRunner":6},
# and the repository's runners. Each online runner carrying the label can hold shardsPerRunner shards, so a runner
# that is asleep, stopped or removed gets nothing and its shards stay on the hosted pool. Jobs other runs have
# already sent to the label ($Pending) use up that room: a self-hosted runner works one job at a time, so
# routing past its backlog would make it the slowest path of every run instead of relief. Anything missing or
# malformed routes nothing, because the hosted pool is always a correct place to run a shard; Warning marks a
# configuration that is present but unusable, so the run says why routing is off.
#
# Optional fields, defaults derived from the runners' own labels:
#   heavyLabel            label of the runners that take heavy and custom-timeout shards (Set-CiShardRunners says
#                         why). Default 'super-server'; "" turns heavy routing off. Only an online runner carrying
#                         both the label and heavyLabel counts, which keeps every heavy job inside the failover pool.
#   heavyShardsPerRunner  default shardsPerRunner.
# HeavyCount is bounded by Count: heavy runners also carry the label, so a heavy shard uses the same room.
# $HeavyPending counts jobs queued for heavyLabel, which $Pending already includes (their label array has both).
function Get-SelfHostedShardPlan {
    param([string] $Config, [AllowNull()] [object[]] $Runners, [int] $Pending = 0, [int] $HeavyPending = 0)
    $off = { param([string] $Reason, [bool] $Warn)
        [pscustomobject]@{ Count = 0; Label = ''; HeavyCount = 0; HeavyLabel = ''; Reason = $Reason; Warning = $Warn } }
    if ([string]::IsNullOrWhiteSpace($Config)) { return & $off 'SELF_HOSTED_RUNNERS is not set.' $false }
    try { $parsed = $Config | ConvertFrom-Json -ErrorAction Stop }
    catch { return & $off 'SELF_HOSTED_RUNNERS is not valid JSON.' $true }
    $label = if ($parsed.PSObject.Properties['label']) { [string] $parsed.label } else { '' }
    if ($label -cnotmatch '^[A-Za-z0-9._-]+$') {
        return & $off 'SELF_HOSTED_RUNNERS needs a "label" of letters, digits, ".", "_" or "-".' $true
    }
    $perRunner = 0
    if (-not ($parsed.PSObject.Properties['shardsPerRunner'] -and
            [int]::TryParse([string] $parsed.shardsPerRunner, [ref] $perRunner)) -or $perRunner -lt 1) {
        return & $off 'SELF_HOSTED_RUNNERS needs a "shardsPerRunner" of 1 or more.' $true
    }
    $heavyLabel = if ($parsed.PSObject.Properties['heavyLabel']) { [string] $parsed.heavyLabel } else { 'super-server' }
    if ($heavyLabel -cnotmatch '^([A-Za-z0-9._-]+)?$') {
        return & $off 'SELF_HOSTED_RUNNERS "heavyLabel", when given, must be "" or letters, digits, ".", "_" or "-".' $true
    }
    $heavyPerRunner = $perRunner
    if ($parsed.PSObject.Properties['heavyShardsPerRunner'] -and
            (-not [int]::TryParse([string] $parsed.heavyShardsPerRunner, [ref] $heavyPerRunner) -or $heavyPerRunner -lt 1)) {
        return & $off 'SELF_HOSTED_RUNNERS "heavyShardsPerRunner", when given, must be 1 or more.' $true
    }
    if ($null -eq $Runners) {
        return & $off 'the runner list could not be read (is SELF_HOSTED_RUNNER_TOKEN set, with Administration: read?).' $true
    }
    $labelled = @($Runners | Where-Object { $_.status -eq 'online' -and @($_.labels.name) -ccontains $label })
    $online = $labelled.Count
    $count = [Math]::Max(0, $online * $perRunner - [Math]::Max(0, $Pending))
    $heavyOnline = if ($heavyLabel) { @($labelled | Where-Object { @($_.labels.name) -ccontains $heavyLabel }).Count } else { 0 }
    $heavyCount = [Math]::Min($count, [Math]::Max(0, $heavyOnline * $heavyPerRunner - [Math]::Max(0, $HeavyPending)))
    $heavyReason = if ($heavyLabel) {
        " Heavy and custom-timeout shards: $heavyOnline of them also labelled '$heavyLabel' x $heavyPerRunner each, less $HeavyPending waiting, so $heavyCount."
    } else { ' Heavy routing is off (heavyLabel "").' }
    return [pscustomobject]@{
        Count = $count; Label = $label; HeavyCount = $heavyCount; HeavyLabel = $heavyLabel; Warning = $false
        Reason = "$online online runner(s) labelled '$label' x $perRunner shard(s) each, less $Pending job(s) already waiting for or running on them.$heavyReason"
    }
}

# Where sonarcloud.yml's light control jobs and its two build jobs run, as the JSON they pass to fromJSON in runs-on.
# It is decided at run time, by the last step of a job of the same run that the routed jobs need, from the live
# runner list and the live job queue (Get-ControlRouteState), and handed to them as a job output:
#   validation-source           -> select-shards              (Get-ControlRunsOn)
#   select-shards               -> build, build-compat        (Get-BuildRunsOn)
#   runner-failover-plan (hosted) -> reconcile-shard-attempts (Get-ControlRunsOn)
# A queued job keeps the runner labels it was queued with, so a self-hosted value is only chosen for a runner that is
# free at that moment. Free slots of a label = its online runners minus the jobs queued for or running on it ($Pending,
# every run's jobs) minus other runs' decisions still in flight ($Claimants), and never more than its idle runners.
#   control jobs: an aidotnet-control slot, else a slot of the SELF_HOSTED_RUNNERS label (default aidotnet-cpu, Linux
#                 X64 runners only), else '"ubuntu-latest"';
#   builds:       one aidotnet-cpu slot each, in order, else '"ubuntu-latest"' (never the control runner: a build
#                 takes 10 minutes and gigabytes of memory, and the control jobs must not wait behind it).
# The cpu label's count includes the shards queued for it, so while shards wait for those runners nothing else
# takes them. Anything unreadable routes hosted.
# $Claimants closes the race between runs that decide at the same moment: each counts the slots other runs' routing
# steps may already have taken but whose jobs are not queued yet (Get-ControlRouteState), so two runs cannot both
# take the last free slot.
function Get-ControlRoutingLabels {
    param([string] $Config)
    $label = 'aidotnet-cpu'
    if (-not [string]::IsNullOrWhiteSpace($Config)) {
        try {
            $parsed = $Config | ConvertFrom-Json -ErrorAction Stop
            if ($parsed.PSObject.Properties['label'] -and [string] $parsed.label -cmatch '^[A-Za-z0-9._-]+$') { $label = [string] $parsed.label }
        }
        catch { Write-Host 'SELF_HOSTED_RUNNERS is not valid JSON; control routing uses its defaults.' }
    }
    return [pscustomobject]@{ Control = 'aidotnet-control'; Cpu = $label }
}

# Online, idle, pending and free slots of one label. $LinuxX64 limits it to Linux X64 runners.
function Get-RunnerSlots {
    param([AllowNull()] [object[]] $Runners, [string] $Label, [bool] $LinuxX64, [hashtable] $Pending, [int] $Claimants)
    $online = @($Runners | Where-Object { $_ } | Where-Object {
        $l = @($_.labels | ForEach-Object { [string] $_.name })
        $_.status -eq 'online' -and $l -ccontains $Label -and (-not $LinuxX64 -or ($l -contains 'Linux' -and $l -contains 'X64'))
    })
    $idle = @($online | Where-Object { -not $_.busy }).Count
    $waiting = 0
    if ($Pending.ContainsKey($Label)) { $waiting = [Math]::Max(0, [int] $Pending[$Label]) }
    $free = [Math]::Max(0, [Math]::Min($idle, $online.Count - $waiting - [Math]::Max(0, $Claimants)))
    return [pscustomobject]@{ Label = $Label; Online = $online.Count; Idle = $idle; Pending = $waiting; Free = $free
        Describe = "'$Label': $($online.Count) online, $idle idle, $waiting job(s) queued or running" }
}

function Get-ControlRunsOn {
    param([string] $Config, [AllowNull()] [object[]] $Runners, [AllowNull()] [hashtable] $Pending = @{}, [int] $Claimants = 0)
    $labels = Get-ControlRoutingLabels -Config $Config
    $controlValue = ConvertTo-Json -InputObject @('self-hosted', 'linux', 'x64', $labels.Control) -Compress
    $cpuValue = ConvertTo-Json -InputObject @('self-hosted', 'linux', 'x64', $labels.Cpu) -Compress
    $route = { param([string] $Tier, [string] $Value, [string] $Why)
        [pscustomobject]@{ Tier = $Tier; Value = $Value; Reason = $Why } }
    if ($null -eq $Runners) { return & $route 'hosted' '"ubuntu-latest"' 'the runner list could not be read.' }
    if ($null -eq $Pending) { return & $route 'hosted' '"ubuntu-latest"' 'the job queue could not be read.' }
    $control = Get-RunnerSlots -Runners $Runners -Label $labels.Control -LinuxX64 $false -Pending $Pending -Claimants $Claimants
    $cpu = Get-RunnerSlots -Runners $Runners -Label $labels.Cpu -LinuxX64 $true -Pending $Pending -Claimants $Claimants
    $why = "$($control.Describe); $($cpu.Describe); $([Math]::Max(0, $Claimants)) slot(s) other runs are deciding."
    if ($control.Free -gt 0) { return & $route 'control' $controlValue $why }
    if ($cpu.Free -gt 0) { return & $route 'cpu' $cpuValue $why }
    return & $route 'hosted' '"ubuntu-latest"' "no self-hosted runner is free: $why"
}

# One route per build job, in order: each takes one free slot of the cpu label while any is left, then hosted.
function Get-BuildRunsOn {
    param([string] $Config, [AllowNull()] [object[]] $Runners, [AllowNull()] [hashtable] $Pending = @{}, [int] $Claimants = 0, [int] $Count = 2)
    $labels = Get-ControlRoutingLabels -Config $Config
    $cpuValue = ConvertTo-Json -InputObject @('self-hosted', 'linux', 'x64', $labels.Cpu) -Compress
    $why = if ($null -eq $Runners) { 'the runner list could not be read.' } elseif ($null -eq $Pending) { 'the job queue could not be read.' } else { $null }
    $free = 0
    if ($null -eq $why) {
        $cpu = Get-RunnerSlots -Runners $Runners -Label $labels.Cpu -LinuxX64 $true -Pending $Pending -Claimants $Claimants
        $free = $cpu.Free
        $why = "$($cpu.Describe); $([Math]::Max(0, $Claimants)) slot(s) other runs are deciding."
    }
    return @(for ($i = 0; $i -lt $Count; $i++) {
        if ($i -lt $free) { [pscustomobject]@{ Tier = 'cpu'; Value = $cpuValue; Reason = $why } }
        else { [pscustomobject]@{ Tier = 'hosted'; Value = '"ubuntu-latest"'; Reason = $why } }
    })
}

# The live state the routing decides from, read in one pass over the queued and in-progress runs:
#   Pending:   per label, the jobs of every run queued for or running on it ($null when the scan fails, so the caller
#              routes hosted rather than trusting a partial count);
#   Claimants: slots that OTHER runs' routing steps ($RoutingSteps: step name -> slots it may take) may hold whose
#              jobs are not queued yet: a routing step in progress in any other run, or one that finished in the last
#              $ClaimSeconds (its jobs may not be listed yet). Both counts are conservative: two runs routing at once
#              each count the other, so neither takes a slot only one of them could have (both may go hosted; that is
#              the safe error). A run still on its earlier steps holds nothing: it reads the queue again when it
#              decides. Get-SettledControlRouteState closes the remaining gap, a step the API does not list yet.
# -OwnRunner: the runner of the job that decides. Its job is not counted, because it ends before the routed jobs start.
# -Get replaces the HTTP call in tests; -Now fixes the clock.
function Get-ControlRouteState {
    param([string] $Repository, [string] $Token, [string[]] $Labels, [long] $RunId, [hashtable] $RoutingSteps,
        [int] $ClaimSeconds = 180, [int] $BudgetSeconds = 120, [scriptblock] $Get = $null, [Nullable[DateTime]] $Now = $null,
        [string] $OwnRunner = '')
    $failed = [pscustomobject]@{ Pending = $null; Claimants = 0 }
    if ([string]::IsNullOrWhiteSpace($Token)) { return $failed }
    $clock = if ($null -ne $Now) { ([DateTime] $Now).ToUniversalTime() } else { [DateTime]::UtcNow }
    $deadline = [DateTime]::UtcNow.AddSeconds($BudgetSeconds)
    if ($null -eq $Get) {
        $headers = @{ Authorization = "Bearer $Token"; Accept = 'application/vnd.github+json'; 'X-GitHub-Api-Version' = '2022-11-28' }
        $boundsBodyReads = (Get-Command Invoke-RestMethod).Parameters.ContainsKey('OperationTimeoutSeconds')
        $Get = { param([string] $Uri) for ($try = 1; ; $try++) {
            $left = [int][Math]::Floor(($deadline - [DateTime]::UtcNow).TotalSeconds)
            if ($left -lt 1) { throw "control routing scan exceeded its $BudgetSeconds s budget" }
            # -TimeoutSec bounds only the request and the response headers; -OperationTimeoutSeconds (PowerShell 7.4+)
            # bounds each body read, so a body that stalls after the headers cannot hold the job past the budget.
            $bodyLimit = @{}
            if ($boundsBodyReads) { $bodyLimit['OperationTimeoutSeconds'] = [Math]::Min(30, $left) }
            try { return Invoke-RestMethod -Uri $Uri -Headers $headers -TimeoutSec ([Math]::Min(30, $left)) @bodyLimit -ErrorAction Stop }
            catch { if ($try -ge 3) { throw }; Start-Sleep -Seconds (2 * $try) } } }
    }
    try {
        $runs = foreach ($status in 'queued', 'in_progress') {
            for ($page = 1; ; $page++) {
                if ([DateTime]::UtcNow -gt $deadline) { throw "control routing scan exceeded its $BudgetSeconds s budget" }
                $batch = @((& $Get "https://api.github.com/repos/$Repository/actions/runs?status=$status&per_page=100&page=$page").workflow_runs | Where-Object { $_ })
                $batch
                if ($batch.Count -lt 100) { break }
            }
        }
        $pending = @{}
        foreach ($label in $Labels) { if (-not [string]::IsNullOrWhiteSpace($label)) { $pending[$label] = 0 } }
        $claimants = 0
        foreach ($run in @($runs | Where-Object { $_ } | Sort-Object id -Unique)) {
            for ($page = 1; ; $page++) {
                if ([DateTime]::UtcNow -gt $deadline) { throw "control routing scan exceeded its $BudgetSeconds s budget" }
                $jobs = @((& $Get "https://api.github.com/repos/$Repository/actions/runs/$($run.id)/jobs?filter=latest&per_page=30&page=$page").jobs | Where-Object { $_ })
                $open = @($jobs | Where-Object { $_.status -ne 'completed' })
                if ($OwnRunner -and [long] $run.id -eq $RunId) {
                    $open = @($open | Where-Object { $_.status -ne 'in_progress' -or [string] $_.runner_name -cne $OwnRunner })
                }
                foreach ($label in @($pending.Keys)) { $pending[$label] += @($open | Where-Object { @($_.labels) -ccontains $label }).Count }
                if ([long] $run.id -ne $RunId -and $null -ne $RoutingSteps) {
                    foreach ($step in @($jobs | ForEach-Object { @($_ | Select-Object -ExpandProperty steps -ErrorAction Ignore) } | Where-Object { $_ -and $RoutingSteps.ContainsKey([string] $_.name) })) {
                        $slots = [int] $RoutingSteps[[string] $step.name]
                        if ($step.status -eq 'in_progress') { $claimants += $slots }
                        elseif ($step.status -eq 'completed' -and $step.completed_at -and
                            ($clock - ([DateTime] $step.completed_at).ToUniversalTime()).TotalSeconds -le $ClaimSeconds) { $claimants += $slots }
                    }
                }
                if ($jobs.Count -lt 30) { break }
            }
        }
        return [pscustomobject]@{ Pending = $pending; Claimants = $claimants }
    }
    catch {
        Write-Host "Control routing scan failed: $($_.Exception.Message)"
        return $failed
    }
}

# Get-ControlRouteState twice, $SettleSeconds apart, keeping the larger count of each kind. A routing step that
# started just before this one may not be listed by the API at the first scan; every routing step runs for longer
# than the settle time, so if two runs route at the same moment each sees the other by the second scan at the
# latest, and neither takes a slot only one could. Either scan failing fails the whole state (routes hosted).
# -Scan replaces Get-ControlRouteState and -Sleep the wait in tests.
function Get-SettledControlRouteState {
    param([hashtable] $ScanArguments, [int] $SettleSeconds = 10, [scriptblock] $Scan = $null,
        [scriptblock] $Sleep = { param($seconds) Start-Sleep -Seconds $seconds })
    if ($null -eq $Scan) { $Scan = { param([hashtable] $Arguments) Get-ControlRouteState @Arguments } }
    $first = & $Scan $ScanArguments
    if ($null -eq $first.Pending) { return $first }
    & $Sleep $SettleSeconds
    $second = & $Scan $ScanArguments
    if ($null -eq $second.Pending) { return $second }
    $pending = @{}
    foreach ($label in @($first.Pending.Keys) + @($second.Pending.Keys) | Select-Object -Unique) {
        $pending[$label] = [Math]::Max([int] $first.Pending[$label], [int] $second.Pending[$label])
    }
    return [pscustomobject]@{ Pending = $pending; Claimants = [Math]::Max([int] $first.Claimants, [int] $second.Claimants) }
}

# Counts jobs of unfinished runs that are queued for, or running on, the label. Returns 0 when the count
# cannot be read in time; the online-runner check still bounds routing then. Get-SelfHostedPendingJobCounts
# counts several labels in the one scan and returns a hashtable of label to count.
# Every page of runs and of jobs is read (a busy repository has more than one page of each), within one overall
# budget so the calling job can still write its outputs before its own timeout. -Get replaces the HTTP call in tests.
function Get-SelfHostedPendingJobs {
    param([string] $Repository, [string] $Token, [string] $Label, [int] $BudgetSeconds = 90, [scriptblock] $Get = $null)
    if ([string]::IsNullOrWhiteSpace($Label)) { return 0 }
    $counts = Get-SelfHostedPendingJobCounts -Repository $Repository -Token $Token -Labels @($Label) -BudgetSeconds $BudgetSeconds -Get $Get
    return [int] $counts[$Label]
}

function Get-SelfHostedPendingJobCounts {
    param([string] $Repository, [string] $Token, [string[]] $Labels, [int] $BudgetSeconds = 90, [scriptblock] $Get = $null)
    $Labels = @($Labels | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -Unique)
    $zero = @{}
    foreach ($label in $Labels) { $zero[$label] = 0 }
    if ([string]::IsNullOrWhiteSpace($Token) -or $Labels.Count -eq 0) { return $zero }
    $deadline = [DateTime]::UtcNow.AddSeconds($BudgetSeconds)
    $remaining = { [int][Math]::Floor(($deadline - [DateTime]::UtcNow).TotalSeconds) }
    if ($null -eq $Get) {
        $headers = @{ Authorization = "Bearer $Token"; Accept = 'application/vnd.github+json'; 'X-GitHub-Api-Version' = '2022-11-28' }
        # -TimeoutSec bounds only the request and the response headers; a body that stalls after them is bounded per
        # read by -OperationTimeoutSeconds (PowerShell 7.4+, whose default 0 means no limit). Passed only where the
        # parameter exists: on an older pwsh it would fail binding, and the scan would silently count 0.
        $boundsBodyReads = (Get-Command Invoke-RestMethod).Parameters.ContainsKey('OperationTimeoutSeconds')
        # Three tries for transient errors, each request capped by what is left of the budget.
        $Get = { param([string] $Uri) for ($try = 1; ; $try++) {
            $left = & $remaining
            if ($left -lt 1) { throw "pending-job scan exceeded its $BudgetSeconds s budget" }
            $limit = [Math]::Min(30, $left)
            $bodyLimit = @{}
            if ($boundsBodyReads) { $bodyLimit['OperationTimeoutSeconds'] = $limit }
            try { return Invoke-RestMethod -Uri $Uri -Headers $headers -TimeoutSec $limit @bodyLimit -ErrorAction Stop }
            catch { if ($try -ge 3 -or (& $remaining) -lt (2 * $try + 1)) { throw }; Start-Sleep -Seconds (2 * $try) } } }
    }
    try {
        $runs = foreach ($status in 'queued', 'in_progress') {
            for ($page = 1; ; $page++) {
                if ((& $remaining) -lt 1) { throw "pending-job scan exceeded its $BudgetSeconds s budget" }
                $batch = @((& $Get "https://api.github.com/repos/$Repository/actions/runs?status=$status&per_page=100&page=$page").workflow_runs | Where-Object { $_ })
                $batch
                if ($batch.Count -lt 100) { break }
            }
        }
        $pending = @{}
        foreach ($label in $Labels) { $pending[$label] = 0 }
        foreach ($run in @($runs | Where-Object { $_ } | Sort-Object id -Unique)) {
            # Pages of 30: a job list of 100 from a large run answered 502 every time.
            for ($page = 1; ; $page++) {
                if ((& $remaining) -lt 1) { throw "pending-job scan exceeded its $BudgetSeconds s budget" }
                $jobs = @((& $Get "https://api.github.com/repos/$Repository/actions/runs/$($run.id)/jobs?filter=latest&per_page=30&page=$page").jobs | Where-Object { $_ })
                $open = @($jobs | Where-Object { $_.status -ne 'completed' })
                foreach ($label in $Labels) { $pending[$label] += @($open | Where-Object { @($_.labels) -ccontains $label }).Count }
                if ($jobs.Count -lt 30) { break }
            }
        }
        return $pending
    }
    catch {
        Write-Host "Pending self-hosted job count failed: $($_.Exception.Message)"
        return $zero
    }
}

# Lists the repository's self-hosted runners, or $null when there is no token or the request fails.
function Get-SelfHostedRunners {
    param([string] $Repository, [string] $Token)
    if ([string]::IsNullOrWhiteSpace($Token)) { return $null }
    try {
        $response = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repository/actions/runners?per_page=100" `
            -Headers @{ Authorization = "Bearer $Token"; Accept = 'application/vnd.github+json'; 'X-GitHub-Api-Version' = '2022-11-28' } `
            -TimeoutSec 30 -ErrorAction Stop
        return , @($response.runners)
    }
    catch {
        Write-Host "Runner list request failed: $($_.Exception.Message)"
        return $null
    }
}
