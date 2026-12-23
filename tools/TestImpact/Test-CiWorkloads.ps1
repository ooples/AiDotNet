[CmdletBinding()]
param()
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/CiWorkloadKinds.ps1"
function Assert-True([bool] $Condition, [string] $Message) {
    if (-not $Condition) { throw $Message }
}
$normal = [pscustomobject]@{ name = 'Ordinary'; filter = 'Category!=Sweep' }
$sweep = [pscustomobject]@{ name = 'Count'; workload = 'ParameterSweep' }
$shape = [pscustomobject]@{ name = 'Shape'; workload = 'ModelShape' }
$split = Split-CiWorkloads @($normal, $sweep, $shape)
Assert-True ($split.Tests.Count -eq 1 -and $split.Tests[0].name -ceq 'Ordinary') 'Ordinary partition is wrong.'
Assert-True ($split.ParameterSweep.Count -eq 1 -and $split.ParameterSweep[0].name -ceq 'Count') 'Sweep partition is wrong.'
Assert-True ($split.ModelShape.Count -eq 1 -and $split.ModelShape[0].name -ceq 'Shape') 'Shape partition is wrong.'
$split = Split-CiWorkloads @($shape)
Assert-True ($split.Tests.Count -eq 0 -and $split.ParameterSweep.Count -eq 0 -and $split.ModelShape.Count -eq 1) `
    'An isolated shape selection widened to other families.'
$split = Split-CiWorkloads @()
Assert-True ($split.Tests.Count + $split.ParameterSweep.Count + $split.ModelShape.Count -eq 0) `
    'An authorized empty selection became full.'
foreach ($bad in @('', 'Unknown', 'parametersweep', '1', 1, $null)) {
    $rejected = $false
    try { $null = Split-CiWorkloads @([pscustomobject]@{ name = 'Invalid'; workload = $bad }) }
    catch { $rejected = $true }
    Assert-True $rejected 'Malformed workload kind was silently omitted.'
}
# Get-DeferredNightlyShards: which selected nightlyOnly shards a pull request or push may leave to the
# nightly run. Each case is one reason the selector can give, taken from real runs.
$unit = [pscustomobject]@{ name = 'Unit - Finance' }
$swA = [pscustomobject]@{ name = 'Sweep - Count 0/8'; nightlyOnly = $true }
$swB = [pscustomobject]@{ name = 'Sweep - Count 1/8'; nightlyOnly = $true }
$conf = [pscustomobject]@{ name = 'Conformance - offset 0'; nightlyOnly = $true }
$picked = @($unit, $swA, $swB, $conf)
function Get-Deferred([string[]] $Routes) { @(Get-DeferredNightlyShards -Shards $picked -Routes $Routes) | Sort-Object }
Assert-True (@(Get-DeferredNightlyShards -Shards $picked -Routes $null).Count -eq 0) `
    'Nightly shards were deferred without selector routes, where no reason for them is known.'
Assert-True (((Get-Deferred @('Sweep - Count 0/8 <= is always run', 'Sweep - Count 1/8 <= is always run',
        'Conformance - offset 0 <= is always run', 'Unit - Finance <= is always run')) -join '|') -ceq
        'Conformance - offset 0|Sweep - Count 0/8|Sweep - Count 1/8') `
    'Always-run nightly shards were not all deferred, or a non-nightly shard was.'
Assert-True (-not ((Get-Deferred @('Sweep - Count 0/8 <= its manifest or execution policy changed',
        'Sweep - Count 1/8 <= is always run')) -contains 'Sweep - Count 0/8')) `
    'A sweep whose own definition changed was deferred, so the change redefining it would never run it.'
Assert-True ((Get-Deferred @('Conformance - offset 0 <= runs tests affected by tests/Finance/MaskTests.cs (its filter selects tests in this file)',
        'Unit - Finance <= runs tests affected by tests/Finance/MaskTests.cs (its filter selects tests in this file)')) -contains 'Conformance - offset 0') `
    'A broad sweep filter kept a Conformance window although another running shard runs the changed test file.'
$onlyNightly = Get-Deferred @('Sweep - Count 0/8 <= runs tests affected by tests/Sweeps/CountTests.cs (its filter selects tests in this file)',
    'Sweep - Count 1/8 <= runs tests affected by tests/Sweeps/CountTests.cs (its filter selects tests in this file)')
Assert-True (-not ($onlyNightly -contains 'Sweep - Count 0/8') -and -not ($onlyNightly -contains 'Sweep - Count 1/8')) `
    'A changed test file only sweeps run was deferred, or only one of the shards that split it was kept.'
Assert-True (@(Get-DeferredNightlyShards -Shards @($unit) -Routes @('Unit - Finance <= is always run')).Count -eq 0) `
    'A shard that is not nightlyOnly was deferred.'

$workflow = Get-Content (Join-Path $PSScriptRoot '../../.github/workflows/sonarcloud.yml') -Raw
$emitter = [regex]::Match($workflow,
    '(?ms)^          \. ./tools/TestImpact/CiWorkloadKinds\.ps1\r?\n.*?(?=^          "skipped=)')
Assert-True $emitter.Success 'Shipping workload emitter was not found.'
$code = [scriptblock]::Create([regex]::Replace($emitter.Value, '(?m)^          ', ''))
$all = @($normal, $sweep, $shape)
$legacyMap = [pscustomobject]@{ knownShards = @('Ordinary'); alwaysRun = @(); files = [pscustomobject]@{} }
$extension = Complete-CiMapWorkloads -Map $legacyMap -Manifest $all
Assert-True ($extension.Added.Count -eq 2 -and ($extension.Map.alwaysRun -join ',') -ceq 'Count,Shape') `
    'Legacy ordinary coverage did not retain every new auxiliary workload as mandatory.'
Assert-True ($legacyMap.alwaysRun.Count -eq 0 -and $extension.Map.knownShards[0] -ceq 'Ordinary') `
    'Legacy extension mutated its source or invented indexed coverage.'
$complete = Complete-CiMapWorkloads -Map $extension.Map -Manifest $all
Assert-True ($complete.Added.Count -eq 0) 'A complete map was extended twice.'
$newOrdinary = Complete-CiMapWorkloads -Map $legacyMap -Manifest @($all + [pscustomobject]@{ name = 'New ordinary' })
Assert-True (($newOrdinary.Added -join ',') -ceq 'Count,Shape,New ordinary' -and
    ($newOrdinary.Map.alwaysRun -join ',') -ceq 'Count,Shape,New ordinary') `
    'A new ordinary shard the map has not measured was not made mandatory.'
Assert-True (($newOrdinary.Map.knownShards -join ',') -ceq 'Ordinary') `
    'A new ordinary shard was given indexed coverage it never measured.'
$rejected = $false
try { $null = Complete-CiMapWorkloads -Map $legacyMap -Manifest @($normal, [pscustomobject]@{ name = 'Bad'; workload = 'tests' }) }
catch { $rejected = $true }
Assert-True $rejected 'A new workload with a malformed kind was accepted.'
$retiring = [pscustomobject]@{ knownShards = @('Ordinary', 'Gone'); alwaysRun = @('Count', 'Dropped'); files = [pscustomobject]@{} }
$retired = Complete-CiMapWorkloads -Map $retiring -Manifest $all
Assert-True (($retired.Retired -join ',') -ceq 'Dropped,Gone' -and ($retired.RetiredIndexed -join ',') -ceq 'Gone') `
    'Retired workloads were not reported, or an always-run one was reported as indexed.'
Assert-True (($retired.Map.alwaysRun -join ',') -ceq 'Count,Shape') `
    'A retired always-run workload was kept, or a new one was not made mandatory.'
Assert-True (($retired.Map.knownShards -join ',') -ceq 'Ordinary,Gone') `
    'A retired indexed workload lost its position, which would misattribute every later file index entry.'
$runnable = Complete-CiWorkloadSelection -All $all -Selected @($normal, $sweep) -RequiresValidation $true -Escalated $false
Assert-True (-not $runnable.Escalated -and $runnable.Shards.Count -eq 2) 'A valid mixed selection widened.'
$runnable = Complete-CiWorkloadSelection -All $all -Selected @($shape) -RequiresValidation $true -Escalated $false
Assert-True ($runnable.Escalated -and $runnable.Shards.Count -eq 3) 'Auxiliary-only selection would publish an empty ordinary ledger.'
$runnable = Complete-CiWorkloadSelection -All $all -Selected @($shape) -ImportedNames @('Ordinary') -RequiresValidation $true -Escalated $false
Assert-True (-not $runnable.Escalated -and $runnable.Shards.Count -eq 1 -and $runnable.Shards[0].name -ceq 'Shape' -and
    $runnable.LedgerShards.Count -eq 1 -and $runnable.LedgerShards[0].name -ceq 'Ordinary') 'Imported ordinary evidence did not preserve an auxiliary-only rerun.'
$runnable = Complete-CiWorkloadSelection -All $all -Selected @($shape) -ImportedNames @('Count') -RequiresValidation $true -Escalated $false
Assert-True $runnable.Escalated 'Auxiliary imports falsely satisfied the ordinary ledger requirement.'
foreach ($imports in @(@('Unknown'), @('Ordinary', 'Ordinary'), @('Shape'))) {
    $rejected = $false
    try { $null = Complete-CiWorkloadSelection -All $all -Selected @($shape) -ImportedNames $imports -RequiresValidation $true -Escalated $false }
    catch { $rejected = $true }
    Assert-True $rejected 'An unknown, duplicate, or rerun-overlapping import was accepted.'
}
$runnable = Complete-CiWorkloadSelection -All $all -Selected @() -RequiresValidation $false -Escalated $false
Assert-True (-not $runnable.Escalated -and $runnable.Shards.Count -eq 0) 'Non-runtime selection was widened.'
$completion = [regex]::Match($workflow,
    '(?ms)^          \. ''\./tools/TestImpact/CiWorkloadKinds\.ps1''\r?\n.*?(?=^          # Slug exactly)')
Assert-True $completion.Success 'Shipping workload completion block was not found.'
$completeCode = [scriptblock]::Create([regex]::Replace($completion.Value, '(?m)^          ', ''))
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    foreach ($partial in @($true, $false)) {
        $deltaPartial = $partial
        $escalate = $false
        $requiresValidation = $true
        $matrixShards = @($shape)
        $importShards = @('Ordinary')
        . $completeCode
        Assert-True ($escalate -eq (-not $partial)) 'Shipping completion ignored valid imports or trusted imports outside a partial plan.'
        Assert-True ($ledgerShards.Count -eq 1 -and $ledgerShards[0].name -ceq 'Ordinary') 'Shipping completion lost ordinary evidence.'
        Assert-True ($matrixShards.Count -eq $(if ($partial) { 1 } else { 3 })) 'Shipping completion widened a valid partial plan.'
    }
}
finally { Pop-Location }
# The Build job's narrowed ledger comes first; select-shards' is the fallback when it published none.
# #2369 moved this value out of the environment to avoid Linux's per-string size limit.
$matrixWriter = [regex]::Match($workflow,
    '(?ms)^      - name: Write expected shard matrix\r?\n        shell: pwsh\r?\n        run: \|\r?\n(?<code>.*?)(?=^      - name:)')
Assert-True $matrixWriter.Success 'The file-based expected shard matrix writer is missing.'
$matrixExpression = '${{ needs.build.outputs.ledger_matrix || needs.select-shards.outputs.ledger_matrix }}'
Assert-True ($matrixWriter.Groups['code'].Value.Contains($matrixExpression)) `
    'Regression inventory does not require imported ordinary shards.'
Assert-True ($workflow -notmatch '(?m)^ +EXPECTED_SHARD_MATRIX:') `
    'The large shard matrix must not be transported through the environment.'
$matrixReader = [regex]::Match($workflow,
    '(?ms)^          \$matrixJson = Get-Content -LiteralPath expected-shard-matrix\.json -Raw\r?\n.*?(?=^          "inventory_valid=true")')
Assert-True $matrixReader.Success 'Regression analysis no longer reads the expected matrix file.'
$readerCode = [regex]::Replace($matrixReader.Value, '(?m)^          ', '').Replace(
    './.github/scripts/get-selected-shard-names.ps1',
    "'$PSScriptRoot/../../.github/scripts/get-selected-shard-names.ps1'")
$transportRoot = Join-Path ([IO.Path]::GetTempPath()) "ci-shard-transport-$([Guid]::NewGuid().ToString('N'))"
$null = New-Item -ItemType Directory -Path $transportRoot
Push-Location $transportRoot
try {
    # Execute the shipping writer and reader with an imported ledger large enough to exceed 128 KiB.
    foreach ($matrix in @('[]', (ConvertTo-Json -InputObject @([pscustomobject]@{ name = 'Ordinary'; filter = ('x' * 140000) }) -Compress))) {
        $writerCode = [regex]::Replace($matrixWriter.Groups['code'].Value, '(?m)^          ', '').Replace($matrixExpression, $matrix)
        & ([scriptblock]::Create($writerCode))
        $emptyRejected = $false
        try { . ([scriptblock]::Create($readerCode)) }
        catch { if ($matrix -eq '[]') { $emptyRejected = $true } else { throw } }
        Assert-True ($matrixJson.Trim() -ceq $matrix) 'The expected ledger was truncated during file transport.'
        if ($matrix -eq '[]') { Assert-True $emptyRejected 'An empty ordinary inventory was silently accepted.' }
        else { Assert-True ($expectedShardNames.Count -eq 1 -and $expectedShardNames[0] -ceq 'Ordinary') `
            'File transport lost imported ordinary evidence.' }
    }
}
finally {
    Pop-Location
    Remove-Item -LiteralPath (Join-Path $transportRoot 'expected-shard-matrix.json') -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $transportRoot
}
$outputPath = Join-Path ([IO.Path]::GetTempPath()) "ci-workloads-$([Guid]::NewGuid().ToString('N')).txt"
$previousOutput = $env:GITHUB_OUTPUT
try {
    $env:GITHUB_OUTPUT = $outputPath
    foreach ($case in @(
        @{ Shards = @($normal); Tests = 1; Sweeps = 0; Shapes = 0 },
        @{ Shards = @($sweep); Tests = 0; Sweeps = 1; Shapes = 0 },
        @{ Shards = @($shape); Tests = 0; Sweeps = 0; Shapes = 1 },
        @{ Shards = @($normal, $sweep, $shape); Tests = 1; Sweeps = 1; Shapes = 1 },
        @{ Shards = @(); Tests = 0; Sweeps = 0; Shapes = 0 }
    )) {
        if (Test-Path -LiteralPath $outputPath) { Remove-Item -LiteralPath $outputPath }
        $matrixShards = @($case.Shards)
        $ledgerShards = @((Split-CiWorkloads $matrixShards).Tests)
        if ($case.Shapes -eq 1 -and $case.Tests -eq 0) { $ledgerShards = @($normal) }
        & $code
        $values = @{}
        foreach ($line in Get-Content -LiteralPath $outputPath) {
            $parts = $line.Split('=', 2)
            Assert-True (-not $values.ContainsKey($parts[0])) 'Duplicate workflow output.'
            $values[$parts[0]] = $parts[1]
        }
        $actualLedger = @($values['ledger_matrix'] | ConvertFrom-Json)
        Assert-True (($actualLedger | ConvertTo-Json -Compress) -ceq ($ledgerShards | ConvertTo-Json -Compress)) 'Shipping emitter lost the imported ordinary ledger inventory.'
        if ($case.Shapes -eq 1 -and $case.Tests -eq 0) {
            $expected = @(& "$PSScriptRoot/../../.github/scripts/get-selected-shard-names.ps1" -MatrixJson $values['ledger_matrix'])
            Assert-True ($expected.Count -eq 1 -and $expected[0] -ceq 'Ordinary') 'Production ledger reader cannot accept an auxiliary-only rerun with imported evidence.'
        }
        foreach ($partition in @(
            @{ Matrix = 'matrix'; Flag = 'requires_tests'; Count = $case.Tests },
            @{ Matrix = 'parameter_matrix'; Flag = 'requires_sweeps'; Count = $case.Sweeps },
            @{ Matrix = 'shape_matrix'; Flag = 'requires_shapes'; Count = $case.Shapes }
        )) {
            $rows = @($values[$partition.Matrix] | ConvertFrom-Json)
            Assert-True ($rows.Count -eq $partition.Count) "Wrong emitted $($partition.Matrix) count."
            Assert-True ($values[$partition.Flag] -ceq ($partition.Count -gt 0).ToString().ToLowerInvariant()) `
                "Wrong emitted $($partition.Flag) decision."
        }
        $totalEmitted = @($values.matrix | ConvertFrom-Json).Count +
            @($values.parameter_matrix | ConvertFrom-Json).Count + @($values.shape_matrix | ConvertFrom-Json).Count
        Assert-True ($totalEmitted -eq $matrixShards.Count) 'Selected auxiliary workloads were omitted from job emission.'
    }
}
finally {
    $env:GITHUB_OUTPUT = $previousOutput
    if (Test-Path -LiteralPath $outputPath) { Remove-Item -LiteralPath $outputPath }
}
# Set-CiShardRunners: the self-hosted capacity is filled first and only the overflow stays hosted; heavy and
# custom-timeout shards go to the heavy label array or stay hosted, never to an ordinary runner; the caller's
# objects are not modified.
$plain = 1..6 | ForEach-Object { [pscustomobject]@{ name = "Plain $_" } }
$heavy = [pscustomobject]@{ name = 'Heavy'; heavy = $true }
$slow = [pscustomobject]@{ name = 'Slow'; timeout = 90 }
$shards = @($heavy, $slow) + $plain
function Get-Routes($Routed) { (@($Routed | ForEach-Object {
    $r = if ($_.PSObject.Properties['runner']) { (@($_.runner) -join ',') } else { 'hosted' }; "$($_.name)=$r" }) -join '|') }
$routed = @(Set-CiShardRunners -Shards $shards -Count 3)
Assert-True ($routed.Count -eq 8) 'Routing changed the number of shards.'
Assert-True ((Get-Routes $routed) -ceq 'Plain 1=aidotnet-cpu|Plain 2=aidotnet-cpu|Plain 3=aidotnet-cpu|Heavy=hosted|Slow=hosted|Plain 4=hosted|Plain 5=hosted|Plain 6=hosted') `
    'Self-hosted shards did not come first, overflow past the capacity did not stay hosted, or heavy shards went to an ordinary runner.'
Assert-True (@($shards | Where-Object { $_.PSObject.Properties['runner'] }).Count -eq 0) 'Routing modified the input shards.'
# Capacity fill: no half-of-matrix cap any more; every ordinary shard goes self-hosted when there is room.
Assert-True ((Get-Routes (Set-CiShardRunners -Shards $shards -Count 99)) -ceq
    'Plain 1=aidotnet-cpu|Plain 2=aidotnet-cpu|Plain 3=aidotnet-cpu|Plain 4=aidotnet-cpu|Plain 5=aidotnet-cpu|Plain 6=aidotnet-cpu|Heavy=hosted|Slow=hosted') `
    'Ample capacity did not take every ordinary shard (the half-of-matrix cap is back?), or took a heavy one without a heavy label.'
# Heavy to super-server: heavy and custom-timeout shards first, on the label array, then ordinary ones in the rest.
$both = Get-Routes (Set-CiShardRunners -Shards $shards -Count 5 -HeavyCount 2 -HeavyLabel 'super-server')
Assert-True ($both -ceq 'Heavy=self-hosted,aidotnet-cpu,super-server|Slow=self-hosted,aidotnet-cpu,super-server|Plain 1=aidotnet-cpu|Plain 2=aidotnet-cpu|Plain 3=aidotnet-cpu|Plain 4=hosted|Plain 5=hosted|Plain 6=hosted') `
    "Heavy shards did not go to the super-server label array, or ordinary shards did not take what was left ($both)."
$oneHeavy = Get-Routes (Set-CiShardRunners -Shards $shards -Count 99 -HeavyCount 1 -HeavyLabel 'super-server')
Assert-True ($oneHeavy -ceq 'Heavy=self-hosted,aidotnet-cpu,super-server|Plain 1=aidotnet-cpu|Plain 2=aidotnet-cpu|Plain 3=aidotnet-cpu|Plain 4=aidotnet-cpu|Plain 5=aidotnet-cpu|Plain 6=aidotnet-cpu|Slow=hosted') `
    "Heavy shards past the super-server capacity did not stay hosted ($oneHeavy)."
# No super-server online (HeavyCount 0): heavy and custom-timeout shards stay hosted.
Assert-True ((Get-Routes (Set-CiShardRunners -Shards $shards -Count 99 -HeavyCount 0 -HeavyLabel 'super-server')) -clike '*|Heavy=hosted|Slow=hosted') `
    'Heavy shards left the hosted pool with no super-server capacity.'
# The heavy count is bounded by the shared capacity.
Assert-True ((Get-Routes (Set-CiShardRunners -Shards $shards -Count 1 -HeavyCount 5 -HeavyLabel 'super-server')) -clike 'Heavy=self-hosted,aidotnet-cpu,super-server|Slow=hosted|Plain 1=hosted|*') `
    'Heavy routing went past the shared capacity.'
$json = ConvertTo-Json -InputObject @(Set-CiShardRunners -Shards @($heavy) -Count 1 -HeavyCount 1 -HeavyLabel 'super-server') -Compress
Assert-True ($json -clike '*"runner":`["self-hosted","aidotnet-cpu","super-server"`]*') "The heavy runner is not a JSON label array runs-on accepts ($json)."
Assert-True (@((Set-CiShardRunners -Shards $shards -Count 0 -HeavyCount 3 -HeavyLabel 'super-server') | Where-Object { $_.PSObject.Properties['runner'] }).Count -eq 0) `
    'Routing with a zero count still routed shards.'
Assert-True (@(Set-CiShardRunners -Shards @() -Count 3).Count -eq 0) 'Routing an empty selection produced shards.'
# Heavy by name: a shard on the canonical policy list with neither heavy nor timeout (Generated Layers A) is heavy.
$canonical = @(Get-CanonicalHeavyShardNames)
Assert-True ($canonical -ccontains 'ModelFamily - Generated Layers A' -and $canonical.Count -ge 20) `
    "The canonical heavy list was not read from Get-ShardCoveragePolicy.ps1 ($($canonical.Count) names)."
$byNameShard = [pscustomobject]@{ name = 'ModelFamily - Generated Layers A' }
$nameMix = @($byNameShard) + $plain
Assert-True ((Get-Routes (Set-CiShardRunners -Shards $nameMix -Count 99 -HeavyNames $canonical)) -clike 'Plain 1=aidotnet-cpu|*|ModelFamily - Generated Layers A=hosted') `
    'A heavy-by-name shard went to an ordinary runner with no heavy capacity.'
Assert-True ((Get-Routes (Set-CiShardRunners -Shards $nameMix -Count 99 -HeavyCount 1 -HeavyLabel 'super-server' -HeavyNames $canonical)) -clike
    'ModelFamily - Generated Layers A=self-hosted,aidotnet-cpu,super-server|Plain 1=aidotnet-cpu|*') 'A heavy-by-name shard did not go to the super-server.'
$missingPolicy = Join-Path ([IO.Path]::GetTempPath()) "no-policy-$([Guid]::NewGuid().ToString('N')).ps1"
Set-Content -LiteralPath $missingPolicy -Value "`$other = @(`n  'x'`n)"
$threw = $false
try { $null = Get-CanonicalHeavyShardNames -PolicyPath $missingPolicy } catch { $threw = $true }
Remove-Item -LiteralPath $missingPolicy
Assert-True $threw 'A policy file without the heavy list did not stop routing.'
# Failover stays intact: a heavy job on the super-server label array is a self-hosted failover job whose
# alternate attempt runs on ubuntu-latest.
. "$PSScriptRoot/RunnerFailover.ps1"
$heavyJob = [pscustomobject]@{ id = 7; labels = @('self-hosted', 'aidotnet-cpu', 'super-server'); runner_id = 3 }
$superServer = [pscustomobject]@{ id = 3; labels = @('self-hosted', 'Linux', 'X64', 'aidotnet-cpu', 'super-server') | ForEach-Object { [pscustomobject]@{ name = $_ } } }
Assert-True (Test-IsSelfHostedFailoverJob $heavyJob) 'A heavy job on the super-server label array is not recognised as a self-hosted failover job.'
$alternate = New-FailoverAlternateShard -Shard ([pscustomobject]@{ name = 'Heavy'; heavy = $true; runner = @('self-hosted', 'aidotnet-cpu', 'super-server') }) `
    -Job $heavyJob -Runners @($superServer) -TrustedSameRepository $true
Assert-True ($alternate.runner -ceq 'ubuntu-latest') 'A lost super-server heavy shard does not fail over to ubuntu-latest.'
# Get-SelfHostedShardPlan: only online runners carrying the label take shards; anything unusable routes none.
function New-Runner([string] $Status, [string[]] $Labels, [bool] $Busy = $false) {
    [pscustomobject]@{ status = $Status; busy = $Busy; labels = @($Labels | ForEach-Object { [pscustomobject]@{ name = $_ } }) }
}
$fleet = @((New-Runner 'online' @('self-hosted', 'cpu-a')), (New-Runner 'online' @('self-hosted', 'cpu-a')),
    (New-Runner 'offline' @('self-hosted', 'cpu-a')), (New-Runner 'online' @('self-hosted', 'gpu')))
$plan = Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":5}' -Runners $fleet
Assert-True ($plan.Count -eq 10 -and $plan.Label -ceq 'cpu-a' -and -not $plan.Warning) `
    'Two online runners at five shards each should take ten.'
Assert-True ($plan.HeavyLabel -ceq 'super-server' -and $plan.HeavyCount -eq 0) `
    'Without an online super-server the plan routed heavy shards, or the heavy label did not default to super-server.'
Assert-True ((Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":5}' -Runners $fleet -Pending 4).Count -eq 6) `
    'Jobs already queued for the label did not reduce the routed count.'
Assert-True ((Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":5}' -Runners $fleet -Pending 25).Count -eq 0) `
    'A backlog larger than the capacity still routed shards.'
Assert-True ((Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":5}' -Runners $fleet -Pending -3).Count -eq 10) `
    'A negative pending count raised the routed count.'
Assert-True ((Get-SelfHostedPendingJobs -Repository 'o/r' -Token '' -Label 'cpu-a') -eq 0) 'A missing token produced a pending count.'
# Second pages count: run 101 sits on the second page of queued runs, and run 1's matching job on the second page
# of its jobs. Each holds one pending cpu-a job; every other job is completed or on another label.
$fakeGet = { param([string] $Uri)
    if ($Uri -match 'runs\?status=queued&per_page=100&page=1$') { return @{ workflow_runs = @(1..100 | ForEach-Object { @{ id = $_ } }) } }
    if ($Uri -match 'runs\?status=queued&per_page=100&page=2$') { return @{ workflow_runs = @(@{ id = 101 }) } }
    if ($Uri -match 'runs\?status=') { return @{ workflow_runs = @() } }
    if ($Uri -match 'runs/1/jobs\?.*page=1$') { return @{ jobs = @(1..30 | ForEach-Object { @{ status = 'completed'; labels = @('cpu-a') } }) } }
    if ($Uri -match 'runs/1/jobs\?.*page=2$') { return @{ jobs = @(@{ status = 'queued'; labels = @('cpu-a') }) } }
    if ($Uri -match 'runs/101/jobs\?') { return @{ jobs = @(@{ status = 'in_progress'; labels = @('cpu-a') }, @{ status = 'queued'; labels = @('gpu') }) } }
    return @{ jobs = @() } }
$paged = Get-SelfHostedPendingJobs -Repository 'o/r' -Token 't' -Label 'cpu-a' -Get $fakeGet
Assert-True ($paged -eq 2) "Pending jobs on second pages were not counted (got $paged, expected 2)."
Assert-True ((Get-SelfHostedPendingJobs -Repository 'o/r' -Token 't' -Label 'cpu-a' -Get $fakeGet -BudgetSeconds 0) -eq 0) `
    'An exhausted scan budget did not fall back to 0.'
Assert-True ((Get-SelfHostedShardPlan -Config '{"label":"CPU-A","shardsPerRunner":5}' -Runners $fleet).Count -eq 0) `
    'A label matched a runner label of another case.'
Assert-True ((Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":5}' -Runners @()).Count -eq 0) `
    'Shards went to a label with no runners.'
$unset = Get-SelfHostedShardPlan -Config '' -Runners $fleet
Assert-True ($unset.Count -eq 0 -and -not $unset.Warning) 'An unset configuration should route nothing, quietly.'
foreach ($bad in @('not json', '{"shardsPerRunner":5}', '{"label":"a,b","shardsPerRunner":5}', '{"label":"cpu-a"}',
        '{"label":"cpu-a","shardsPerRunner":0}', '{"label":"cpu-a","shardsPerRunner":"many"}')) {
    $plan = Get-SelfHostedShardPlan -Config $bad -Runners $fleet
    Assert-True ($plan.Count -eq 0 -and $plan.Warning) "Malformed configuration $bad routed shards or said nothing."
}
$noList = Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":5}' -Runners $null
Assert-True ($noList.Count -eq 0 -and $noList.Warning) 'An unreadable runner list routed shards or said nothing.'
Assert-True ($null -eq (Get-SelfHostedRunners -Repository 'o/r' -Token '')) 'A missing token produced a runner list.'
# Heavy capacity: online runners carrying the shard label AND the heavy label; an offline super-server and a
# super-server without the shard label (outside the failover pool) count for nothing.
$mixed = @((New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'cpu-a')), (New-Runner 'offline' @('self-hosted', 'cpu-a')),
    (New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'cpu-a', 'super-server')),
    (New-Runner 'offline' @('self-hosted', 'cpu-a', 'super-server')), (New-Runner 'online' @('self-hosted', 'super-server')))
$plan = Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":4}' -Runners $mixed
Assert-True ($plan.Count -eq 8 -and $plan.HeavyCount -eq 4 -and $plan.HeavyLabel -ceq 'super-server') `
    "Two online cpu-a runners, one a super-server, should take 8 shards, 4 heavy (got $($plan.Count), $($plan.HeavyCount))."
$plan = Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":4,"heavyShardsPerRunner":2}' -Runners $mixed -Pending 3 -HeavyPending 1
Assert-True ($plan.Count -eq 5 -and $plan.HeavyCount -eq 1) "Pending backlog did not reduce both counts (got $($plan.Count), $($plan.HeavyCount))."
$plan = Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":4}' -Runners $mixed -Pending 7
Assert-True ($plan.Count -eq 1 -and $plan.HeavyCount -eq 1) 'The heavy count went past the shared capacity.'
$plan = Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":4,"heavyLabel":""}' -Runners $mixed
Assert-True ($plan.Count -eq 8 -and $plan.HeavyCount -eq 0 -and $plan.HeavyLabel -ceq '' -and -not $plan.Warning) 'heavyLabel "" did not turn heavy routing off.'
$plan = Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":4,"heavyLabel":"big"}' -Runners $mixed
Assert-True ($plan.HeavyCount -eq 0 -and $plan.HeavyLabel -ceq 'big') 'A heavy label no online runner carries routed heavy shards.'
foreach ($bad in @('{"label":"cpu-a","shardsPerRunner":4,"heavyLabel":"a b"}', '{"label":"cpu-a","shardsPerRunner":4,"heavyShardsPerRunner":0}')) {
    $plan = Get-SelfHostedShardPlan -Config $bad -Runners $mixed
    Assert-True ($plan.Count -eq 0 -and $plan.Warning) "Malformed optional heavy field $bad routed shards or said nothing."
}
# Offline fleet: nothing routes, every shard stays hosted.
$offline = @((New-Runner 'offline' @('self-hosted', 'cpu-a')), (New-Runner 'offline' @('self-hosted', 'cpu-a', 'super-server')))
$plan = Get-SelfHostedShardPlan -Config '{"label":"cpu-a","shardsPerRunner":4}' -Runners $offline
Assert-True ($plan.Count -eq 0 -and $plan.HeavyCount -eq 0 -and -not $plan.Warning) 'An offline fleet was given shards.'
Assert-True (@((Set-CiShardRunners -Shards $shards -Count $plan.Count -Label $plan.Label -HeavyCount $plan.HeavyCount -HeavyLabel $plan.HeavyLabel) |
    Where-Object { $_.PSObject.Properties['runner'] }).Count -eq 0) 'With every runner offline a shard left the hosted pool.'
# One scan counts several labels: run 101's in-progress job carries both labels.
$fakeMulti = { param([string] $Uri)
    if ($Uri -match 'runs\?status=queued&per_page=100&page=1$') { return @{ workflow_runs = @(@{ id = 101 }) } }
    if ($Uri -match 'runs\?status=') { return @{ workflow_runs = @() } }
    return @{ jobs = @(@{ status = 'in_progress'; labels = @('self-hosted', 'cpu-a', 'super-server') }, @{ status = 'queued'; labels = @('cpu-a') },
        @{ status = 'completed'; labels = @('cpu-a', 'super-server') }) } }
$counts = Get-SelfHostedPendingJobCounts -Repository 'o/r' -Token 't' -Labels @('cpu-a', 'super-server', '') -Get $fakeMulti
Assert-True ($counts['cpu-a'] -eq 2 -and $counts['super-server'] -eq 1 -and $counts.Count -eq 2) 'Pending counts per label are wrong.'
$counts = Get-SelfHostedPendingJobCounts -Repository 'o/r' -Token 't' -Labels @('cpu-a', 'super-server') -Get $fakeMulti -BudgetSeconds 0
Assert-True ($counts['cpu-a'] -eq 0 -and $counts['super-server'] -eq 0) 'An exhausted multi-label scan did not fall back to zeros.'
# Get-ControlRunsOn: a free aidotnet-control runner, then a free runner of the shard label, then ubuntu-latest. Free is
# online, idle, and fewer jobs queued for or running on the label plus other runs still deciding than online runners.
$controlArray = '["self-hosted","linux","x64","aidotnet-control"]'
$cpuArray = '["self-hosted","linux","x64","aidotnet-cpu"]'
$ctl = New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'aidotnet-control')
$ctlBusy = New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'aidotnet-control') $true
$ctlOff = New-Runner 'offline' @('self-hosted', 'Linux', 'X64', 'aidotnet-control')
$cpuIdle = New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'aidotnet-cpu')
$cpuBusy = New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'aidotnet-cpu') $true
$cpuOff = New-Runner 'offline' @('self-hosted', 'Linux', 'X64', 'aidotnet-cpu')
$gpuIdle = New-Runner 'online' @('self-hosted', 'Windows', 'X64', 'gpu')
$route = Get-ControlRunsOn -Runners @($ctl, $cpuIdle)
Assert-True ($route.Tier -ceq 'control' -and $route.Value -ceq $controlArray) "A free control runner did not take the control jobs ($($route.Value))."
# A busy control runner never takes another job: an idle cpu runner does, else the hosted pool.
$route = Get-ControlRunsOn -Runners @($ctlBusy, $cpuIdle) -Pending @{ 'aidotnet-control' = 1 }
Assert-True ($route.Tier -ceq 'cpu' -and $route.Value -ceq $cpuArray) "A busy control runner did not hand the control jobs to an idle cpu runner ($($route.Value))."
$route = Get-ControlRunsOn -Runners @($ctlBusy, $cpuBusy, $gpuIdle) -Pending @{ 'aidotnet-control' = 1; 'aidotnet-cpu' = 1 }
Assert-True ($route.Tier -ceq 'hosted' -and $route.Value -ceq '"ubuntu-latest"') "A busy control runner kept the control jobs, or a GPU runner took them ($($route.Value))."
# Idle but already claimed: a job queued for the label, or another run still deciding, takes the free runner first.
$route = Get-ControlRunsOn -Runners @($ctl, $cpuIdle) -Pending @{ 'aidotnet-control' = 1; 'aidotnet-cpu' = 1 }
Assert-True ($route.Tier -ceq 'hosted') "A runner another queued job already targets took the control jobs ($($route.Tier))."
$route = Get-ControlRunsOn -Runners @($ctl) -Pending @{} -Claimants 1
Assert-True ($route.Tier -ceq 'hosted') 'A runner another run is deciding for took the control jobs.'
# Shards queued for the cpu label keep the control jobs off it even while one of its runners is idle.
$route = Get-ControlRunsOn -Runners @($ctlBusy, $cpuIdle, $cpuBusy) -Pending @{ 'aidotnet-control' = 1; 'aidotnet-cpu' = 7 }
Assert-True ($route.Tier -ceq 'hosted') 'The control jobs queued behind shards waiting for the cpu runners.'
# An unreadable queue or runner list, an offline or empty fleet: hosted.
Assert-True ((Get-ControlRunsOn -Runners @($ctl) -Pending $null).Tier -ceq 'hosted') 'An unreadable job queue did not fall back to ubuntu-latest.'
Assert-True ((Get-ControlRunsOn -Runners $null).Tier -ceq 'hosted') 'An unreadable runner list did not fall back to ubuntu-latest.'
Assert-True ((Get-ControlRunsOn -Runners @()).Tier -ceq 'hosted') 'An empty fleet did not fall back to ubuntu-latest.'
$route = Get-ControlRunsOn -Runners @($ctlOff, $cpuOff, $gpuIdle)
Assert-True ($route.Tier -ceq 'hosted' -and $route.Value -ceq '"ubuntu-latest"') 'With every Linux self-hosted runner offline the control jobs did not fall back to ubuntu-latest.'
$route = Get-ControlRunsOn -Config '{"label":"cpu-a","shardsPerRunner":4}' -Runners @($ctlOff, (New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'cpu-a')))
Assert-True ($route.Tier -ceq 'cpu' -and $route.Value -ceq '["self-hosted","linux","x64","cpu-a"]') 'The cpu tier ignored the configured shard label.'
Assert-True ((Get-ControlRunsOn -Config 'not json' -Runners @($cpuIdle)).Tier -ceq 'cpu') 'Malformed configuration broke control routing.'
$labels = Get-ControlRoutingLabels -Config '{"label":"cpu-a"}'
Assert-True ($labels.Control -ceq 'aidotnet-control' -and $labels.Cpu -ceq 'cpu-a') 'The routing labels ignored the configured shard label.'
foreach ($r in @((Get-ControlRunsOn -Runners @($ctl)), (Get-ControlRunsOn -Runners @($cpuIdle)), (Get-ControlRunsOn -Runners @($cpuBusy)))) {
    $null = $r.Value | ConvertFrom-Json
}

# Get-BuildRunsOn: each build takes one free slot of the cpu label, in order; never the control runner.
$cpuIdle2 = New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'aidotnet-cpu')
$tiers = @(Get-BuildRunsOn -Runners @($ctl, $cpuIdle, $cpuIdle2) -Pending @{} | ForEach-Object Tier)
Assert-True (($tiers -join ',') -ceq 'cpu,cpu') "Two idle cpu runners did not take both builds ($($tiers -join ','))."
$routes = @(Get-BuildRunsOn -Runners @($ctl, $cpuIdle, $cpuBusy) -Pending @{ 'aidotnet-cpu' = 1 })
Assert-True ((($routes | ForEach-Object Tier) -join ',') -ceq 'cpu,hosted' -and $routes[0].Value -ceq $cpuArray -and $routes[1].Value -ceq '"ubuntu-latest"') `
    "One free cpu slot did not take exactly one build ($(($routes | ForEach-Object Tier) -join ','))."
$tiers = @(Get-BuildRunsOn -Runners @($ctl, $cpuBusy, $gpuIdle) -Pending @{ 'aidotnet-cpu' = 1 } | ForEach-Object Tier)
Assert-True (($tiers -join ',') -ceq 'hosted,hosted') 'A build went to the control runner, a GPU runner or a busy cpu runner.'
# Idle cpu runners that queued shards already target, or that other runs are deciding for, take no build.
$tiers = @(Get-BuildRunsOn -Runners @($cpuIdle, $cpuIdle2) -Pending @{ 'aidotnet-cpu' = 2 } | ForEach-Object Tier)
Assert-True (($tiers -join ',') -ceq 'hosted,hosted') 'A build took a cpu runner that queued shards already target.'
$tiers = @(Get-BuildRunsOn -Runners @($cpuIdle, $cpuIdle2) -Pending @{} -Claimants 1 | ForEach-Object Tier)
Assert-True (($tiers -join ',') -ceq 'cpu,hosted') 'A build took a cpu runner another run is deciding for.'
foreach ($bad in @(@{ Runners = $null; Pending = @{} }, @{ Runners = @($cpuIdle); Pending = $null }, @{ Runners = @($cpuOff); Pending = @{} })) {
    $tiers = @(Get-BuildRunsOn -Runners $bad.Runners -Pending $bad.Pending | ForEach-Object Tier)
    Assert-True (($tiers -join ',') -ceq 'hosted,hosted') 'An unreadable or offline fleet did not build hosted.'
}
$route = @(Get-BuildRunsOn -Config '{"label":"cpu-a"}' -Runners @((New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'cpu-a'))) -Count 1)
Assert-True ($route.Count -eq 1 -and $route[0].Value -ceq '["self-hosted","linux","x64","cpu-a"]') 'The builds ignored the configured shard label.'

# Get-ControlRouteState reads the live queue: every run's open jobs per label, and the slots other runs' routing steps
# may hold. Step names and slot counts are Resolve-ControlRunsOn.ps1's.
$routing = @{ 'Route select-shards' = 1; 'Route builds' = 2; 'Route reconcile-shard-attempts' = 1 }
$now = [DateTime]::Parse('2026-12-13T18:00:00Z').ToUniversalTime()
$job = { param([string] $Name, [string] $Status, [string[]] $Labels, [object[]] $Steps = @())
    @{ name = $Name; status = $Status; labels = $Labels; steps = $Steps } }
$step = { param([string] $Name, [string] $Status, [int] $SecondsAgo = 0)
    $s = @{ name = $Name; status = $Status }
    if ($Status -eq 'completed') { $s.completed_at = $now.AddSeconds(-$SecondsAgo).ToString('o') }
    $s }
$fake = { param([hashtable] $Queued, [hashtable] $InProgress)
    { param([string] $Uri)
        if ($Uri -match 'runs\?status=queued&per_page=100&page=1$') { return @{ workflow_runs = @($Queued.Keys | ForEach-Object { @{ id = $_ } }) } }
        if ($Uri -match 'runs\?status=in_progress&per_page=100&page=1$') { return @{ workflow_runs = @($InProgress.Keys | ForEach-Object { @{ id = $_ } }) } }
        if ($Uri -match 'runs\?status=') { return @{ workflow_runs = @() } }
        $id = [long] ([regex]::Match($Uri, 'runs/(\d+)/jobs').Groups[1].Value)
        $all = $Queued + $InProgress
        return @{ jobs = @($all[$id]) } }.GetNewClosure() }
$state = { param($Get, [long] $RunId, [string[]] $Labels = @('aidotnet-control', 'aidotnet-cpu'))
    Get-ControlRouteState -Repository 'o/r' -Token 't' -Labels $Labels -RunId $RunId -RoutingSteps $routing -Get $Get -Now $now }

# THE RACE, control: runs 10, 11 and 12 are all in their select-shards routing step; one free control runner. Each
# counts the other two, whatever their run ids, so none takes the runner only one of them could have.
$racing = @{}
foreach ($id in 10, 11, 12) { $racing[[long] $id] = @(& $job 'Resolve certified PR validation' 'in_progress' @('ubuntu-latest') @((& $step 'Route select-shards' 'in_progress'))) }
$get = & $fake @{} $racing
$tiers = foreach ($id in 10, 11, 12) { $s = & $state $get $id; (Get-ControlRunsOn -Runners @($ctl, $cpuBusy) -Pending $s.Pending -Claimants $s.Claimants).Tier }
Assert-True (@($tiers | Where-Object { $_ -cne 'hosted' }).Count -le 1) "Three runs deciding at once oversubscribed the one free control runner ($($tiers -join ','))."
# With three free control runners, the same three runs each still find one.
$tiers = foreach ($id in 10, 11, 12) { $s = & $state $get $id; (Get-ControlRunsOn -Runners @($ctl, $ctl, $ctl) -Pending $s.Pending -Claimants $s.Claimants).Tier }
Assert-True (($tiers -join ',') -ceq 'control,control,control') "Three runs deciding at once left free control runners unused ($($tiers -join ','))."
# THE RACE, builds: runs 10 and 11 route their builds at once onto three idle cpu runners. Each counts the other's
# two slots and takes one; together they never take more than the three there are.
$racing = @{}
foreach ($id in 10, 11) { $racing[[long] $id] = @(& $job 'Select shards' 'in_progress' @('self-hosted', 'linux', 'x64', 'aidotnet-control') @((& $step 'Route builds' 'in_progress'))) }
$get = & $fake @{} $racing
$cpuIdle3 = New-Runner 'online' @('self-hosted', 'Linux', 'X64', 'aidotnet-cpu')
$taken = foreach ($id in 10, 11) { $s = & $state $get $id; @(Get-BuildRunsOn -Runners @($cpuIdle, $cpuIdle2, $cpuIdle3) -Pending $s.Pending -Claimants $s.Claimants | Where-Object Tier -ceq 'cpu').Count }
Assert-True (($taken -join ',') -ceq '1,1') "Two runs routing builds at once took $($taken -join ',') of three free cpu runners."
# THE RACE, out of order (review of #2866): run 11 scans while run 10 is still on an earlier step, then run 10 reaches
# its routing step while run 11 is still in its own. Run 10 counts run 11 although 11 > 10, so only run 11 takes the
# one free runner.
$early = & $fake @{} @{ [long] 10 = @(& $job 'Resolve certified PR validation' 'in_progress' @('ubuntu-latest') @((& $step 'Resolve exact-tree PR run' 'in_progress'), (& $step 'Route select-shards' 'pending')))
    [long] 11 = @(& $job 'Resolve certified PR validation' 'in_progress' @('ubuntu-latest') @((& $step 'Route select-shards' 'in_progress'))) }
$late = & $fake @{} @{ [long] 10 = @(& $job 'Resolve certified PR validation' 'in_progress' @('ubuntu-latest') @((& $step 'Route select-shards' 'in_progress')))
    [long] 11 = @(& $job 'Resolve certified PR validation' 'in_progress' @('ubuntu-latest') @((& $step 'Route select-shards' 'in_progress'))) }
$s11 = & $state $early 11
$s10 = & $state $late 10
$tiers = @((Get-ControlRunsOn -Runners @($ctl) -Pending $s11.Pending -Claimants $s11.Claimants).Tier, (Get-ControlRunsOn -Runners @($ctl) -Pending $s10.Pending -Claimants $s10.Claimants).Tier)
Assert-True (($tiers -join ',') -ceq 'control,hosted') "An earlier run that reached routing later took the runner a later run had already taken ($($tiers -join ','))."
# Get-SettledControlRouteState: a competing step the API does not list at the first scan is seen at the second, the
# larger count wins, and with no competitor the free runner is still taken.
$scans = [System.Collections.Generic.Queue[object]]::new()
$scans.Enqueue([pscustomobject]@{ Pending = @{ 'aidotnet-control' = 0 }; Claimants = 0 })
$scans.Enqueue([pscustomobject]@{ Pending = @{ 'aidotnet-control' = 0; 'aidotnet-cpu' = 2 }; Claimants = 1 })
$slept = [System.Collections.Generic.List[int]]::new()
$s = Get-SettledControlRouteState -ScanArguments @{} -SettleSeconds 10 -Scan { param($a) $scans.Dequeue() } -Sleep { param($seconds) $slept.Add($seconds) }
Assert-True ($s.Claimants -eq 1 -and $s.Pending['aidotnet-cpu'] -eq 2 -and ($slept -join ',') -ceq '10') 'The settled scan did not keep the larger counts of its two scans.'
Assert-True ((Get-ControlRunsOn -Runners @($ctl) -Pending $s.Pending -Claimants $s.Claimants).Tier -ceq 'hosted') 'A competitor seen only at the second scan did not keep this run off the runner.'
$scans.Enqueue([pscustomobject]@{ Pending = @{ 'aidotnet-control' = 0 }; Claimants = 0 })
$scans.Enqueue([pscustomobject]@{ Pending = @{ 'aidotnet-control' = 0 }; Claimants = 0 })
$s = Get-SettledControlRouteState -ScanArguments @{} -Scan { param($a) $scans.Dequeue() } -Sleep { param($seconds) }
Assert-True ((Get-ControlRunsOn -Runners @($ctl) -Pending $s.Pending -Claimants $s.Claimants).Tier -ceq 'control') 'With no competitor the settled scan gave up a free runner.'
$scans.Enqueue([pscustomobject]@{ Pending = @{ 'aidotnet-control' = 0 }; Claimants = 0 })
$scans.Enqueue([pscustomobject]@{ Pending = $null; Claimants = 0 })
$s = Get-SettledControlRouteState -ScanArguments @{} -Scan { param($a) $scans.Dequeue() } -Sleep { param($seconds) }
Assert-True ($null -eq $s.Pending) 'A failed second scan did not fail the settled state.'
# Twelve runs decide one after another against a control runner, three idle cpu runners and one busy one. Each
# decision's jobs then show as queued for the next: no runner ever gets more jobs than it can start.
$fleet = @($ctl, $cpuIdle, $cpuIdle2, $cpuIdle3, $cpuBusy)
$queue = @{ 'aidotnet-control' = 0; 'aidotnet-cpu' = 1 }
$assigned = @{ control = 0; cpu = 0; hosted = 0 }
for ($i = 0; $i -lt 12; $i++) {
    $r = Get-ControlRunsOn -Runners $fleet -Pending $queue
    $assigned[$r.Tier]++
    if ($r.Tier -ceq 'control') { $queue['aidotnet-control']++ } elseif ($r.Tier -ceq 'cpu') { $queue['aidotnet-cpu']++ }
    foreach ($b in @(Get-BuildRunsOn -Runners $fleet -Pending $queue)) { $assigned[$b.Tier]++; if ($b.Tier -ceq 'cpu') { $queue['aidotnet-cpu']++ } }
}
Assert-True ($assigned.control -eq 1 -and $assigned.cpu -eq 3 -and $assigned.hosted -eq 32) `
    "Twelve runs oversubscribed the fleet (control $($assigned.control), cpu $($assigned.cpu), hosted $($assigned.hosted))."
# A routing step that finished a moment ago may not have queued its jobs yet: it holds its slots. One that finished
# long ago has either queued them (counted as pending) or gone hosted. A run still on earlier steps holds nothing.
$s = & $state (& $fake @{} @{ [long] 20 = @(& $job 'Select shards' 'completed' @('ubuntu-latest') @((& $step 'Route builds' 'completed' 30))); [long] 21 = @() }) 21
Assert-True ($s.Claimants -eq 2) "A build decision made 30 s ago held $($s.Claimants) slot(s), not 2."
$s = & $state (& $fake @{} @{ [long] 20 = @(& $job 'Select shards' 'completed' @('ubuntu-latest') @((& $step 'Route builds' 'completed' 900))); [long] 21 = @() }) 21
Assert-True ($s.Claimants -eq 0) 'A routing decision from fifteen minutes ago still held a runner.'
$s = & $state (& $fake @{} @{ [long] 20 = @(& $job 'Select shards' 'in_progress' @('ubuntu-latest') @((& $step 'Select shards' 'in_progress'), (& $step 'Route builds' 'pending'))); [long] 21 = @() }) 21
Assert-True ($s.Claimants -eq 0) 'A run that had not reached its routing step held a runner.'
# A later run in its routing step is counted by an earlier one too: run ids say nothing about who decides first.
$s = & $state (& $fake @{} @{ [long] 30 = @(& $job 'Resolve certified PR validation' 'in_progress' @('ubuntu-latest') @((& $step 'Route select-shards' 'in_progress'))) }) 29
Assert-True ($s.Claimants -eq 1) 'An earlier run ignored a later run that was deciding at the same time.'
# Queued jobs of every run count against their label; the run's own routing steps are not claimants.
$s = & $state (& $fake @{ [long] 40 = @(& $job 'Build' 'queued' @('self-hosted', 'linux', 'x64', 'aidotnet-cpu')), (& $job 'Select shards' 'queued' @('self-hosted', 'linux', 'x64', 'aidotnet-control')) } `
    @{ [long] 41 = @(& $job 'Resolve certified PR validation' 'in_progress' @('ubuntu-latest') @((& $step 'Route select-shards' 'in_progress'))) }) 41
Assert-True ($s.Pending['aidotnet-control'] -eq 1 -and $s.Pending['aidotnet-cpu'] -eq 1 -and $s.Claimants -eq 0) 'The live queue was counted wrongly.'
Assert-True ((Get-ControlRunsOn -Runners @($ctl) -Pending $s.Pending -Claimants $s.Claimants).Tier -ceq 'hosted') `
    "Another run's queued control job did not keep this run off the control runner."
Assert-True (@(Get-BuildRunsOn -Runners @($cpuIdle) -Pending $s.Pending -Claimants $s.Claimants)[0].Tier -ceq 'hosted') `
    "Another run's queued build did not keep this run's build off the cpu runner."
# The routing job's own runner is free once that job ends, so its job is not counted. Every other job there is.
$own = @{ name = 'Resolve certified PR validation'; status = 'in_progress'; labels = @('self-hosted', 'aidotnet-control'); runner_name = 'control-1'; steps = @() }
$next = @{ name = 'Select shards'; status = 'queued'; labels = @('self-hosted', 'aidotnet-control'); runner_name = $null; steps = @() }
$ownState = { param([hashtable] $Queued, [hashtable] $InProgress, [string] $OwnRunner)
    Get-ControlRouteState -Repository 'o/r' -Token 't' -Labels @('aidotnet-control') -RunId 50 -RoutingSteps $routing -Get (& $fake $Queued $InProgress) -Now $now -OwnRunner $OwnRunner }
$s = & $ownState @{} @{ [long] 50 = @($own) } 'control-1'
Assert-True ($s.Pending['aidotnet-control'] -eq 0) 'A routing job on the control runner kept the job it routes off that runner.'
$s = & $ownState @{ [long] 51 = @($next) } @{ [long] 50 = @($own) } 'control-1'
Assert-True ($s.Pending['aidotnet-control'] -eq 1) "Another run's job waiting for the control runner was not counted."
$s = & $ownState @{} @{ [long] 52 = @($own) } 'control-1'
Assert-True ($s.Pending['aidotnet-control'] -eq 1) "Another run's job on the same runner was taken for this run's own."
$s = & $ownState @{} @{ [long] 50 = @($own) } 'GitHub Actions 7'
Assert-True ($s.Pending['aidotnet-control'] -eq 1) 'A job on another runner was taken for the routing job.'
# A scan that fails, or has no token, gives no counts: the caller routes hosted.
$s = Get-ControlRouteState -Repository 'o/r' -Token 't' -Labels @('aidotnet-control') -RunId 1 -RoutingSteps $routing -Get { throw 'HTTP 502' }
Assert-True ($null -eq $s.Pending -and (Get-ControlRunsOn -Runners @($ctl) -Pending $s.Pending).Tier -ceq 'hosted') 'A failed queue scan routed to a self-hosted runner.'
Assert-True ($null -eq (Get-ControlRouteState -Repository 'o/r' -Token '' -Labels @('aidotnet-control') -RunId 1 -RoutingSteps $routing).Pending) 'A scan without a token reported counts.'
# Resolve-ControlRunsOn: untrusted code and a missing token write the hosted value to every output, and never fail.
$out = Join-Path ([IO.Path]::GetTempPath()) "control-runs-on-$PID.txt"
foreach ($case in @(@{ Trusted = $false; Token = 't' }, @{ Trusted = $true; Token = '' })) {
    Remove-Item -LiteralPath $out -ErrorAction SilentlyContinue
    & "$PSScriptRoot/Resolve-ControlRunsOn.ps1" -Repository 'o/r' -RunId 1 -Trusted $case.Trusted -Token $case.Token -OutputPath $out | Out-Null
    Assert-True ((Get-Content -LiteralPath $out -Raw).Trim() -ceq 'control_runs_on="ubuntu-latest"') "Resolve-ControlRunsOn did not route hosted (trusted $($case.Trusted))."
    Remove-Item -LiteralPath $out -ErrorAction SilentlyContinue
    & "$PSScriptRoot/Resolve-ControlRunsOn.ps1" -Repository 'o/r' -RunId 1 -Trusted $case.Trusted -Token $case.Token -Kind Build -Outputs build_runs_on, build_compat_runs_on -OutputPath $out | Out-Null
    Assert-True (((Get-Content -LiteralPath $out) -join '|') -ceq 'build_runs_on="ubuntu-latest"|build_compat_runs_on="ubuntu-latest"') "Resolve-ControlRunsOn -Kind Build did not route hosted (trusted $($case.Trusted))."
}
Remove-Item -LiteralPath $out -ErrorAction SilentlyContinue
$workflow = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../../.github/workflows/sonarcloud.yml') -Raw
# A job a routing step can send to a self-hosted runner installs the CLI tools its scripts call (review of #2866):
# ensure-ci-tools installs into one job's RUNNER_TEMP, so each such job that calls yq needs it itself.
foreach ($jobName in 'build', 'select-shards') {
    $m = [regex]::Match($workflow, "(?ms)^  $([regex]::Escape($jobName)):\r?\n(?<body>.*?)(?=^  [a-z0-9_-]+:\r?$)")
    Assert-True $m.Success "sonarcloud.yml has no job '$jobName'."
    $body = $m.Groups['body'].Value
    Assert-True ($body -cmatch 'runs-on: \$\{\{ fromJSON\(needs\.') "Job '$jobName' is no longer routed at run time; revisit this check."
    $tools = [regex]::Match($body, "(?s)uses: \./\.github/actions/ensure-ci-tools\r?\n\s+with:(?<with>(?:\r?\n\s+[a-z]+: '[a-z]+')+)")
    $firstYq = [regex]::Match($body, '(?m)^\s+run: .*(?:Assert-ShardInventory|Select-AffectedTests|Select-Shards)\.ps1')
    if ($firstYq.Success) {
        Assert-True ($tools.Success -and $tools.Index -lt $firstYq.Index -and $tools.Groups['with'].Value -cmatch "yq: 'true'") `
            "Job '$jobName' can run on a self-hosted runner without yq: it calls a yq script before ensure-ci-tools installs yq."
    }
}
# The step names the planner counts are the workflow's.
foreach ($name in $routing.Keys) { Assert-True ($workflow -cmatch "(?m)^\s+- name: $([regex]::Escape($name))\s*$") "sonarcloud.yml has no routing step named '$name'." }
Write-Host 'Workload partitions passed, including five executions of the shipping workflow emitter, six malformed kinds and six nightly-deferral cases, shard runner routing and self-hosted planning.'
exit 0
