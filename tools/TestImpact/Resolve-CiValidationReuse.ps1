<#
.SYNOPSIS
    Resolves CI evidence for a landed pull request: exact-tree reuse, or delta reuse when the pull
    request was behind its base branch.

.DESCRIPTION
    A Validation certificate suppresses build/test/model validation but deliberately reruns
    CodeQL and Sonar. A Complete certificate suppresses both stages. Every runtime certificate
    additionally requires the immutable analysis, outcome-ledger, and coverage artifacts that the
    landed run must promote. Missing, malformed, stale, or tree-mismatched evidence fails closed.

    DELTA REUSE. A pull request merged while behind its base branch lands a tree that differs from
    the one its run validated - by exactly the commits the base branch gained in between (Δ).
    Exact-tree matching can never reuse that, which is why nearly every merge re-ran the full
    matrix. With a certified map, Δ is selected like any other change:

      * Δ needs the full matrix (a CI-control, build or unmappable edit)  -> run everything.
      * Δ has runtime effects                                           -> re-run every affected shard,
        and import the pull request's artifacts for the rest, so the landed commit's ledger,
        analysis and coverage still describe every shard the pull request validated.

    Shards affected only by Δ still run: intervening master commits might not have passed.

    Delta reuse is at most Validation-scoped: CodeQL and Sonar analysed a different tree, so they
    always run again on the landed one.

    UNTESTED COMMITS. A push cancels the run of the push before it, so reuse is allowed only while every
    earlier code commit of the branch has test results of its own. Otherwise this push runs every test, and so
    tests that code too; a documentation push can then never replace a code commit's run with a skipped one.
#>
[CmdletBinding(DefaultParameterSetName = 'Resolve')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Resolve')] [string] $Repository,
    [Parameter(Mandatory, ParameterSetName = 'Resolve')] [string] $CommitSha,
    [Parameter(Mandatory, ParameterSetName = 'Resolve')] [string] $EventName,
    [Parameter(Mandatory, ParameterSetName = 'Resolve')] [string] $ExpectedBaseBranch,
    [Parameter(Mandatory, ParameterSetName = 'Resolve')] [string] $GitHubOutput,
    [Parameter(ParameterSetName = 'Resolve')] [ValidateRange(0, 120)] [int] $WaitMinutes = 40,
    # Delta reuse inputs. Without a certified map there is nothing to select with, and an
    # exact-tree mismatch keeps failing closed exactly as before.
    [Parameter(ParameterSetName = 'Resolve')]
    [Parameter(Mandatory, ParameterSetName = 'PlanDelta')] [AllowEmptyString()] [string] $MapFile,
    [Parameter(ParameterSetName = 'Resolve')]
    [Parameter(Mandatory, ParameterSetName = 'PlanDelta')] [AllowEmptyString()] [string] $ShardManifestFile,
    [Parameter(ParameterSetName = 'Resolve')]
    [Parameter(ParameterSetName = 'PlanDelta')] [string] $SelectorPath = "$PSScriptRoot/Select-Shards.ps1",
    # Offline delta planning against the checked-out landed commit, for tests and diagnosis:
    # the tested merge commit's parents and tree, and the shards its run executed.
    [Parameter(Mandatory, ParameterSetName = 'PlanDelta')] [switch] $PlanDelta,
    [Parameter(Mandatory, ParameterSetName = 'PlanDelta')] [string] $TestedBaseSha,
    [Parameter(Mandatory, ParameterSetName = 'PlanDelta')] [string] $TestedHeadSha,
    [Parameter(Mandatory, ParameterSetName = 'PlanDelta')] [string] $TestedTree,
    [Parameter(Mandatory, ParameterSetName = 'PlanDelta')] [AllowEmptyString()] [string] $PullRequestShardsJson,
    [Parameter(Mandatory, ParameterSetName = 'PlanDelta')] [string] $OutFile,
    [Parameter(Mandatory, ParameterSetName = 'SelfTest')] [switch] $SelfTest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/RunnerFailover.ps1"

enum CiValidationReuseScope {
    None
    Validation
    Complete
}

enum CiDeltaReuseMode {
    None
    Reuse
    Partial
}

enum CiPushTipState {
    Current
    Superseded
    Unverifiable
}

function Get-PushTipState {
    try {
        $tip = Invoke-GhJson @('api', "repos/$Repository/git/ref/heads/$([uri]::EscapeDataString($ExpectedBaseBranch))")
        $tipSha = [string] $tip.object.sha
        if ($tipSha -cnotmatch '^[0-9a-f]{40}$') { return [CiPushTipState]::Unverifiable }
        if ($tipSha -cne $CommitSha) { return [CiPushTipState]::Superseded }
        return [CiPushTipState]::Current
    }
    catch { return [CiPushTipState]::Unverifiable }
}

function ConvertTo-RequiredBooleanProperty {
    param($Object, [string] $Name)
    if (-not $Object.PSObject.Properties[$Name] -or $Object.$Name -isnot [bool]) {
        throw "certificate property '$Name' must be a JSON boolean"
    }
    return [bool] $Object.$Name
}

function Test-JsonInteger {
    param($Value)
    return $Value -is [byte] -or $Value -is [sbyte] -or
        $Value -is [short] -or $Value -is [ushort] -or
        $Value -is [int] -or $Value -is [uint] -or
        $Value -is [long] -or $Value -is [ulong]
}

function ConvertTo-CertificateEvidence {
    param(
        [Parameter(Mandatory)] $Certificate,
        [Parameter(Mandatory)] [long] $ExpectedRunId
    )

    foreach ($name in 'schemaVersion', 'runId', 'testedSha', 'event') {
        if (-not $Certificate.PSObject.Properties[$name]) { throw "certificate is missing $name" }
    }
    $schema = 0
    if (-not [int]::TryParse([string] $Certificate.schemaVersion, [ref] $schema)) {
        throw 'certificate schemaVersion must be an integer'
    }
    $runId = 0L
    if (-not [long]::TryParse([string] $Certificate.runId, [ref] $runId) -or
        $runId -ne $ExpectedRunId) {
        throw 'certificate runId does not match its workflow run'
    }
    $testedSha = [string] $Certificate.testedSha
    if ($testedSha -cnotmatch '^[0-9a-f]{40}$') {
        throw 'certificate testedSha must be a lowercase 40-character Git SHA'
    }
    $event = [string] $Certificate.event
    if ($event -cne 'pull_request' -and $event -cne 'merge_group') {
        throw "certificate has unsupported event '$event'"
    }
    $requiresValidation = $true

    $scope = [CiValidationReuseScope]::None
    if ($schema -ne 4) { throw "unsupported certificate schemaVersion $schema; runner evidence requires schema 4" }
    $requiresValidation = ConvertTo-RequiredBooleanProperty $Certificate 'requiresValidation'
    $requiresTests = ConvertTo-RequiredBooleanProperty $Certificate 'requiresTests'
    if ($requiresTests -and -not $requiresValidation) { throw 'schema-v4 test requirements cannot omit validation' }
    if (-not (Test-JsonInteger $Certificate.schemaVersion) -or -not (Test-JsonInteger $Certificate.runId)) {
        throw 'schema-v4 certificate schemaVersion and runId must be JSON integers'
    }
    foreach ($name in 'scope', 'testedTree', 'gateConclusion', 'runnerFailoverProof') {
        if (-not $Certificate.PSObject.Properties[$name]) { throw "schema-v4 certificate is missing $name" }
    }
    if ([string] $Certificate.gateConclusion -cne 'success') { throw 'schema-v4 certificate did not pass its gate' }
    if ($Certificate.scope -isnot [string]) { throw 'schema-v4 certificate scope must be a named JSON string' }
    $scopeText = [string] $Certificate.scope
    if (-not [Enum]::TryParse[CiValidationReuseScope]($scopeText, $false, [ref] $scope) -or
        -not [Enum]::IsDefined([CiValidationReuseScope], $scope) -or
        $scope -eq [CiValidationReuseScope]::None -or $scope.ToString() -cne $scopeText) {
        throw "schema-v4 certificate has unsupported scope '$scopeText'"
    }
    $testedTree = [string] $Certificate.testedTree
    if ($testedTree -cnotmatch '^[0-9a-f]{40}$') { throw 'schema-v4 certificate testedTree must be a lowercase 40-character Git SHA' }
    $proofBinding = $Certificate.runnerFailoverProof
    foreach ($name in 'artifactId', 'digest', 'runAttempt') {
        if ($null -eq $proofBinding -or -not $proofBinding.PSObject.Properties[$name] -or $proofBinding.$name -isnot [string]) {
            throw "schema-v4 runner proof binding '$name' must be a JSON string"
        }
    }
    if ($proofBinding.artifactId -cnotmatch '^[1-9][0-9]*$' -or
        $proofBinding.digest -cnotmatch '^sha256:[a-f0-9]{64}$' -or
        $proofBinding.runAttempt -cnotmatch '^[1-9][0-9]*$') { throw 'schema-v4 runner proof artifact binding is malformed' }


    return [pscustomobject]@{
        Scope = $scope
        RunId = $runId
        TestedSha = $testedSha
        TestedTree = $testedTree
        RequiresValidation = $requiresValidation
        RequiresTests = $requiresTests
    }
}

function Get-CertificateFailoverArtifact {
    param([Parameter(Mandatory)] $Certificate, [Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Artifacts)
    $binding = $Certificate.runnerFailoverProof
    $matches = @($Artifacts | Where-Object { [string]$_.id -ceq [string]$binding.artifactId })
    if ($matches.Count -ne 1) { throw 'Bound runner proof artifact is missing or duplicated' }
    $artifact = $matches[0]
    if ($artifact.expired -ne $false -or [string]$artifact.digest -cne [string]$binding.digest -or
        [string]$artifact.workflow_run.id -cne [string]$Certificate.runId -or
        [string]$artifact.name -cne "runner-failover-proof-$($Certificate.testedSha)-$($binding.runAttempt)") {
        throw 'Bound runner proof artifact was replaced, expired or mismatched'
    }
    return $artifact
}

function Assert-CertificateFailoverEvidence {
    param([Parameter(Mandatory)] $Certificate, [Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Artifacts,
        [Parameter(Mandatory)] [string] $ProofDirectory)
    $proofFiles = @(Get-ChildItem -LiteralPath $ProofDirectory -Recurse -File -Filter proof.json)
    if ($proofFiles.Count -ne 1) { throw 'Runner proof artifact has missing or duplicate proof documents' }
    $proof = Get-Content -LiteralPath $proofFiles[0].FullName -Raw | ConvertFrom-Json
    Assert-FailoverPublishedProof $proof $Certificate $Artifacts
}

function Select-BestCiEvidence {
    param([Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Evidence)

    $eligible = @($Evidence | Where-Object {
        $_.CertificateTreeMatches -and $_.TreeMatches -and
        (-not $_.RequiresValidation -or ($_.HasAnalysis -and $_.HasCoverage -and $_.HasLedger))
    })
    if ($eligible.Count -eq 0) { return $null }
    return @($eligible | Sort-Object `
        @{ Expression = { [int] $_.Scope }; Descending = $true },
        @{ Expression = { [DateTimeOffset] $_.CreatedAt }; Descending = $true },
        @{ Expression = { [long] $_.RunId }; Descending = $true } |
        Select-Object -First 1)[0]
}

function Get-DeltaReuseDecision {
    <#
        Pure: the landed commit's validation plan from the selector's verdict on Δ and the shards
        the pull request's run executed. Mode is Reuse (nothing to re-run), Partial (re-run Rerun,
        import Import from the pull request run) or None (run the full matrix).
    #>
    param(
        [Parameter(Mandatory)] [bool] $SelectionEscalated,
        [Parameter(Mandatory)] [bool] $SelectionRequiresValidation,
        [Parameter(Mandatory)] [AllowEmptyCollection()] [string[]] $DeltaShards,
        [Parameter(Mandatory)] [AllowEmptyCollection()] [string[]] $PullRequestShards
    )

    $pullRequest = [System.Collections.Generic.SortedSet[string]]::new([StringComparer]::Ordinal)
    foreach ($shard in $PullRequestShards) { if ($shard) { [void] $pullRequest.Add([string] $shard) } }

    if ($SelectionEscalated) {
        return [pscustomobject]@{ Mode = [CiDeltaReuseMode]::None; Rerun = @(); Import = @()
            Why = 'the change since the validated tree needs the full matrix' }
    }
    if (-not $SelectionRequiresValidation) {
        return [pscustomobject]@{ Mode = [CiDeltaReuseMode]::Reuse; Rerun = @(); Import = @($pullRequest)
            Why = 'the change since the validated tree is non-runtime' }
    }

    $delta = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($shard in $DeltaShards) { if ($shard) { [void] $delta.Add([string] $shard) } }
    # An empty selection for a runtime delta is a selector anomaly, never permission to skip.
    if ($delta.Count -eq 0) {
        return [pscustomobject]@{ Mode = [CiDeltaReuseMode]::None; Rerun = @(); Import = @()
            Why = 'the selector returned no shards for a runtime change' }
    }

    # We have evidence for the PR, not for every intervening master commit. Rerun ALL
    # delta-affected shards, including ones the PR never ran; do not assume master passed.
    $rerun = @($delta | Sort-Object -CaseSensitive)
    $import = @($pullRequest | Where-Object { -not $delta.Contains($_) })
    return [pscustomobject]@{ Mode = [CiDeltaReuseMode]::Partial; Rerun = $rerun; Import = $import
        Why = "the change since the validated tree requires $($rerun.Count) shard(s); importing $($import.Count) unaffected PR shard(s)" }
}

function Resolve-ValidatedTree {
    <#
        Rebuilds the tree a pull-request run validated from its merge commit's two parents, and
        returns it only if it is byte-identical to the tree GitHub reports for that commit.

        The tested merge commit itself is usually unreachable once the pull request merges (its
        refs/pull/N/merge ref moves or is removed), so it cannot be relied on to be fetchable. Its
        parents - the base-branch commit and the pull request head - remain reachable. A
        conflicting rebuild, or any tree difference, returns $null: delta reuse then fails closed.
    #>
    param(
        [Parameter(Mandatory)] [string] $BaseSha,
        [Parameter(Mandatory)] [string] $HeadSha,
        [Parameter(Mandatory)] [string] $ExpectedTree
    )

    $output = @(& git merge-tree --write-tree --no-messages $BaseSha $HeadSha 2>$null)
    if ($LASTEXITCODE -ne 0 -or $output.Count -eq 0) { return $null }
    $tree = ([string] $output[0]).Trim()
    if ($tree -cne $ExpectedTree) { return $null }
    return $tree
}

function Invoke-DeltaPlan {
    <#
        Everything delta reuse decides from Git alone: rebuild the validated tree from the tested
        merge commit's parents, select over what the checked-out landed commit adds to it, and
        rerun every delta-affected shard and import unaffected shards from the pull request run.
        Returns a failure string, or the plan.
    #>
    param(
        [Parameter(Mandatory)] [string] $BaseSha,
        [Parameter(Mandatory)] [string] $HeadSha,
        [Parameter(Mandatory)] [string] $ExpectedTree,
        [Parameter(Mandatory)] [AllowEmptyCollection()] [string[]] $PullRequestShards,
        [Parameter(Mandatory)] [string] $Map,
        [Parameter(Mandatory)] [string] $Manifest,
        [Parameter(Mandatory)] [string] $Selector
    )

    $tree = Resolve-ValidatedTree -BaseSha $BaseSha -HeadSha $HeadSha -ExpectedTree $ExpectedTree
    if ($null -eq $tree) { return "the validated tree $ExpectedTree could not be rebuilt exactly from its parents" }

    $expectedShards = @(Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json | ForEach-Object { [string] $_.name })
    $selectionFile = Join-Path ([System.IO.Path]::GetTempPath()) "delta-selection-$PID-$([guid]::NewGuid().ToString('N')).json"
    try {
        & $Selector -MapFile $Map -DeltaFromTree $tree -ShardManifestFile $Manifest `
            -ExpectedShards $expectedShards -OutFile $selectionFile | Out-Host
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $selectionFile)) { return 'the delta selector failed' }
        $selection = Get-Content -LiteralPath $selectionFile -Raw | ConvertFrom-Json
    }
    finally { Remove-Item -LiteralPath $selectionFile -ErrorAction SilentlyContinue }

    $decision = Get-DeltaReuseDecision -SelectionEscalated ([bool] $selection.escalate) `
        -SelectionRequiresValidation ([bool] $selection.requiresValidation) `
        -DeltaShards @($selection.shards) -PullRequestShards $PullRequestShards
    return [pscustomobject]@{ Decision = $decision; Tree = $tree; Selection = $selection }
}

function Get-UnexpiredArtifactNames {
    <# Keep the API metadata boundary testable: only positively nonexpired, named artifacts
       can satisfy an import. Missing or malformed metadata is never proof of availability. #>
    param([Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Artifacts)
    foreach ($artifact in $Artifacts) {
        if ($null -ne $artifact -and $artifact.PSObject.Properties['name'] -and
            $artifact.name -is [string] -and $artifact.PSObject.Properties['expired'] -and
            $artifact.expired -is [bool] -and -not $artifact.expired) {
            $artifact.name
        }
    }
}

function Get-MissingImportArtifacts {
    <#
        Pure: which per-shard artifacts a partial re-run would import but the pull request run does
        not have. Every consumer imports by exact name (Import-PullRequestShardArtifacts.ps1), and a
        missing one fails that consumer - so a partial plan that relies on it must be declined up front
        and the landed commit validated in full instead.
    #>
    param(
        [Parameter(Mandatory)] [AllowEmptyCollection()] [string[]] $ArtifactNames,
        [Parameter(Mandatory)] [string] $TestedSha,
        [Parameter(Mandatory)] [AllowEmptyCollection()] [string[]] $Shards
    )
    $present = [System.Collections.Generic.HashSet[string]]::new([string[]] $ArtifactNames, [StringComparer]::Ordinal)
    $missing = [System.Collections.Generic.List[string]]::new()
    foreach ($shard in $Shards) {
        $slug = $shard -replace '[\\/:*?"<>|\s-]+', '_'
        foreach ($prefix in @('coverage', 'test-results')) {
            $name = "$prefix-$TestedSha-$slug"
            if (-not $present.Contains($name)) { [void] $missing.Add($name) }
        }
    }
    return $missing.ToArray()
}

function Get-OptionalArray {
    <# A property that may be absent (older selector output) read as an array, under StrictMode. #>
    param($Object, [string] $Name)
    if ($null -eq $Object) { return }
    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property -or $null -eq $property.Value) { return }
    return @($property.Value)
}

function Get-ShardFromJobName {
    <# 'Tests (net10.0) - Unit - 01 Activation' -> 'Unit - 01 Activation'; anything else -> $null. #>
    param([string] $JobName)
    if (-not $JobName.StartsWith('Tests (', [StringComparison]::Ordinal)) { return $null }
    $separator = $JobName.IndexOf(') - ', [StringComparison]::Ordinal)
    if ($separator -lt 0) { return $null }
    return $JobName.Substring($separator + 4)
}

function Get-MasterTestState {
    <#
        Pure: which earlier commits of the branch hold code no run has tested. $Ancestors: the pushed commit's
        first-parent ancestors, newest first. $GetEvidence returns a commit's finished run that ran every shard
        (FullRun) and the one that passed, whether by its own tests or its pull request's (PassedRun); 0 for none.
        A full run settles every commit before it, even a failed one: the results exist.
    #>
    param(
        [Parameter(Mandatory)] [AllowEmptyCollection()] [string[]] $Ancestors,
        [Parameter(Mandatory)] [scriptblock] $GetEvidence,
        [Parameter(Mandatory)] [scriptblock] $IsCode
    )
    $untested = [System.Collections.Generic.List[string]]::new()
    $last = ''; $lastRun = 0L; $settled = $false
    foreach ($commit in $Ancestors) {
        $evidence = & $GetEvidence $commit
        $settled = $evidence.FullRun -gt 0
        if (-not $settled -and -not (& $IsCode $commit)) { continue }
        $run = if ($settled) { $evidence.FullRun } else { $evidence.PassedRun }
        if ($run -le 0) { $untested.Add($commit); continue }
        if (-not $last) { $last = $commit; $lastRun = $run }
        if ($settled) { break }
    }
    return [pscustomobject]@{ Untested = $untested.ToArray(); Settled = $settled; LastTested = $last; LastTestedRun = $lastRun }
}

function Test-RanEveryShard {
    <#
        Every shard of the commit's own manifest ran its tests to a result, at least once in any attempt of the run.
        The job's conclusion alone does not show that: a job also fails when its setup fails or its runner is lost.
    #>
    param([Parameter(Mandatory)] [AllowEmptyCollection()] [object[]] $Jobs,
        [Parameter(Mandatory)] [AllowEmptyCollection()] [string[]] $Shards)
    $ran = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($job in $Jobs) {
        if (@($job.steps | Where-Object { $_ -and $_.name -ceq 'Run tests (sharded) with coverage' -and
                    $_.conclusion -cin @('success', 'failure') }).Count -eq 0) { continue }
        # A shard whose runner was lost runs again as an alternate attempt, under the same shard name.
        if ($job.name -cmatch '^Alternate attempt \([^)]*\) - (.+)$') {
            [void] $ran.Add($Matches[1])
            continue
        }
        foreach ($shard in @(Get-ExecutedShardsFromJob $job)) { if ($shard) { [void] $ran.Add($shard) } }
    }
    return $Shards.Count -gt 0 -and @($Shards | Where-Object { -not $ran.Contains($_) }).Count -eq 0
}

function Get-ExecutedShardsFromJob {
    <#
        The shards a test job ran to a result. An ordinary job is one shard, named by the job, and counts when
        the job concluded success or failure. A packed job (repository variable TEST_IMPACT_REPACK=on;
        ShardPacking.ps1) is named 'Pack NN of MM (K slices)' and runs several shard slices; each reports in a
        step 'Packed slice N: <shard>' whose conclusion is that slice's own, so a slice counts when its step
        concluded success or failure, whatever became of the job. A packed job with no such step ran nothing.
    #>
    param([Parameter(Mandatory)] $Job)
    $name = Get-ShardFromJobName ([string] $Job.name)
    if (-not $name) { return @() }
    if ($name -cnotmatch '^Pack \d+ of \d+ \(\d+ slices\)$') {
        if ([string] $Job.conclusion -in @('success', 'failure')) { return @($name) }
        return @()
    }
    $steps = if ($Job.PSObject.Properties['steps']) { @($Job.steps) } else { @() }
    return @($steps | Where-Object { $_ -and [string] $_.conclusion -in @('success', 'failure') } | ForEach-Object {
        $slice = [regex]::Match([string] $_.name, '^Packed slice \d+: (?<shard>.+)$')
        if ($slice.Success) { $slice.Groups['shard'].Value }
    })
}

function Write-ReuseDecision {
    param(
        [Parameter(Mandatory)] [CiValidationReuseScope] $DecisionScope,
        [long] $RunId = 0,
        [long] $PrNumber = 0,
        [string] $TestedSha = '',
        [bool] $RequiresValidation = $true,
        [string] $Summary = '',
        [Nullable[CiDeltaReuseMode]] $DeltaMode = $null,
        [string[]] $PartialShards = @(),
        [long] $ImportRunId = 0,
        [string] $ImportSha = '',
        [string[]] $ImportShards = @(),
        [switch] $FullMatrix,
        [switch] $Deferred
    )

    # Empty imports must not authorize the workflow's coverage-artifact download. Keep this
    # output invariant here so partial reruns and whole-result reuse cannot emit stale metadata.
    # Recheck at output emission, after artifact inspection. Never throw into the
    # workflow's full-validation fallback when a queued push has become superseded.
    $blocked = $false
    if ($EventName -ceq 'push' -and -not $Deferred) {
        $tipState = Get-PushTipState
        if ($tipState -ne [CiPushTipState]::Current) {
            $blocked = $true
            $DecisionScope = [CiValidationReuseScope]::None
            $RunId = 0; $TestedSha = ''; $DeltaMode = $null
            $PartialShards = @(); $ImportShards = @()
            $Summary = "Push validation blocked ($tipState): this commit is not the verified current branch tip. No dependent validation or evidence promotion is authorized."
        }
    }
    if ($ImportShards.Count -eq 0) {
        $ImportRunId = 0
        $ImportSha = ''
    }

    $reuse = $DecisionScope -ne [CiValidationReuseScope]::None
    $reuseQuality = $DecisionScope -eq [CiValidationReuseScope]::Complete
    if ($FullMatrix -and ($reuse -or $Deferred -or $DeltaMode)) {
        throw 'A push that must run every test cannot reuse, defer or select.'
    }
    if ($Deferred -and ($reuse -or $ImportRunId -gt 0)) {
        throw 'Deferred validation cannot reuse or import evidence.'
    }
    $lines = @(
        "run_id=$(if ($RunId -gt 0) { $RunId } else { '' })",
        "pr_number=$(if ($PrNumber -gt 0) { $PrNumber } else { '' })",
        "tested_sha=$TestedSha",
        "reuse_scope=$($DecisionScope.ToString())",
        "reuse=$($reuse.ToString().ToLowerInvariant())",
        "reuse_quality=$($reuseQuality.ToString().ToLowerInvariant())",
        "reused_requires_validation=$($RequiresValidation.ToString().ToLowerInvariant())",
        "deferred=$($Deferred.IsPresent.ToString().ToLowerInvariant())",
        "blocked=$($blocked.ToString().ToLowerInvariant())",
        "full_matrix=$(($FullMatrix -and -not $blocked).ToString().ToLowerInvariant())",
        "execute_validation=$(((-not $reuse -and -not $Deferred -and -not $blocked)).ToString().ToLowerInvariant())",
        "execute_quality=$(((-not $reuseQuality -and -not $Deferred -and -not $blocked)).ToString().ToLowerInvariant())",
        "delta_mode=$DeltaMode",
        "partial_shards=$(ConvertTo-Json -InputObject @($PartialShards) -Compress)",
        "import_run_id=$(if ($ImportRunId -gt 0) { $ImportRunId } else { '' })",
        "import_sha=$ImportSha",
        "import_shards=$(ConvertTo-Json -InputObject @($ImportShards) -Compress)"
    )
    $lines | Out-File -LiteralPath $GitHubOutput -Append -Encoding utf8
    if ($Summary -and $env:GITHUB_STEP_SUMMARY) {
        $Summary | Out-File -LiteralPath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
    }
}

if ($SelfTest) {
    $failures = [System.Collections.Generic.List[string]]::new()
    function Assert-True { param([bool] $Condition, [string] $Message)
        if (-not $Condition) { [void] $failures.Add($Message) }
    }
    function Assert-Rejected { param([scriptblock] $Action, [string] $Message)
        $rejected = $false
        try { & $Action | Out-Null } catch { $rejected = $true }
        Assert-True $rejected $Message
    }

    $sha = '0123456789abcdef0123456789abcdef01234567'
    $tree = '89abcdef0123456789abcdef0123456789abcdef'
    $partialJson = [pscustomobject]@{
        schemaVersion = 4; scope = 'Validation'; runId = 10; testedSha = $sha
        testedTree = $tree; event = 'pull_request'; requiresValidation = $true; requiresTests = $true
        gateConclusion = 'success'
        runnerFailoverProof = [pscustomobject]@{ artifactId = '100'; digest = 'sha256:' + ('a' * 64); runAttempt = '1' }
    }
    $partial = ConvertTo-CertificateEvidence $partialJson 10
    Assert-True ($partial.Scope -eq [CiValidationReuseScope]::Validation) `
        'validation evidence did not retain its typed scope'

    $completeJson = $partialJson.PSObject.Copy()
    $completeJson.scope = 'Complete'
    $complete = ConvertTo-CertificateEvidence $completeJson 10
    Assert-True ($complete.Scope -eq [CiValidationReuseScope]::Complete) `
        'complete evidence did not retain its typed scope'

    foreach ($legacySchema in @(1, 2, 3)) {
        $legacyJson = $partialJson.PSObject.Copy(); $legacyJson.schemaVersion = $legacySchema
        Assert-Rejected { ConvertTo-CertificateEvidence $legacyJson 10 } `
            "legacy schema-$legacySchema certificate without current runner evidence was reusable"
    }
    $noWorkJson = $partialJson.PSObject.Copy(); $noWorkJson.requiresValidation = $false; $noWorkJson.requiresTests = $false
    $noWork = ConvertTo-CertificateEvidence $noWorkJson 10
    Assert-True (-not $noWork.RequiresValidation) 'explicit no-work certificate lost its policy'
    $missingProof = $partialJson.PSObject.Copy(); $missingProof.PSObject.Properties.Remove('runnerFailoverProof')
    Assert-Rejected { ConvertTo-CertificateEvidence $missingProof 10 } 'missing runner proof binding was accepted'
    foreach ($bindingField in @('artifactId', 'digest', 'runAttempt')) {
        $malformedProof = $partialJson | ConvertTo-Json -Depth 20 | ConvertFrom-Json
        $malformedProof.runnerFailoverProof.$bindingField = 'wrong'
        Assert-Rejected { ConvertTo-CertificateEvidence $malformedProof 10 } "malformed runner proof $bindingField was accepted"
    }
    $proofArtifact = [pscustomobject]@{
        id = 100; digest = $partialJson.runnerFailoverProof.digest; expired = $false
        name = "runner-failover-proof-$sha-1"; workflow_run = [pscustomobject]@{ id = 10 }
    }
    Assert-True ($null -ne (Get-CertificateFailoverArtifact $partialJson @($proofArtifact))) 'exact proof artifact was rejected'
    Assert-Rejected { Get-CertificateFailoverArtifact $partialJson @() } 'missing proof artifact was accepted'
    Assert-Rejected { Get-CertificateFailoverArtifact $partialJson @($proofArtifact, $proofArtifact) } 'duplicate proof artifact was accepted'
    foreach ($field in @('id', 'digest', 'expired', 'name', 'workflow_run')) {
        $changedArtifact = $proofArtifact | ConvertTo-Json -Depth 20 | ConvertFrom-Json
        switch ($field) {
            id { $changedArtifact.id = 101 }
            digest { $changedArtifact.digest = 'sha256:' + ('c' * 64) }
            expired { $changedArtifact.expired = $true }
            name { $changedArtifact.name = 'runner-failover-proof-wrongsha-2' }
            workflow_run { $changedArtifact.workflow_run.id = 11 }
        }
        Assert-Rejected { Get-CertificateFailoverArtifact $partialJson @($changedArtifact) } "proof artifact $field mismatch was accepted"
    }
    $noWorkProof = [pscustomobject]@{
        schemaVersion = 1; complete = $true; errors = @(); testedSha = $sha; runId = '10'; runAttempt = '1'
        requiresValidation = $false; requiresTests = $false
        sourceArtifactId = ''; sourceArtifactDigest = ''; coveragePolicyHash = 'b' * 64
        requiredShards = @(); shards = @()
    }
    Assert-FailoverPublishedProof $noWorkProof $noWorkJson @($proofArtifact)
    $auxiliaryJson = $partialJson.PSObject.Copy(); $auxiliaryJson.requiresTests = $false
    $auxiliary = ConvertTo-CertificateEvidence $auxiliaryJson 10
    Assert-True ($auxiliary.RequiresValidation -and -not $auxiliary.RequiresTests) 'auxiliary-only certificate lost its policy'
    $auxiliaryProof = $noWorkProof | ConvertTo-Json -Depth 20 | ConvertFrom-Json
    $auxiliaryProof.requiresValidation = $true
    Assert-FailoverPublishedProof $auxiliaryProof $auxiliaryJson @($proofArtifact)
    Assert-Rejected { Assert-FailoverPublishedProof $noWorkProof $auxiliaryJson @($proofArtifact) } 'auxiliary certificate accepted omitted validation policy'
    $inconsistentPolicy = $noWorkJson.PSObject.Copy(); $inconsistentPolicy.requiresTests = $true
    Assert-Rejected { ConvertTo-CertificateEvidence $inconsistentPolicy 10 } 'test policy omitted required validation'
    Assert-Rejected { Assert-FailoverPublishedProof $noWorkProof $partialJson @($proofArtifact) } 'runtime policy accepted an empty shard proof'
    $mislabelledNoWork = $noWorkProof | ConvertTo-Json -Depth 20 | ConvertFrom-Json
    $mislabelledNoWork.requiredShards = @([pscustomobject]@{ name = 'Core' })
    Assert-Rejected { Assert-FailoverPublishedProof $mislabelledNoWork $noWorkJson @($proofArtifact) } 'no-work policy hid a required shard'
    foreach ($flag in @('requiresValidation', 'requiresTests')) {
        $runtimeNoWork = $noWorkProof | ConvertTo-Json -Depth 20 | ConvertFrom-Json
        $runtimeNoWork.$flag = $true
        Assert-Rejected { Assert-FailoverPublishedProof $runtimeNoWork $noWorkJson @($proofArtifact) } "no-work certificate accepted runtime proof $flag"
        $missingPolicy = $noWorkProof | ConvertTo-Json -Depth 20 | ConvertFrom-Json
        $missingPolicy.PSObject.Properties.Remove($flag)
        Assert-Rejected { Assert-FailoverPublishedProof $missingPolicy $noWorkJson @($proofArtifact) } "proof accepted missing policy $flag"
        $malformedPolicy = $noWorkProof | ConvertTo-Json -Depth 20 | ConvertFrom-Json
        $malformedPolicy.$flag = 'false'
        Assert-Rejected { Assert-FailoverPublishedProof $malformedPolicy $noWorkJson @($proofArtifact) } "proof accepted malformed policy $flag"
    }
    $sourcedNoWork = $noWorkProof | ConvertTo-Json -Depth 20 | ConvertFrom-Json
    $sourcedNoWork.sourceArtifactId = '200'; $sourcedNoWork.sourceArtifactDigest = 'sha256:' + ('d' * 64)
    Assert-Rejected { Assert-FailoverPublishedProof $sourcedNoWork $noWorkJson @($proofArtifact) } 'no-work proof accepted nonempty runtime source binding'
    $proofDirectory = Join-Path ([IO.Path]::GetTempPath()) ('ci-reuse-proof-' + [guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($proofDirectory) | Out-Null
    $proofFile = Join-Path $proofDirectory 'proof.json'
    try {
        Assert-Rejected { Assert-CertificateFailoverEvidence $noWorkJson @($proofArtifact) $proofDirectory } 'missing proof document was accepted'
        $noWorkProof | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $proofFile
        Assert-CertificateFailoverEvidence $noWorkJson @($proofArtifact) $proofDirectory
        $noWorkProof.complete = $false
        $noWorkProof | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $proofFile
        Assert-Rejected { Assert-CertificateFailoverEvidence $noWorkJson @($proofArtifact) $proofDirectory } 'incomplete proof was reusable'
    } finally {
        if (Test-Path -LiteralPath $proofFile) { Remove-Item -LiteralPath $proofFile }
        Remove-Item -LiteralPath $proofDirectory
    }

    $badBoolean = $partialJson.PSObject.Copy(); $badBoolean.requiresValidation = 'true'
    Assert-Rejected { ConvertTo-CertificateEvidence $badBoolean 10 } `
        'a string requiresValidation value was accepted'
    $badTestsBoolean = $partialJson.PSObject.Copy(); $badTestsBoolean.requiresTests = 'true'
    Assert-Rejected { ConvertTo-CertificateEvidence $badTestsBoolean 10 } 'a string requiresTests value was accepted'
    $badScope = $partialJson.PSObject.Copy(); $badScope.scope = 'AlmostComplete'
    Assert-Rejected { ConvertTo-CertificateEvidence $badScope 10 } `
        'an unknown certificate scope was accepted'
    foreach ($invalidScope in @('999', '-1', '1', '2', 'validation', ' Validation ', 1, 2)) {
        $numericScope = $partialJson.PSObject.Copy(); $numericScope.scope = $invalidScope
        Assert-Rejected { ConvertTo-CertificateEvidence $numericScope 10 } `
            "a non-canonical certificate scope was accepted: '$invalidScope' ($($invalidScope.GetType().Name))"
    }
    Assert-Rejected { ConvertTo-CertificateEvidence $partialJson 99 } `
        'a certificate bound to another run was accepted'
    $stringRunId = $partialJson.PSObject.Copy(); $stringRunId.runId = '10'
    Assert-Rejected { ConvertTo-CertificateEvidence $stringRunId 10 } `
        'a schema-v4 certificate with a string runId was accepted'

    $partialCandidate = [pscustomobject]@{
        Scope = [CiValidationReuseScope]::Validation; RunId = 10; CreatedAt = '2026-01-01T00:00:00Z'
        CertificateTreeMatches = $true; TreeMatches = $true; RequiresValidation = $true; HasAnalysis = $true
        HasCoverage = $true; HasLedger = $true
    }
    $completeCandidate = $partialCandidate.PSObject.Copy()
    $completeCandidate.Scope = [CiValidationReuseScope]::Complete
    $completeCandidate.RunId = 9
    $completeCandidate.CreatedAt = '2025-12-31T00:00:00Z'
    $best = Select-BestCiEvidence @($partialCandidate, $completeCandidate)
    Assert-True ($best.Scope -eq [CiValidationReuseScope]::Complete) `
        'newer partial evidence displaced exact-tree complete evidence'

    $missingCoverage = $partialCandidate.PSObject.Copy(); $missingCoverage.HasCoverage = $false
    Assert-True ($null -eq (Select-BestCiEvidence @($missingCoverage))) `
        'runtime evidence without coverage was reusable'
    $missingLedger = $partialCandidate.PSObject.Copy(); $missingLedger.HasLedger = $false
    Assert-True ($null -eq (Select-BestCiEvidence @($missingLedger))) `
        'runtime evidence without an outcome ledger was reusable'
    $wrongTree = $partialCandidate.PSObject.Copy(); $wrongTree.TreeMatches = $false
    Assert-True ($null -eq (Select-BestCiEvidence @($wrongTree))) `
        'tree-mismatched evidence was reusable'
    $nonRuntime = $partialCandidate.PSObject.Copy()
    $nonRuntime.RequiresValidation = $false
    $nonRuntime.HasAnalysis = $false; $nonRuntime.HasCoverage = $false; $nonRuntime.HasLedger = $false
    Assert-True ($null -ne (Select-BestCiEvidence @($nonRuntime))) `
        'non-runtime evidence incorrectly required test artifacts'

    # ---- Delta reuse decisions. ----------------------------------------------------------------
    $pr = @('Integration D', 'Integration E-G', 'Unit - 10 RL')
    $d = Get-DeltaReuseDecision -SelectionEscalated $true -SelectionRequiresValidation $true -DeltaShards @() -PullRequestShards $pr
    Assert-True ($d.Mode -eq [CiDeltaReuseMode]::None) 'a delta that needs the full matrix was reused'
    $d = Get-DeltaReuseDecision -SelectionEscalated $false -SelectionRequiresValidation $false -DeltaShards @() -PullRequestShards $pr
    Assert-True ($d.Mode -eq [CiDeltaReuseMode]::Reuse -and @($d.Rerun).Count -eq 0) 'a non-runtime delta was not reused outright'
    $d = Get-DeltaReuseDecision -SelectionEscalated $false -SelectionRequiresValidation $true `
        -DeltaShards @('Unit - 02 Data', 'ModelFamily - Audio') -PullRequestShards $pr
    Assert-True ($d.Mode -eq [CiDeltaReuseMode]::Partial -and (@($d.Rerun) -join ',') -ceq 'ModelFamily - Audio,Unit - 02 Data') 'delta-only shards were skipped without evidence'
    Assert-True (((@($d.Import) | Sort-Object) -join ',') -eq ((@($pr) | Sort-Object) -join ',')) `
        'a full delta reuse did not account for every pull-request shard'
    $d = Get-DeltaReuseDecision -SelectionEscalated $false -SelectionRequiresValidation $true `
        -DeltaShards @('Integration D', 'Unit - 02 Data') -PullRequestShards $pr
    Assert-True ($d.Mode -eq [CiDeltaReuseMode]::Partial) 'an overlapping delta did not produce a partial re-run'
    Assert-True ((@($d.Rerun) -join ',') -ceq 'Integration D,Unit - 02 Data') 'a partial re-run omitted a delta-affected shard'
    Assert-True ((@($d.Import) -join ',') -ceq 'Integration E-G,Unit - 10 RL') `
        'a partial re-run did not import exactly the pull request''s other shards'
    Assert-True (@($d.Rerun) -contains 'Unit - 02 Data') `
        'a shard only the base branch reaches was skipped without evidence'
    $d = Get-DeltaReuseDecision -SelectionEscalated $false -SelectionRequiresValidation $true -DeltaShards @() -PullRequestShards $pr
    Assert-True ($d.Mode -eq [CiDeltaReuseMode]::None) 'an empty selection for a runtime delta was treated as permission to skip'
    $d = Get-DeltaReuseDecision -SelectionEscalated $false -SelectionRequiresValidation $true `
        -DeltaShards @('integration d') -PullRequestShards $pr
    Assert-True ($d.Mode -eq [CiDeltaReuseMode]::Partial -and $d.Import.Count -eq $pr.Count) 'shard names were matched ignoring case'

    Assert-True ((Get-ShardFromJobName 'Tests (net10.0) - Unit - 01 Activation/Attention') -ceq 'Unit - 01 Activation/Attention') `
        'a test job name did not yield its shard'
    Assert-True ($null -eq (Get-ShardFromJobName 'Build')) 'a non-test job was read as a shard'
    Assert-True ($null -eq (Get-ShardFromJobName 'Tests')) 'a malformed test job name was read as a shard'

    # The shards a run executed, from its jobs: one per ordinary job, one per reported slice of a packed job.
    $job = { param($Name, $Conclusion, $Steps) [pscustomobject]@{ name = $Name; conclusion = $Conclusion; steps = @($Steps) } }
    $step = { param($Name, $Conclusion) [pscustomobject]@{ name = $Name; conclusion = $Conclusion } }
    Assert-True ((@(Get-ExecutedShardsFromJob (& $job 'Tests (net10.0) - Integration D' 'failure' @())) -join '|') -ceq 'Integration D') `
        'a failed ordinary shard job was not counted as executed'
    Assert-True (@(Get-ExecutedShardsFromJob (& $job 'Tests (net10.0) - Integration D' 'cancelled' @())).Count -eq 0) `
        'a cancelled ordinary shard job was counted as executed'
    Assert-True (@(Get-ExecutedShardsFromJob (& $job 'Build' 'success' @())).Count -eq 0) 'a non-test job was counted as a shard'
    $packed = & $job 'Tests (net10.0) - Pack 02 of 07 (4 slices)' 'cancelled' @(
        (& $step 'Run tests (sharded) with coverage' 'failure'),
        (& $step 'Packed slice 1: Unit - 02 Data' 'success'),
        (& $step 'Packed slice 2: Integration E-G' 'failure'),
        (& $step 'Packed slice 3: ModelFamily - Audio' 'cancelled'),
        (& $step 'Packed slice 4: Unit - 01 Activation/Attention' 'skipped'),
        (& $step 'Upload coverage + test results (packed slice 1)' 'success'))
    Assert-True ((@(Get-ExecutedShardsFromJob $packed) -join '|') -ceq 'Unit - 02 Data|Integration E-G') `
        'a packed job was not read as the slices that ran to a result'
    Assert-True (@(Get-ExecutedShardsFromJob (& $job 'Tests (net10.0) - Pack 02 of 07 (4 slices)' 'success' @())).Count -eq 0) `
        'a packed job that reported no slice was counted as a shard'
    Assert-True (@(Get-ExecutedShardsFromJob ([pscustomobject]@{ name = 'Tests (net10.0) - Pack 01 of 01 (2 slices)'; conclusion = 'success' })).Count -eq 0) `
        'a packed job without a step list was counted as a shard'

    # Which earlier commits of the branch still need tests.
    $state = {
        param([string[]] $Commits, [hashtable] $Full = @{}, [hashtable] $Passed = @{}, [string[]] $Docs = @())
        Get-MasterTestState -Ancestors $Commits -IsCode { param($c) $c -cnotin $Docs } `
            -GetEvidence { param($c) [pscustomobject]@{ FullRun = [long] $Full[$c]; PassedRun = [long] $Passed[$c] } }
    }
    # The commit being pushed is not in the list: whatever it is, documentation or code that could reuse its pull
    # request's results, an earlier untested code commit decides alone.
    $s = & $state @('code', 'base') @{ base = 7 }
    Assert-True (($s.Untested -join ',') -ceq 'code' -and $s.LastTested -ceq 'base' -and $s.LastTestedRun -eq 7) `
        'a push after a code commit whose run was cancelled was allowed to skip or reuse tests'
    $s = & $state @('docs', 'code', 'base') @{ base = 7 } @{ docs = 9 } @('docs')
    Assert-True (($s.Untested -join ',') -ceq 'code') 'a green documentation run hid the untested code commit before it'
    $s = & $state @('code2', 'code1', 'base') @{ base = 7 } @{ code2 = 9 }
    Assert-True (($s.Untested -join ',') -ceq 'code1') 'a code commit that reused its own results hid an untested one before it'
    $s = & $state @('docs', 'code', 'base') @{ base = 7 } @{ code = 8 } @('docs')
    Assert-True ($s.Untested.Count -eq 0 -and $s.Settled -and $s.LastTested -ceq 'code' -and $s.LastTestedRun -eq 8) `
        'a tested code commit still forced a full run, or was not named as the last tested one'
    $s = & $state @('docs', 'code', 'older') @{ docs = 9 } @{} @('docs')
    Assert-True ($s.Untested.Count -eq 0 -and $s.LastTested -ceq 'docs') 'a full run did not settle the commits before it'
    $s = & $state @('docs') @{} @{ docs = 9 } @('docs')
    Assert-True (-not $s.Settled) 'a history without any full run was accepted as tested'
    $testStep = { param($Conclusion) & $step 'Run tests (sharded) with coverage' $Conclusion }
    $ranJobs = @(
        (& $job 'Tests (net10.0) - A' 'failure' @(& $testStep 'failure')),
        (& $job 'Tests (net10.0) - B' 'cancelled' @(& $testStep 'cancelled')))
    foreach ($unrun in @((& $testStep 'skipped'), (& $testStep $null), (& $step 'Restore dependencies' 'failure'))) {
        Assert-True (-not (Test-RanEveryShard @(& $job 'Tests (net10.0) - A' 'failure' @($unrun)) @('A'))) `
            'a shard that failed before its tests ran was counted as run'
    }
    Assert-True (Test-RanEveryShard $ranJobs @('A')) 'a failed shard was not counted as run'
    Assert-True (-not (Test-RanEveryShard $ranJobs @('A', 'B'))) 'a cancelled shard was counted as run'
    $alternate = & $job 'Alternate attempt (net10.0) - B' 'success' @(& $testStep 'success')
    Assert-True (Test-RanEveryShard (@($ranJobs) + $alternate) @('A', 'B')) 'the alternate attempt of a lost shard was not counted'
    Assert-True (-not (Test-RanEveryShard $ranJobs @())) 'an unreadable manifest was accepted as a full run'

    # A partial re-run imports both artifacts of every imported shard by exact name.
    $tested = '0123456789abcdef0123456789abcdef01234567'
    $names = @("coverage-$tested-Integration_E_G", "test-results-$tested-Integration_E_G",
        "coverage-$tested-ModelFamily_Generated_Layers_F")
    $missing = @(Get-MissingImportArtifacts -ArtifactNames $names -TestedSha $tested `
        -Shards @('Integration E-G', 'ModelFamily - Generated Layers F'))
    Assert-True (($missing -join ',') -ceq "test-results-$tested-ModelFamily_Generated_Layers_F") `
        'a missing per-shard import artifact was not reported'
    Assert-True (@(Get-MissingImportArtifacts -ArtifactNames $names -TestedSha $tested -Shards @('Integration E-G')).Count -eq 0) `
        'a shard with both artifacts was reported missing'
    Assert-True (@(Get-MissingImportArtifacts -ArtifactNames @() -TestedSha $tested -Shards @()).Count -eq 0) `
        'an empty import list reported missing artifacts'

    # Selector output read under StrictMode must tolerate an absent property.
    Assert-True (@(Get-OptionalArray ([pscustomobject]@{ escalate = $true }) 'routes').Count -eq 0) `
        'an absent routes property was not read as empty'
    Assert-True ((@(Get-OptionalArray ([pscustomobject]@{ routes = @('a', 'b') }) 'routes') -join ',') -ceq 'a,b') `
        'a present routes property was not read back'

    $GitHubOutput = Join-Path ([IO.Path]::GetTempPath()) "ci-deferred-output-$([guid]::NewGuid().ToString('N')).txt"
    try {
        Write-ReuseDecision -DecisionScope None -Deferred
        $deferredOutput = Get-Content -LiteralPath $GitHubOutput -Raw | ConvertFrom-StringData
        foreach ($key in 'reuse', 'reuse_quality', 'execute_validation', 'execute_quality') {
            Assert-True ($deferredOutput[$key] -ceq 'false') "deferred output incorrectly authorizes $key"
        }
        Assert-True ($deferredOutput.deferred -ceq 'true' -and $deferredOutput.reuse_scope -ceq 'None') 'deferred output is not explicitly incomplete'
        Assert-Rejected { Write-ReuseDecision -DecisionScope Complete -Deferred } 'deferral accepted a passing reuse scope'
        Assert-Rejected { Write-ReuseDecision -DecisionScope Complete -FullMatrix } 'a push that must run every test reused results'
        Assert-Rejected { Write-ReuseDecision -DecisionScope None -DeltaMode Partial -FullMatrix } 'a push that must run every test selected some'
        $EventName = 'push'; $CommitSha = $sha; $Repository = 'fixture/repo'; $ExpectedBaseBranch = 'master'
        function Invoke-GhJson {
            param([string[]] $Arguments)
            if ($script:tipFixture -eq 'api-failure') { throw 'simulated API failure' }
            return [pscustomobject]@{ object = @{ sha = $script:tipFixture } }
        }
        foreach ($scope in [Enum]::GetValues[CiValidationReuseScope]()) {
            foreach ($tip in @($sha, $tree, 'invalid-sha', 'api-failure')) {
                $script:tipFixture = $tip
                Write-ReuseDecision -DecisionScope $scope -RunId 10 -TestedSha $sha `
                    -ImportRunId 10 -ImportSha $sha -ImportShards @('Alpha') -PartialShards @('Beta')
                $values = @{}
                foreach ($line in Get-Content -LiteralPath $GitHubOutput) {
                    $pair = $line -split '=', 2
                    $values[$pair[0]] = $pair[1]
                }
                if ($tip -ceq $sha) {
                    Assert-True ($values.blocked -ceq 'false') 'current push tip was blocked'
                } else {
                    Assert-True ($values.blocked -ceq 'true' -and $values.execute_validation -ceq 'false' -and
                        $values.execute_quality -ceq 'false' -and $values.reuse -ceq 'false' -and
                        $values.import_run_id -ceq '' -and $values.run_id -ceq '' -and
                        $values.partial_shards -ceq '[]') 'superseded/unverifiable push authorized dependent work'
                }
            }
        }
        $EventName = ''
    }
    finally {
        if (Test-Path -LiteralPath $GitHubOutput) { Remove-Item -LiteralPath $GitHubOutput -Force }
    }

    if ($failures.Count -gt 0) {
        Write-Host 'Resolve-CiValidationReuse self-test FAILED:'
        foreach ($failure in $failures) { Write-Host "  - $failure" }
        exit 1
    }
    Write-Host 'Resolve-CiValidationReuse self-test passed.'
    exit 0
}

if ($PlanDelta) {
    if ([string]::IsNullOrWhiteSpace($MapFile) -or [string]::IsNullOrWhiteSpace($ShardManifestFile)) {
        throw 'PlanDelta requires a nonempty MapFile and ShardManifestFile.'
    }
    $shards = @()
    if (-not [string]::IsNullOrWhiteSpace($PullRequestShardsJson)) {
        $shards = @($PullRequestShardsJson | ConvertFrom-Json | ForEach-Object { [string] $_ } | Where-Object { $_ })
    }
    $plan = Invoke-DeltaPlan -BaseSha $TestedBaseSha -HeadSha $TestedHeadSha -ExpectedTree $TestedTree `
        -PullRequestShards $shards -Map $MapFile -Manifest $ShardManifestFile -Selector $SelectorPath
    $result = if ($plan -is [string]) {
        [pscustomobject]@{ mode = 'None'; why = $plan; reason = ''; rerun = @(); import = @(); tree = ''; routes = @() }
    }
    else {
        [pscustomobject]@{
            mode = $plan.Decision.Mode.ToString(); why = $plan.Decision.Why
            rerun = @($plan.Decision.Rerun); import = @($plan.Decision.Import)
            tree = $plan.Tree; routes = @(Get-OptionalArray $plan.Selection 'routes')
            reason = if ($plan.Selection.PSObject.Properties['reason']) { [string] $plan.Selection.reason } else { '' }
        }
    }
    $result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $OutFile -Encoding utf8
    Write-Host "delta plan: $($result.mode) - $($result.why)"
    exit 0
}

if ($CommitSha -cnotmatch '^[0-9a-f]{40}$') { throw 'CommitSha must be a lowercase 40-character Git SHA' }
if (Test-Path -LiteralPath $GitHubOutput) {
    # GitHub owns this file and may already contain defaults from a previous step. Appending is the
    # workflow protocol; refusing to overwrite applies to our artifacts, not GITHUB_OUTPUT.
    Write-Verbose "appending reuse decision to $GitHubOutput"
}

if ($EventName -cne 'push') {
    Write-ReuseDecision -DecisionScope None -Summary "Event '$EventName' requires current-run validation."
    exit 0
}

function Invoke-GhJson {
    param([Parameter(Mandatory)] [string[]] $Arguments)
    $json = @(& gh @Arguments 2>$null)
    if ($LASTEXITCODE -ne 0) { throw "gh failed: gh $($Arguments -join ' ')" }
    return (($json -join "`n") | ConvertFrom-Json)
}

function Download-RunArtifact {
    param([long] $RunId, [string] $Name, [string] $Directory)
    if (Test-Path -LiteralPath $Directory) {
        throw "refusing to overwrite existing artifact directory '$Directory'"
    }
    & gh run download $RunId --repo $Repository --name $Name --dir $Directory *> $null
    return $LASTEXITCODE -eq 0
}

# ---------------------------------------------------------------- untested commits
function Get-CommitEvidence([string] $Commit) {
    $runs = @((Invoke-GhJson @('api', '--method', 'GET', "repos/$Repository/actions/workflows/sonarcloud.yml/runs",
                '-f', "head_sha=$Commit", '-f', 'status=completed', '-f', 'per_page=100')).workflow_runs |
        Where-Object { $_.event -cin @('push', 'schedule', 'workflow_dispatch') -and $_.conclusion -cin @('success', 'failure') })
    $shards = @(& git show "${Commit}:.github/test-shards.yml" 2>$null | & yq '.shard[].name' 2>$null)
    $full = 0L; $passed = 0L
    foreach ($run in $runs) {
        if ($run.conclusion -ceq 'success' -and $run.event -ceq 'push') { $passed = [long] $run.id }
        $pages = @(Invoke-GhJson @('api', '--paginate', '--slurp', "repos/$Repository/actions/runs/$($run.id)/jobs?filter=all&per_page=100"))
        $jobs = @($pages | ForEach-Object { $_.jobs })
        # Inside each shard a push runs only the test classes its own change reaches, unless it had to run them all.
        if ($run.event -ceq 'push' -and @($jobs | Where-Object { $_.name -ceq 'Resolve certified PR validation' } |
                    ForEach-Object { $_.steps } | Where-Object { $_.name -ceq 'Run every test' -and $_.conclusion -ceq 'success' }).Count -eq 0) { continue }
        if (Test-RanEveryShard $jobs $shards) { $full = [long] $run.id; break }
    }
    return [pscustomobject]@{ FullRun = $full; PassedRun = $passed }
}

function Test-CodeCommit([string] $Commit) {
    $file = Join-Path ([IO.Path]::GetTempPath()) "commit-class-$([guid]::NewGuid().ToString('N')).json"
    try {
        & $SelectorPath -ClassifyOnly -BaseSha "$Commit^" -HeadSha $Commit -OutFile $file | Out-Host
        return [bool] (Get-Content -LiteralPath $file -Raw | ConvertFrom-Json).requiresValidation
    }
    finally { Remove-Item -LiteralPath $file -ErrorAction SilentlyContinue }
}

# Anything unreadable counts as untested: the cost is a full run, never a skipped one.
$untestedReason = ''
try {
    $ancestors = @(& git rev-list --first-parent --max-count=50 "$CommitSha^" 2>$null)
    if ($LASTEXITCODE -ne 0) { throw 'the branch history is not available' }
    $testState = Get-MasterTestState -Ancestors $ancestors -GetEvidence { param($c) Get-CommitEvidence $c } -IsCode { param($c) Test-CodeCommit $c }
    if ($testState.Untested.Count -gt 0) {
        $untestedReason = "no finished run has tested the code of $(@($testState.Untested | ForEach-Object { $_.Substring(0, 10) }) -join ', ')"
    }
    elseif (-not $testState.Settled) { $untestedReason = "none of the last $($ancestors.Count) commits has a run of every test" }
    if ($testState.LastTested) {
        "last_tested_sha=$($testState.LastTested)", "last_tested_run_id=$($testState.LastTestedRun)" |
            Out-File -LiteralPath $GitHubOutput -Append -Encoding utf8
    }
}
catch { $untestedReason = "the test state of the earlier commits is unknown ($($_.Exception.Message))" }
if ($untestedReason) {
    Write-Host "Running every test: $untestedReason."
    Write-ReuseDecision -DecisionScope None -FullMatrix -Summary "Running every test, reusing nothing: $untestedReason. This push replaces the runs of those commits, so it tests their code."
    exit 0
}

$pulls = @(Invoke-GhJson @('api', '-H', 'Accept: application/vnd.github+json',
    "repos/$Repository/commits/$CommitSha/pulls"))
$mergedPulls = @($pulls | Where-Object {
    $_.merged_at -and $_.base -and [string] $_.base.ref -ceq $ExpectedBaseBranch
} | Sort-Object @{ Expression = { [DateTimeOffset] $_.merged_at }; Descending = $true })
if ($mergedPulls.Count -eq 0) {
    Write-ReuseDecision -DecisionScope None -Summary 'No merged PR for this target branch is associated with the push; current-run validation is required.'
    exit 0
}
$exactMerge = @($mergedPulls | Where-Object { [string] $_.merge_commit_sha -ceq $CommitSha } | Select-Object -First 1)
$pull = if ($exactMerge.Count -gt 0) { $exactMerge[0] } else { $mergedPulls[0] }
$prNumber = [long] $pull.number
$headSha = [string] $pull.head.sha
if ($prNumber -lt 1 -or $headSha -cnotmatch '^[0-9a-f]{40}$') {
    throw 'associated PR metadata is incomplete'
}
$masterTree = [string] (& gh api "repos/$Repository/git/commits/$CommitSha" --jq '.tree.sha' 2>$null)
if ($LASTEXITCODE -ne 0 -or $masterTree -cnotmatch '^[0-9a-f]{40}$') {
    throw 'could not resolve the landed Git tree'
}

$deadline = [DateTimeOffset]::UtcNow.AddMinutes($WaitMinutes)
do {
    $prRuns = Invoke-GhJson @('api', '--method', 'GET',
        "repos/$Repository/actions/workflows/sonarcloud.yml/runs",
        '-f', 'event=pull_request', '-f', "head_sha=$headSha", '-f', 'per_page=20')
    $mergeRuns = Invoke-GhJson @('api', '--method', 'GET',
        "repos/$Repository/actions/workflows/sonarcloud.yml/runs",
        '-f', 'event=merge_group', '-f', 'per_page=20')
    $runs = @($mergeRuns.workflow_runs) + @($prRuns.workflow_runs)
    $evidence = [System.Collections.Generic.List[object]]::new()

    foreach ($run in $runs) {
        $runId = [long] $run.id
        $createdAt = [DateTimeOffset] $run.created_at
        # A normal full-matrix run produces more than 100 artifacts. Reading only the first page
        # makes reuse depend on API ordering and can hide either the certificate or coverage.
        $artifactPages = @(Invoke-GhJson @('api', '--paginate', '--slurp',
            "repos/$Repository/actions/runs/$runId/artifacts?per_page=100"))
        $artifacts = @($artifactPages | ForEach-Object { $_.artifacts } |
            Where-Object { -not [bool] $_.expired })
        $certificateArtifacts = @($artifacts | Where-Object {
            ([string] $_.name).StartsWith('ci-expensive-validation-certificate-', [StringComparison]::Ordinal) -or
            ([string] $_.name).StartsWith('ci-validation-certificate-', [StringComparison]::Ordinal)
        } | Sort-Object @{ Expression = {
            if (([string] $_.name).StartsWith('ci-validation-certificate-', [StringComparison]::Ordinal)) { 1 } else { 0 }
        }; Descending = $true })
        if ($certificateArtifacts.Count -eq 0) { continue }

        foreach ($artifact in $certificateArtifacts) {
            $artifactName = [string] $artifact.name
            $artifactDirectory = Join-Path $env:RUNNER_TEMP "validation-certificate-$runId-$([guid]::NewGuid().ToString('N'))"
            if (-not (Download-RunArtifact $runId $artifactName $artifactDirectory)) { continue }
            $certificateFile = @(Get-ChildItem -LiteralPath $artifactDirectory -Filter validation-certificate.json -File -Recurse | Select-Object -First 1)
            if ($certificateFile.Count -eq 0) { continue }
            try {
                $certificate = Get-Content -LiteralPath $certificateFile[0].FullName -Raw | ConvertFrom-Json
                $parsed = ConvertTo-CertificateEvidence $certificate $runId
                $proofArtifact = Get-CertificateFailoverArtifact $certificate $artifacts
                $proofDirectory = Join-Path $env:RUNNER_TEMP "runner-proof-$runId-$([guid]::NewGuid().ToString('N'))"
                & "$PSScriptRoot/Receive-RequiredArtifact.ps1" -Repository $Repository -ArtifactId $proofArtifact.id `
                    -ExpectedDigest $certificate.runnerFailoverProof.digest -Destination $proofDirectory -RunId $runId -JobIndex 0
                if ($LASTEXITCODE -ne 0) { throw 'Runner proof failed immutable archive verification' }
                Assert-CertificateFailoverEvidence $certificate $artifacts $proofDirectory
            }
            catch {
                Write-Host "::warning::rejecting malformed validation certificate from run ${runId}: $($_.Exception.Message)"
                continue
            }
            $expectedArtifactPrefix = if ($parsed.Scope -eq [CiValidationReuseScope]::Complete) {
                'ci-validation-certificate-'
            } else { 'ci-expensive-validation-certificate-' }
            if (-not $artifactName.StartsWith($expectedArtifactPrefix, [StringComparison]::Ordinal)) {
                Write-Host "::warning::certificate scope and artifact name disagree in run $runId"
                continue
            }

            $testedTree = [string] (& gh api "repos/$Repository/git/commits/$($parsed.TestedSha)" --jq '.tree.sha' 2>$null)
            if ($LASTEXITCODE -ne 0 -or $testedTree -cnotmatch '^[0-9a-f]{40}$') { continue }
            # Certificate consistency is independent of whether the base moved after validation.
            # A forged/inconsistent certificate must never become an eligible delta candidate.
            $certificateTreeMatches = -not $parsed.TestedTree -or $parsed.TestedTree -ceq $testedTree
            $treeMatches = $testedTree -ceq $masterTree

            $analysisArtifacts = @($artifacts | Where-Object {
                ([string] $_.name).StartsWith('ci-test-analysis-', [StringComparison]::Ordinal)
            } | Sort-Object created_at -Descending)
            $coverageCount = @($artifacts | Where-Object {
                ([string] $_.name).StartsWith('coverage-', [StringComparison]::Ordinal)
            }).Count
            $ledgerCount = @($artifacts | Where-Object {
                ([string] $_.name).StartsWith('test-outcome-ledger-', [StringComparison]::Ordinal)
            }).Count
            $hasAnalysis = $false
            if ($analysisArtifacts.Count -gt 0) {
                $analysisDirectory = Join-Path $env:RUNNER_TEMP "ci-test-analysis-$runId-$([guid]::NewGuid().ToString('N'))"
                if (Download-RunArtifact $runId ([string] $analysisArtifacts[0].name) $analysisDirectory) {
                    $analysisFile = @(Get-ChildItem -LiteralPath $analysisDirectory -Filter ci-test-analysis.json -File -Recurse | Select-Object -First 1)
                    if ($analysisFile.Count -gt 0) {
                        try {
                            $analysis = Get-Content -LiteralPath $analysisFile[0].FullName -Raw | ConvertFrom-Json
                            $hasAnalysis = $analysis.source -and [string] $analysis.source.commitSha -ceq $parsed.TestedSha
                        }
                        catch { $hasAnalysis = $false }
                    }
                }
            }

            [void] $evidence.Add([pscustomobject]@{
                Scope = $parsed.Scope
                RunId = $runId
                PrNumber = $prNumber
                CreatedAt = $createdAt
                TestedSha = $parsed.TestedSha
                TestedTree = $testedTree
                ArtifactNames = @(Get-UnexpiredArtifactNames -Artifacts $artifacts)
                Event = [string] $run.event
                HeadSha = [string] $run.head_sha
                TreeMatches = $treeMatches
                CertificateTreeMatches = $certificateTreeMatches
                RequiresValidation = $parsed.RequiresValidation
                HasAnalysis = $hasAnalysis
                HasCoverage = $coverageCount -gt 0
                HasLedger = $ledgerCount -gt 0
            })
        }
    }

    $best = Select-BestCiEvidence @($evidence)
    if ($null -ne $best) {
        $summary = "Reusing $($best.Scope) evidence from PR #$prNumber run $($best.RunId); its tested tree exactly matches the landed tree."
        Write-ReuseDecision -DecisionScope $best.Scope -RunId $best.RunId -PrNumber $prNumber `
            -TestedSha $best.TestedSha -RequiresValidation $best.RequiresValidation -Summary $summary
        exit 0
    }

    # Only an exact associated merge can be resumed automatically. Unrelated merge-queue
    # runs or a direct push merely associated with an older PR must not park this commit.
    $inFlight = $exactMerge.Count -eq 1 -and @($prRuns.workflow_runs | Where-Object {
        [string] $_.event -ceq 'pull_request' -and [string] $_.head_sha -ceq $headSha -and
        [string] $_.status -cne 'completed'
    }).Count -gt 0
    if (-not $inFlight -or [DateTimeOffset]::UtcNow -ge $deadline) { break }
    Write-Host "PR #$prNumber validation is still in flight; waiting for reusable evidence."
    Start-Sleep -Seconds 60
} while ($true)

if ($inFlight) {
    Write-ReuseDecision -DecisionScope None -PrNumber $prNumber -Deferred `
        -Summary "Validation deferred: PR #$prNumber is still running. No duplicate matrix was scheduled. Resume deferred CI will retry after it completes; this run is NOT passing."
    exit 0
}

# ---------------------------------------------------------------- delta reuse
# No exact-tree evidence. The pull request was validated on a base branch that has since moved on;
# decide from the certified map whether that movement can have changed any result it certified.

function Get-DeltaPlan {
    param([Parameter(Mandatory)] $Candidate)

    $commit = Invoke-GhJson @('api', "repos/$Repository/git/commits/$($Candidate.TestedSha)")
    $parents = @($commit.parents | ForEach-Object { [string] $_.sha })
    if ($parents.Count -ne 2) { return "the validated commit is not a two-parent pull-request merge" }
    if ($parents[1] -cne $Candidate.HeadSha) { return "the validated commit's second parent is not the pull request head" }

    foreach ($sha in $parents) {
        & git cat-file -e "$sha^{commit}" 2>$null
        if ($LASTEXITCODE -eq 0) { continue }
        & git fetch --quiet --no-tags origin $sha 2>$null
        if ($sha -ceq $parents[1]) { & git fetch --quiet --no-tags origin "refs/pull/$prNumber/head" 2>$null }
        & git cat-file -e "$sha^{commit}" 2>$null
        if ($LASTEXITCODE -ne 0) { return "commit $sha is not available to rebuild the validated tree" }
    }
    $pullRequestShards = @()
    if ($Candidate.RequiresValidation) {
        $jobPages = @(Invoke-GhJson @('api', '--paginate', '--slurp',
            "repos/$Repository/actions/runs/$($Candidate.RunId)/jobs?per_page=100"))
        $pullRequestShards = @($jobPages | ForEach-Object { $_.jobs } |
            ForEach-Object { Get-ExecutedShardsFromJob $_ } |
            Where-Object { $_ } | Sort-Object -Unique)
        # A runtime certificate with no executed shard is not evidence of anything to reuse.
        if ($pullRequestShards.Count -eq 0) { return 'the validated run executed no test shards' }
    }

    return Invoke-DeltaPlan -BaseSha $parents[0] -HeadSha $parents[1] -ExpectedTree $Candidate.TestedTree `
        -PullRequestShards $pullRequestShards -Map $MapFile -Manifest $ShardManifestFile -Selector $SelectorPath
}

$deltaCandidates = @($evidence | Where-Object {
    $_.CertificateTreeMatches -and $_.Event -ceq 'pull_request' -and -not $_.TreeMatches -and
    (-not $_.RequiresValidation -or ($_.HasAnalysis -and $_.HasCoverage -and $_.HasLedger))
} | Sort-Object @{ Expression = { [DateTimeOffset] $_.CreatedAt }; Descending = $true },
                @{ Expression = { [long] $_.RunId }; Descending = $true })

if ($deltaCandidates.Count -gt 0 -and $MapFile -and $ShardManifestFile -and
    (Test-Path -LiteralPath $MapFile) -and (Test-Path -LiteralPath $ShardManifestFile)) {
    # The newest validated state is the closest to what landed, so it leaves the smallest delta.
    $candidate = $deltaCandidates[0]
    $plan = $null
    try { $plan = Get-DeltaPlan -Candidate $candidate }
    catch { $plan = "delta planning failed: $($_.Exception.Message)" }

    if ($plan -is [string]) {
        Write-Host "::notice::delta reuse unavailable for PR #$prNumber run $($candidate.RunId): $plan"
    }
    else {
        $decision = $plan.Decision
        Write-Host "delta from PR #$prNumber run $($candidate.RunId) (tree $($plan.Tree)): $($decision.Mode) - $($decision.Why)"
        foreach ($route in @(Get-OptionalArray $plan.Selection 'routes')) { Write-Host "  delta route: $route" }
        foreach ($reason in @(Get-OptionalArray $plan.Selection 'reasons')) { Write-Host "  delta reason: $reason" }

        if ($decision.Mode -eq [CiDeltaReuseMode]::Reuse) {
            # Never Complete: CodeQL and Sonar analysed a different tree.
            $summary = "Reusing Validation evidence from PR #$prNumber run $($candidate.RunId) across the base branch's later commits: $($decision.Why)."
            Write-ReuseDecision -DecisionScope Validation -RunId $candidate.RunId -PrNumber $prNumber `
                -TestedSha $candidate.TestedSha -RequiresValidation $candidate.RequiresValidation `
                -DeltaMode ([CiDeltaReuseMode]::Reuse) -ImportShards @($decision.Import) -Summary $summary
            exit 0
        }
        $missingImports = @()
        if ($decision.Mode -eq [CiDeltaReuseMode]::Partial) {
            $missingImports = @(Get-MissingImportArtifacts -ArtifactNames @($candidate.ArtifactNames) `
                -TestedSha $candidate.TestedSha -Shards @($decision.Import))
        }
        if ($decision.Mode -eq [CiDeltaReuseMode]::Partial -and $missingImports.Count -gt 0) {
            # Every consumer imports these by exact name and fails on a missing one, so relying on
            # them would turn a reuse decision into a red landed commit. Validate in full instead.
            Write-Host "::notice::delta reuse declined: PR #$prNumber run $($candidate.RunId) lacks $($missingImports.Count) artifact(s) a partial re-run would import: $($missingImports -join ', ')"
        }
        elseif ($decision.Mode -eq [CiDeltaReuseMode]::Partial) {
            $summary = "Re-running $($decision.Rerun.Count) shard(s) and importing $($decision.Import.Count) from PR #$prNumber run $($candidate.RunId): $($decision.Why).`n`nRe-run: $($decision.Rerun -join ', ')"
            Write-ReuseDecision -DecisionScope None -PrNumber $prNumber -DeltaMode ([CiDeltaReuseMode]::Partial) `
                -PartialShards @($decision.Rerun) -ImportRunId $candidate.RunId `
                -ImportSha $candidate.TestedSha -ImportShards @($decision.Import) -Summary $summary
            exit 0
        }
        if ($decision.Mode -eq [CiDeltaReuseMode]::None) {
            Write-Host "::notice::delta reuse declined: $($decision.Why)"
        }
    }
}

Write-ReuseDecision -DecisionScope None -PrNumber $prNumber `
    -Summary "No exact-tree validation evidence is reusable for PR #$prNumber; current-run validation is required."
exit 0
