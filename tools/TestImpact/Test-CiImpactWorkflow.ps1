<#
.SYNOPSIS
    Verifies the two CI time-saving contracts at the workflow wiring boundary.

.DESCRIPTION
    Script-level selector tests cannot prove that a GitHub Actions job actually consumes the
    selector output, and the exact-tree resolver cannot save work if a newly added job forgets to
    honor its decision. This test deliberately inspects the workflow graph as checked in.

    It fails closed when:
      * an expensive job can start without the certified-validation decision;
      * shadow mode can silently replace a reduced matrix with the full matrix;
      * the map lifecycle does not distinguish an unaudited candidate from a certified map; or
      * a no-checkout dispatch job relies on an ambient git repository.
#>
[CmdletBinding()]
param(
    [string] $ValidationWorkflow = '.github/workflows/sonarcloud.yml',
    [string] $MapWorkflow = '.github/workflows/test-impact-map.yml',
    [string] $CodeQlWorkflow = '.github/workflows/codeql.yml',
    [string] $Selector = 'tools/TestImpact/Select-Shards.ps1',
    [string] $CertifiedMapResolver = 'tools/TestImpact/Resolve-CertifiedShardMap.ps1',
    [string] $RequiredArtifactReceiver = 'tools/TestImpact/Receive-RequiredArtifact.ps1',
    [string] $ValidationReuseResolver = 'tools/TestImpact/Resolve-CiValidationReuse.ps1',
    [string] $ValidationCertificateWriter = 'tools/TestImpact/New-CiValidationCertificate.ps1',
    [string] $MapCertificateWriter = 'tools/TestImpact/New-ShardMapCertificate.ps1',
    [string] $CiGatePolicy = 'tools/TestImpact/Assert-CiGate.ps1',
    [string] $ShardManifest = '.github/test-shards.yml'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$failures = [System.Collections.Generic.List[string]]::new()

function Assert-Contract {
    param([bool] $Condition, [string] $Message)
    if (-not $Condition) { [void] $failures.Add($Message) }
}

function Get-JobBlock {
    param([string] $WorkflowText, [string] $Job)

    $escaped = [Regex]::Escape($Job)
    $match = [Regex]::Match(
        $WorkflowText,
        "(?ms)^  ${escaped}:\s*\r?\n(?<body>.*?)(?=^  [A-Za-z0-9_-]+:\s*\r?\n|\z)")
    if (-not $match.Success) {
        [void] $failures.Add("workflow job '$Job' is absent")
        return ''
    }
    return $match.Value
}

function Get-StepBlock {
    param([string] $JobBlock, [string] $Step)

    $escaped = [Regex]::Escape($Step)
    return [Regex]::Match(
        $JobBlock,
        "(?ms)^      - name: ${escaped}\s*\r?\n.*?(?=^      - [A-Za-z0-9_-]+:|\z)").Value
}

function Get-JobHeader {
    param([string] $JobBlock)

    $steps = [Regex]::Match($JobBlock, '(?m)^    steps:(?:[ \t]+[&*][A-Za-z0-9_-]+)?[ \t]*\r?$')
    if (-not $steps.Success) { return '' }
    return $JobBlock.Substring(0, $steps.Index)
}

function Test-CheckoutCredentialsDisabled {
    param([string] $Step)

    # This contract deliberately accepts the workflow's block-mapping form only.
    # Limit inputs to the one active `with` mapping and its direct children:
    # comments, another step property, and nested block-scalar text are not inputs.
    $withHeaders = [regex]::Matches($Step, '(?m)^        with:[^\r\n]*\r?$')
    if ($withHeaders.Count -ne 1) { return $false }
    $withBlock = [regex]::Match($Step,
        '(?ms)^        with:[ \t]*(?:#[^\r\n]*)?\r?\n(?<inputs>.*?)(?=^ {0,8}\S|\z)')
    if (-not $withBlock.Success) { return $false }
    $credentials = [regex]::Matches($withBlock.Groups['inputs'].Value,
        '(?m)^          ["'']?persist-credentials["'']?:[ \t]*(?<value>[^\r\n]*)\r?$')
    return $credentials.Count -eq 1 -and
        $credentials[0].Groups['value'].Value -cmatch '^false[ \t]*(?:#.*)?$'
}

function Test-JobDependency {
    param([string] $JobHeader, [string] $Dependency)

    $match = [Regex]::Match($JobHeader, '(?m)^    needs:[ \t]*(?<inline>[^\r\n]*)[ \t]*\r?$')
    if (-not $match.Success) { return $false }
    $inline = $match.Groups['inline'].Value.Trim()
    if ($inline.StartsWith('[', [StringComparison]::Ordinal) -and
        $inline.EndsWith(']', [StringComparison]::Ordinal)) {
        $values = @($inline.Substring(1, $inline.Length - 2).Split(',') |
            ForEach-Object { $_.Trim().Trim("'`"") })
        return $values -ccontains $Dependency
    }
    if ($inline) { return $inline.Trim("'`"") -ceq $Dependency }

    $list = [Regex]::Match($JobHeader, '(?ms)^    needs:[ \t]*\r?\n(?<items>(?:(?: {4,6}- [^\r\n]+\r?\n)|(?:[ \t]*\r?\n))+)')
    if (-not $list.Success) { return $false }
    $values = @([Regex]::Matches($list.Groups['items'].Value, '(?m)^ {4,6}-[ \t]*(?<value>[^\r\n]+?)[ \t]*\r?$') |
        ForEach-Object { $_.Groups['value'].Value.Trim().Trim("'`"") })
    return $values -ccontains $Dependency
}

function Get-ContinuedShellCommand {
    param([string] $Text, [string] $CommandPattern)

    $lines = [Regex]::Split($Text, '\r?\n')
    $commands = [System.Collections.Generic.List[string]]::new()
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -notmatch $CommandPattern) { continue }
        $parts = [System.Collections.Generic.List[string]]::new()
        do {
            $line = $lines[$i]
            [void] $parts.Add($line.Trim())
            $continued = $line.TrimEnd().EndsWith('\', [StringComparison]::Ordinal)
            if ($continued) { $i++ }
        } while ($continued -and $i -lt $lines.Count)
        [void] $commands.Add($parts -join ' ')
    }
    return @($commands)
}

function Test-MapSelectorPullRequestScope {
    param([string] $Step)

    # Parse individual PowerShell invocations rather than searching the whole step:
    # the classifier's argument, a comment, or a different variable proves nothing
    # about the map-backed command that actually emits the selected shard matrix.
    $lines = [regex]::Split($Step, '\r?\n')
    $mapCommands = [System.Collections.Generic.List[System.Management.Automation.Language.CommandAst]]::new()
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -notmatch '^\s*&\s+\./tools/TestImpact/Select-Shards\.ps1\b') { continue }
        $parts = [System.Collections.Generic.List[string]]::new()
        do {
            $line = $lines[$i]
            [void] $parts.Add($line)
            $continued = $line.TrimEnd().EndsWith('`', [StringComparison]::Ordinal)
            if ($continued) { $i++ }
        } while ($continued -and $i -lt $lines.Count)
        $tokens = $null; $parseErrors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseInput(
            ($parts -join "`n"), [ref] $tokens, [ref] $parseErrors)
        if ($parseErrors.Count -gt 0) { return $false }
        foreach ($command in $ast.FindAll({ param($node)
            $node -is [System.Management.Automation.Language.CommandAst]
        }, $true)) {
            if ($command.GetCommandName() -cne './tools/TestImpact/Select-Shards.ps1') { continue }
            if (@($command.CommandElements | Where-Object {
                $_ -is [System.Management.Automation.Language.CommandParameterAst] -and $_.ParameterName -ceq 'MapFile'
            }).Count -gt 0) { [void] $mapCommands.Add($command) }
        }
    }
    if ($mapCommands.Count -ne 1) { return $false }
    $elements = $mapCommands[0].CommandElements
    $arguments = @{}
    for ($i = 1; $i -lt $elements.Count; $i++) {
        $element = $elements[$i]
        if ($element -isnot [System.Management.Automation.Language.CommandParameterAst] -or
            $element.ParameterName -cnotin @('MapFile', 'PullRequestHeadSha')) { continue }
        if ($arguments.ContainsKey($element.ParameterName)) { return $false }
        $value = $element.Argument
        if ($null -eq $value -and $i + 1 -lt $elements.Count) { $value = $elements[$i + 1] }
        $arguments[$element.ParameterName] = $value
    }
    return $arguments.ContainsKey('MapFile') -and $arguments.ContainsKey('PullRequestHeadSha') -and
        $arguments.MapFile -is [System.Management.Automation.Language.StringConstantExpressionAst] -and
        $arguments.MapFile.Value -ceq 'map/shard-map.json' -and
        $arguments.PullRequestHeadSha -is [System.Management.Automation.Language.VariableExpressionAst] -and
        $arguments.PullRequestHeadSha.VariablePath.UserPath -ceq 'changeHeadSha'
}

$validation = Get-Content -LiteralPath $ValidationWorkflow -Raw
$map = Get-Content -LiteralPath $MapWorkflow -Raw
$codeql = Get-Content -LiteralPath $CodeQlWorkflow -Raw
$selectorText = Get-Content -LiteralPath $Selector -Raw
$certifiedMapResolverText = Get-Content -LiteralPath $CertifiedMapResolver -Raw
$requiredArtifactReceiverText = Get-Content -LiteralPath $RequiredArtifactReceiver -Raw
$validationReuseResolverText = Get-Content -LiteralPath $ValidationReuseResolver -Raw
$validationCertificateWriterText = Get-Content -LiteralPath $ValidationCertificateWriter -Raw
$mapCertificateText = Get-Content -LiteralPath $MapCertificateWriter -Raw
$ciGatePolicyText = Get-Content -LiteralPath $CiGatePolicy -Raw

# Every job in this list consumes meaningful runner time. Dependency-based incidental skipping is
# not enough: each job must explicitly consume both independent typed decisions -- whether exact
# PR validation is reusable, and whether this change can affect runtime/model/test behavior.
$validationJobs = @(
    'build',
    'build-compat',
    'test-net10-sharded',
    'test-net471',
    'test-regression-analysis',
    'size-check',
    'ci-test-analysis',
    'paper-fidelity-plan',
    'paper-fidelity',
    'model-done'
)
$qualityJobs = @('sonarcloud')
$expensiveJobs = @($validationJobs) + @($qualityJobs)

foreach ($job in $expensiveJobs) {
    $block = Get-JobBlock -WorkflowText $validation -Job $job
    if (-not $block) { continue }
    $header = Get-JobHeader -JobBlock $block
    Assert-Contract ([bool] $header) `
        "expensive job '$job' has no job-level header before its steps"
    Assert-Contract (Test-JobDependency -JobHeader $header -Dependency 'validation-source') `
        "expensive job '$job' does not explicitly depend on validation-source"
    Assert-Contract (Test-JobDependency -JobHeader $header -Dependency 'select-shards') `
        "expensive job '$job' does not explicitly depend on select-shards"
    $jobIf = [Regex]::Match($header, '(?m)^    if:\s*(?<value>[^\r\n]+)\s*$')
    Assert-Contract $jobIf.Success `
        "expensive job '$job' has no job-level execution condition"
    $executionOutput = if ($qualityJobs -ccontains $job) { 'execute_quality' } else { 'execute_validation' }
    Assert-Contract ($jobIf.Success -and $jobIf.Groups['value'].Value.Contains(
        "fromJSON(needs.validation-source.outputs.$executionOutput)")) `
        "expensive job '$job' does not consume the typed $executionOutput decision"
    if ($validationJobs -ccontains $job) {
        Assert-Contract ($jobIf.Success -and
            $jobIf.Groups['value'].Value.Contains('fromJSON(needs.select-shards.outputs.requires_validation')) `
            "expensive job '$job' does not consume the typed requires_validation decision"
    }
}

# CodeQL runs after merge, never on a pull request (owner decision, 2026-11-14): the traced analysis held
# every non-draft pull request for 80-95 minutes whatever it changed. Both analyses live in their own
# workflow, so nothing in the validation workflow may run CodeQL or wait for it.
Assert-Contract (-not [Regex]::IsMatch($validation, '(?m)^  codeql(-traced)?:\s*\r?$')) `
    'the validation workflow still defines a CodeQL job, so pull requests wait for it again'
Assert-Contract (-not $validation.Contains('github/codeql-action/')) `
    'the validation workflow still runs a CodeQL action'
Assert-Contract (-not [Regex]::IsMatch($validation, '(?m)^      - codeql(-traced)?\s*\r?$') -and
    -not $validation.Contains('needs.codeql')) `
    'a validation job still waits for a CodeQL job that no longer exists in that workflow'

# The trigger policy is checked on the parsed workflow, so a quoted key ('pull_request':) or a flow mapping
# cannot slip a pull-request trigger past a spelling-sensitive match.
$codeqlJson = $codeql | & yq -o=json -I=0 '.' '-'
Assert-Contract ($LASTEXITCODE -eq 0) 'the CodeQL workflow is not valid YAML'
$codeqlOn = ($codeqlJson | ConvertFrom-Json -AsHashtable)['on']
Assert-Contract ($codeqlOn -is [System.Collections.IDictionary]) 'the CodeQL workflow has no trigger mapping'
$codeqlEvents = @($codeqlOn.Keys | ForEach-Object { [string] $_ })
foreach ($forbiddenTrigger in 'pull_request', 'pull_request_target', 'merge_group') {
    Assert-Contract ($codeqlEvents -cnotcontains $forbiddenTrigger) "CodeQL runs on $forbiddenTrigger again"
}
foreach ($requiredTrigger in 'push', 'schedule', 'workflow_dispatch') {
    Assert-Contract ($codeqlEvents -ccontains $requiredTrigger) "the CodeQL workflow lost its $requiredTrigger trigger"
}
$codeqlPush = $codeqlOn['push']
$codeqlPushBranches = if ($codeqlPush -is [System.Collections.IDictionary]) { @($codeqlPush['branches']) } else { @() }
Assert-Contract ($codeqlPushBranches -ccontains 'master') 'CodeQL does not run on pushes to master'
# A master scan that has started must finish: the validation workflow's master runs are cancelled by the
# next push, which is why the scan does not live there.
$codeqlConcurrency = [Regex]::Match($codeql, '(?ms)^concurrency:\s*\r?\n(?<body>(?:  [^\r\n]*\r?\n)+)').Groups['body'].Value
Assert-Contract ($codeqlConcurrency.Contains('group: codeql-') -and
    [Regex]::IsMatch($codeqlConcurrency, '(?m)^  cancel-in-progress: false\s*\r?$')) `
    'a newer push can cancel a running CodeQL scan of master'

# The traced analysis runs in its own job. It analyzes only what its build compiles: a project dropped from
# the build step silently disappears from code scanning instead of failing, which is how the Serving API and
# the playground functions went unanalyzed. Every build must also be restored first (--no-restore).
$codeqlJob = Get-JobBlock -WorkflowText $codeql -Job 'codeql'
$tracedJob = Get-JobBlock -WorkflowText $codeql -Job 'codeql-traced'
$codeqlBuild = Get-StepBlock -JobBlock $tracedJob -Step 'Build for CodeQL (net10.0)'
$codeqlRestore = Get-StepBlock -JobBlock $tracedJob -Step 'Restore dependencies'
Assert-Contract ([bool] $codeqlBuild) 'the traced CodeQL job has no build step'
foreach ($codeqlProject in @(
        'src/AiDotNet.csproj -c Release --no-restore -f net10.0',
        'src/AiDotNet.Serving/AiDotNet.Serving.csproj -c Release --no-restore',
        'src/AiDotNet.Playground.Functions/AiDotNet.Playground.Functions.csproj -c Release --no-restore',
        'src/AiDotNet.Playground.Execution/AiDotNet.Playground.Execution.csproj -c Release --no-restore')) {
    Assert-Contract ($codeqlBuild.Contains("dotnet build $codeqlProject")) `
        "CodeQL's traced build does not compile '$codeqlProject'"
    $projectPath = $codeqlProject.Split(' ')[0]
    Assert-Contract ($codeqlRestore.Contains("dotnet restore $projectPath")) `
        "CodeQL builds '$projectPath' with --no-restore but never restores it"
}

# Build-less and traced extraction do not report the same alerts on the same code (380 error-level alerts
# existed only in build-less results, #2136), so each analysis keeps the category it has always uploaded
# under: alert history on master continues, and neither can replace the other's results.
$codeqlFullInit = Get-StepBlock -JobBlock $codeqlJob -Step 'Initialize CodeQL (build-less, whole library)'
$codeqlAnalyze = Get-StepBlock -JobBlock $codeqlJob -Step 'Perform CodeQL Analysis'
Assert-Contract ($codeqlFullInit.Contains('build-mode: none') -and -not $codeqlFullInit.Contains('      if:')) `
    'the build-less CodeQL analysis is not build-less on every event'
Assert-Contract ($codeqlAnalyze.Contains('category: "/language:csharp"')) `
    'the build-less CodeQL result is not uploaded under the standard category'
Assert-Contract (-not $codeqlJob.Contains('build-mode: manual') -and -not $codeqlJob.Contains('dotnet build ')) `
    'the build-less CodeQL job traces a build'
$tracedInit = Get-StepBlock -JobBlock $tracedJob -Step 'Initialize CodeQL (traced build)'
$tracedAnalyze = Get-StepBlock -JobBlock $tracedJob -Step 'Perform CodeQL Analysis'
Assert-Contract ($tracedInit.Contains('build-mode: manual')) 'master/nightly CodeQL lost its traced analysis'
Assert-Contract ($tracedAnalyze.Contains('category: "/language:csharp-traced"')) `
    'the traced CodeQL analysis shares the build-less category'
foreach ($init in $codeqlFullInit, $tracedInit) {
    Assert-Contract ($init.Contains('config-file: ./.github/codeql/codeql-config.yml') -and
        $init.Contains('queries: security-and-quality') -and $init.Contains('languages: csharp')) `
        'a CodeQL analysis no longer uses the shared config, query suite and language'
}

# Every Sonar step parses this value with fromJSON. It must therefore be defined on the Sonar job,
# not on a neighboring job where it is invisible and becomes a null template value at runtime.
$sonarJob = Get-JobBlock -WorkflowText $validation -Job 'sonarcloud'
$sonarHeader = Get-JobHeader -JobBlock $sonarJob
$effectiveValidationEnvironment = 'EFFECTIVE_REQUIRES_VALIDATION: ${{ (needs.validation-source.outputs.reuse == ''true'' && needs.validation-source.outputs.reused_requires_validation) || needs.select-shards.outputs.requires_validation || ''true'' }}'
Assert-Contract ($sonarHeader.Contains($effectiveValidationEnvironment)) `
    'Sonar steps parse EFFECTIVE_REQUIRES_VALIDATION but the Sonar job does not define it'
Assert-Contract (([Regex]::Matches($validation, '(?m)^      EFFECTIVE_REQUIRES_VALIDATION:')).Count -eq 1) `
    'EFFECTIVE_REQUIRES_VALIDATION must be defined exactly once on the Sonar job'
# Sonar's expensive steps gate on SONAR_ANALYZE, which must carry BOTH the runtime requirement above
# (so a non-runtime change never analyses) and the nightly-only event restriction (so no pull request,
# merge group or push waits on an analysis that never finished there).
$sonarAnalyzeEnvironment = 'SONAR_ANALYZE: ${{ (github.event_name == ''schedule'' || github.event_name == ''workflow_dispatch'') && ((needs.validation-source.outputs.reuse == ''true'' && needs.validation-source.outputs.reused_requires_validation) || needs.select-shards.outputs.requires_validation || ''true'') || ''false'' }}'
Assert-Contract ($sonarHeader.Contains($sonarAnalyzeEnvironment)) `
    'SONAR_ANALYZE is missing from the Sonar job or no longer requires both runtime validation and a nightly event'
Assert-Contract (([Regex]::Matches($validation, '(?m)^      SONAR_ANALYZE:')).Count -eq 1) `
    'SONAR_ANALYZE must be defined exactly once on the Sonar job'
Assert-Contract (-not $sonarJob.Contains('fromJSON(env.EFFECTIVE_REQUIRES_VALIDATION')) `
    'a Sonar step gates on EFFECTIVE_REQUIRES_VALIDATION alone and would analyse on pull requests'

foreach ($job in @(
    'test-regression-analysis', 'sonarcloud', 'ci-test-analysis',
    'validation-gate', 'certify-expensive-validation', 'promote-ci-test-analysis',
    'ci-gate', 'certify-validation'
)) {
    $header = Get-JobHeader -JobBlock (Get-JobBlock -WorkflowText $validation -Job $job)
    Assert-Contract ($header.Contains('always()') -and $header.Contains('!cancelled()')) `
        "job '$job' can keep an explicitly canceled run alive"
}

$resolver = Get-JobBlock -WorkflowText $validation -Job 'validation-source'
foreach ($output in 'execute_validation', 'execute_quality') {
    Assert-Contract ($resolver.Contains("steps.resolve.outputs.$output || steps.defaults.outputs.$output")) `
        "validation-source does not publish $output"
    Assert-Contract ($resolver.Contains("echo '$output=true'")) `
        "the resolver lacks a fail-closed $output default"
}
Assert-Contract ($resolver.Contains('steps.resolve.outputs.reuse_scope || steps.defaults.outputs.reuse_scope')) `
    'validation-source does not publish the typed reuse scope'
$policySelfTest = Get-StepBlock -JobBlock (Get-JobBlock -WorkflowText $validation -Job 'select-shards') -Step 'Verify the impact tooling'
Assert-Contract ($policySelfTest -match '(?m)^\s+\./tools/TestImpact/Test-CiPolicyImpact\.ps1\s*\r?$' -and
    $policySelfTest -match '(?m)^\s+if \(\$LASTEXITCODE -ne 0\) \{ throw ''CI execution-impact proof failed'' \}\s*\r?$') `
    'CI execution-impact contracts must execute and block failed policy validation'
$resolveStep = Get-StepBlock -JobBlock $resolver -Step 'Resolve exact-tree PR run'
Assert-Contract ([bool] $resolveStep) `
    'the exact-tree resolver step is absent'
$resolverCheckoutStep = Get-StepBlock -JobBlock $resolver -Step 'Checkout validation reuse policy'
Assert-Contract ([bool] $resolverCheckoutStep) `
    'validation-source invokes a repository script without checking out the tested tree'
Assert-Contract ($resolverCheckoutStep.Contains('uses: actions/checkout@')) `
    'validation-source checkout step does not use actions/checkout'
Assert-Contract (Test-CheckoutCredentialsDisabled -Step $resolverCheckoutStep) `
    'validation-source persists checkout credentials although it only reads Git history'
Assert-Contract ([bool] $resolverCheckoutStep -and [bool] $resolveStep -and
    $resolver.IndexOf($resolverCheckoutStep, [StringComparison]::Ordinal) -lt
    $resolver.IndexOf($resolveStep, [StringComparison]::Ordinal)) `
    'validation-source invokes the exact-tree resolver before checking out its script'
Assert-Contract ($resolveStep.Contains('continue-on-error: true')) `
    'an unexpected resolver failure blocks dependents instead of retaining fail-closed defaults'
$deferStep = Get-StepBlock -JobBlock $resolver -Step 'Defer until PR validation completes'
Assert-Contract ($deferStep.Contains("if: steps.resolve.outputs.deferred == 'true'") -and
    $deferStep.Contains('exit 1') -and -not $deferStep.Contains('continue-on-error: true')) `
    'deferred validation must explicitly fail the resolver job instead of looking green'
Assert-Contract ($resolveStep.Contains('-WaitMinutes 0')) `
    'pending PR validation occupies a runner instead of deferring'
$blockedStep = Get-StepBlock -JobBlock $resolver -Step 'Block superseded or unverifiable push'
Assert-Contract ($blockedStep.Contains("if: steps.resolve.outputs.blocked == 'true'") -and
    $blockedStep.Contains('exit 1') -and -not $blockedStep.Contains('continue-on-error: true')) `
    'superseded push must explicitly block dependent validation without looking green'
# Resolve-CiValidationReuse.ps1 reads this step's conclusion as proof that a shard's tests ran.
Assert-Contract ($validation.Contains('      - name: Run tests (sharded) with coverage')) 'the resolver cannot find the step that runs a shard''s tests'
$releaseGuards = [regex]::Matches($validation, [regex]::Escape("startsWith(github.event.head_commit.message, 'chore(master): release')") + '(?<override> && needs\.validation-source\.outputs\.full_matrix != ''true'')?')
Assert-Contract ($releaseGuards.Count -gt 0 -and @($releaseGuards | Where-Object { -not $_.Groups['override'].Success }).Count -eq 0) `
    'a release push that must run every test skips a job'
Assert-Contract ((Get-StepBlock -JobBlock (Get-JobBlock -WorkflowText $validation -Job 'build') -Step 'Select affected tests').Contains('FULL_MATRIX: ${{ needs.validation-source.outputs.full_matrix }}')) `
    'the test-level selection can narrow a run that must execute every test'
# Stop-OutdatedRuns.ps1 finds this step by name to tell whether a push run tests the code of the runs it replaces.
$everyTestStep = Get-StepBlock -JobBlock $resolver -Step 'Run every test'
Assert-Contract ($everyTestStep.Contains("if: steps.resolve.outputs.full_matrix == 'true'") -and
    $validation.Contains('FULL_MATRIX: ${{ needs.validation-source.outputs.full_matrix }}') -and
    $validation.Contains("`$eventCanReduce  = `$env:FULL_MATRIX -cne 'true' -and (")) `
    'a push after untested code can skip or select tests, or does not say that it runs them all'
Assert-Contract ($validation.Contains("(github.event_name == 'push' && github.run_attempt > 1 && format('push-retry-{0}', github.run_id))")) `
    'push retry concurrency must not cancel newer branch validation'
Assert-Contract ($resolveStep.Contains('./tools/TestImpact/Resolve-CiValidationReuse.ps1')) `
    'the workflow bypasses the executable typed validation resolver'
Assert-Contract ($validation.Contains("- 'ci-proof/**'")) `
    'the real post-merge push path cannot be exercised before this change reaches master'
Assert-Contract ($resolveStep.Contains("-ExpectedBaseBranch '`${{ github.ref_name }}'")) `
    'the resolver does not bind associated PR evidence to the pushed target branch'
Assert-Contract ($validationReuseResolverText.Contains('enum CiValidationReuseScope')) `
    'validation reuse scope is represented by strings instead of a closed enum'
Assert-Contract ($validationReuseResolverText.Contains("'ci-expensive-validation-certificate-'")) `
    'the resolver cannot consume validation-only evidence'
Assert-Contract ($validationReuseResolverText.Contains("'ci-validation-certificate-'")) `
    'the resolver cannot consume complete evidence'
Assert-Contract ($validationReuseResolverText.Contains('HasAnalysis -and $_.HasCoverage -and $_.HasLedger')) `
    'runtime reuse does not require analysis, coverage, and outcome-ledger artifacts'
Assert-Contract ($validationReuseResolverText.Contains("'--paginate', '--slurp'")) `
    'validation reuse examines only the first 100 artifacts of a sharded run'

$selectorJob = Get-JobBlock -WorkflowText $validation -Job 'select-shards'
$selectorHeader = Get-JobHeader -JobBlock $selectorJob
# The sweeps and conformance windows used to be bespoke jobs bound to their own selected matrix.
# They are shards now (see the retirement check and the shard-manifest contract below), so the only
# workload job left to bind is the sharded test matrix itself.
foreach ($binding in @(
    @{ Job = 'test-net10-sharded'; Flag = 'requires_tests'; Matrix = 'matrix' }
)) {
    $workloadJob = Get-JobBlock -WorkflowText $validation -Job $binding.Job
    $workloadHeader = Get-JobHeader -JobBlock $workloadJob
    $activeIf = [regex]::Matches($workloadHeader, '(?m)^    if:[^\r\n]+')
    Assert-Contract ($activeIf.Count -eq 1 -and
        $activeIf[0].Value.Contains("&& fromJSON(needs.select-shards.outputs.$($binding.Flag)) &&") -and
        -not $activeIf[0].Value.Contains('||')) `
        "$($binding.Job) is not gated by its selected workload partition"
    # The Build job narrows the selected partition to the affected test classes; when it publishes
    # nothing (it did not run, or failed before its selection step) the selected partition runs as is.
    $matrixInput = [regex]::Matches($workloadHeader, '(?m)^        (?:include|shard):[^\r\n]+')
    $mName = [regex]::Escape($binding.Matrix)
    Assert-Contract ($matrixInput.Count -eq 1 -and
        ($matrixInput[0].Value.Trim() -cmatch ('^(?:include|shard): \$\{\{ fromJSON\(needs\.build\.outputs\.' + $mName + ' \|\| needs\.select-shards\.outputs\.' + $mName + '\) \}\}$') -or
         $matrixInput[0].Value.Trim() -cmatch ('^(?:include|shard): \$\{\{ fromJSON\(\(needs\.build\.result == ''success'' && needs\.build\.outputs\.' + $mName + '\) \|\| \(needs\.build-hosted-fallback\.result == ''success'' && needs\.build-hosted-fallback\.outputs\.' + $mName + '\) \|\| needs\.select-shards\.outputs\.' + $mName + '\) \}\}$'))) `
        "$($binding.Job) uses an independent matrix instead of the selected workload partition"
}

# TEST-LEVEL SELECTION. The Build job may only narrow select-shards' partition, never replace it.
$buildJob = Get-JobBlock -WorkflowText $validation -Job 'build'
$impactStep = Get-StepBlock -JobBlock $buildJob -Step 'Select affected tests'
Assert-Contract ([bool] $impactStep -and $impactStep.Contains('./tools/TestImpact/Select-AffectedTests.ps1')) `
    'the Build job does not run the test-level selection'
# The chosen matrix reaches the selection as a file: inline through env it can outgrow Linux's 128 KiB limit on one
# environment string, and the step then cannot start ("Argument list too long"). The write step must read it straight
# from select-shards, and the selection must read that file.
$matrixFileStep = Get-StepBlock -JobBlock $buildJob -Step 'Write chosen shard matrix'
Assert-Contract ([bool] $matrixFileStep -and
    $matrixFileStep.Contains('${{ needs.select-shards.outputs.matrix }}') -and
    $matrixFileStep.Contains('selected-shard-matrix.json')) `
    "the test-level selection does not start from select-shards' matrix"
Assert-Contract ($impactStep.Contains('SELECTED_MATRIX_PATH: selected-shard-matrix.json')) `
    'the test-level selection does not read the chosen matrix file'
Assert-Contract ($impactStep.Contains('needs.select-shards.outputs.skipped }}')) `
    "the test-level selection does not start from select-shards' skipped"
# Select-AffectedTests never reads select-shards' ledger_matrix: it writes its own, or an empty one so the
# consumers fall back to select-shards'. Passing it in again would only restore the size hazard.
Assert-Contract (-not $impactStep.Contains('needs.select-shards.outputs.ledger_matrix')) `
    "the test-level selection is handed select-shards' ledger_matrix it never reads"
foreach ($output in 'matrix', 'ledger_matrix', 'skipped') {
    Assert-Contract ($buildJob.Contains("${output}: `${{ steps.impact.outputs.$output }}")) `
        "the Build job does not publish the narrowed $output"
}
Assert-Contract ($impactStep.Contains('COLLECT_COVERAGE_EVERYWHERE: ${{ inputs.collect_coverage_everywhere }}')) `
    'the test-level selection could narrow the coverage-everywhere run that feeds the map'
$affectedText = Get-Content -LiteralPath 'tools/TestImpact/Select-AffectedTests.ps1' -Raw
# GitHub caps a job's outputs at 1,048,576 bytes counted in UTF-16, two bytes per ASCII character, so the two
# matrices must stay well under 524,288 characters together with the job's other outputs. 800,000 passed the old
# character check and failed #2272's Build job with "Job outputs exceed 1,048,576 bytes".
$budgetMatch = [regex]::Match($affectedText, '\[int\]\s*\$MaxMatrixCharacters\s*=\s*(\d+)')
Assert-Contract ($budgetMatch.Success -and [int] $budgetMatch.Groups[1].Value -le 450000) `
    'the test-level matrix budget does not fit the 1 MB UTF-16 job-output cap with headroom for other outputs'
Assert-Contract ($affectedText.Contains("Write-Passthrough 'coverage-everywhere run'") -and
        $affectedText.Contains("Write-Passthrough 'post-merge delta re-run'") -and
        $affectedText.Contains('if (-not $plan.resolved)')) `
    'the test-level selection does not pass through the runs it must never narrow'
# A passthrough publishes empty values instead of re-publishing select-shards' matrices (which would add their full
# size to the Build job's capped outputs). That is only a passthrough while every consumer falls back to select-shards.
$buildOutputUses = [regex]::Matches($validation, 'needs\.build\.outputs\.(matrix|ledger_matrix|skipped)\b[^}]*')
Assert-Contract ($buildOutputUses.Count -gt 0 -and
        @($buildOutputUses | Where-Object { $_.Value -notmatch ('\|\|\s*needs\.select-shards\.outputs\.' + $_.Groups[1].Value + '\b') }).Count -eq 0) `
    'a consumer of the Build job''s matrix outputs does not fall back to select-shards, so an empty passthrough would run nothing'
Assert-Contract (-not [regex]::IsMatch($affectedText, "Write-Output-Value 'matrix' \`$env:SELECTED_MATRIX")) `
    'a passthrough re-publishes select-shards'' matrix into the Build job''s capped outputs'
Assert-Contract (Test-JobDependency -JobHeader $selectorHeader -Dependency 'validation-source') `
    'select-shards does not depend on validation-source'
Assert-Contract ($selectorHeader.Contains('fromJSON(needs.validation-source.outputs.execute_validation)')) `
    'select-shards does not consume the typed execute_validation decision'
Assert-Contract ($selectorHeader.Contains('requires_validation: ${{ steps.select.outputs.requires_validation }}')) `
    'select-shards does not publish its typed runtime-validation decision'
$selfTestStep = Get-StepBlock -JobBlock $selectorJob -Step 'Verify the impact tooling'
Assert-Contract ([bool] $selfTestStep) `
    'select-shards no longer runs the impact tooling self-tests'
Assert-Contract (-not $selfTestStep.Contains('continue-on-error: true')) `
    'checked-in impact tooling can fail its self-tests while CI remains green'
Assert-Contract ($selfTestStep.Contains('./tools/TestImpact/Receive-RequiredArtifact.ps1 -SelfTest')) `
    'the required-artifact transport policy is not executed against its self-tests'
Assert-Contract ($selfTestStep.Contains('./tools/TestImpact/Invoke-GitHubApiWithRetry.ps1 -SelfTest')) `
    'the aggregate GitHub API retry policy is not executed against its self-tests'
Assert-Contract ($selfTestStep.Contains('./tools/TestImpact/Test-ValidationReuseModes.ps1')) `
    'the post-merge certificate modes are not exercised by primary CI'
$selectStep = Get-StepBlock -JobBlock $selectorJob -Step 'Select'
Assert-Contract (-not $selectStep.Contains('-AuditUnchangedMap')) `
    'ordinary PR selection was given the audit-only unchanged-map capability'
Assert-Contract ($selectStep.Contains('-ClassifyOnly')) `
    'non-runtime classification still depends on a coverage map being available'
Assert-Contract ($selectStep.Contains('-ClassifyOnly `') -and
        $selectStep.Contains('-PullRequestHeadSha $changeHeadSha -OutFile path-classification.json')) `
    'non-runtime classification does not use the exact PR base-to-head path set'
Assert-Contract ($selectStep.Contains('PR_HEAD_SHA: ${{ github.event.pull_request.head.sha }}')) `
    'the selector is not given the pull request head it must verify as the merge commit''s second parent'
# A post-merge push scopes to the merged pull request exactly as its PR run did: the landing's
# second parent is that pull request's head. Only a two-parent landing qualifies; a squash or
# rebase landing has no head to scope to and must keep the full matrix.
Assert-Contract ($selectStep.Contains('$changeHeadSha = [string] $env:PR_HEAD_SHA') -and
        $selectStep.Contains('if ($LASTEXITCODE -eq 0 -and $landing.Count -eq 3) { $changeHeadSha = $landing[2] }') -and
        $selectStep.Contains("(`$eventName -eq 'push' -and -not [string]::IsNullOrEmpty(`$changeHeadSha))")) `
    'a post-merge push no longer scopes selection to the merged pull request, or scopes a one-parent landing'
# The event base.sha is the base branch as it was when the pull request was opened. For a pull
# request behind master it made every commit master gained since look like part of the pull
# request: on #2100 it attributed 16 merged CI-control files to a 4-file change, escalating 116 shards.
Assert-Contract (-not $selectStep.Contains('pull_request.base.sha') -and -not $selectStep.Contains('-BaseSha')) `
    'pull-request selection reads the stale event base.sha instead of the merge commit''s first parent'
Assert-Contract (Test-MapSelectorPullRequestScope -Step $selectStep) `
    'the map-backed selector does not scope its change to the pull request head'
Assert-Contract ($selectorText.Contains('function Resolve-PullRequestBase') -and
        $selectorText.Contains('$parents.Count -ne 3') -and
        $selectorText.Contains('$parents[2].Equals($PullRequestHeadSha')) `
    'the selector does not verify the checkout is the two-parent merge of the pull request head'
Assert-Contract ($selectStep.Contains('-ShardManifestFile shard-manifest.json') -and
        $selectStep.Contains('Set-Content -LiteralPath shard-manifest.json')) `
    'test sources are not routed through the shard manifest, so every test edit escalates'
Assert-Contract ($selectStep.Contains('$pathRequiresValidation = Read-RequiredJsonBoolean')) `
    'the selector does not validate and consume the path classifier boolean'
Assert-Contract ($selectStep.Contains('$selectionEscalated = Read-RequiredJsonBoolean')) `
    'the selector does not validate the map escalation decision'
Assert-Contract ($selectStep.Contains('$selectionRequiresValidation = Read-RequiredJsonBoolean')) `
    'the selector does not validate the map runtime-validation decision'
Assert-Contract ($selectStep.Contains("throw 'shard selector contradicted the exact-path runtime decision'")) `
    'the map selector can suppress validation after the exact-path classifier required it'
Assert-Contract ($selectStep.Contains("selector output property 'shards' must be a JSON string array")) `
    'the selector does not validate the selected shard payload type'
Assert-Contract ($selectStep.Contains('requires_validation=$($requiresValidation.ToString().ToLowerInvariant())')) `
    'the selector does not emit the runtime-validation decision as a JSON boolean'
Assert-Contract ($selectStep.Contains('if ($requiresValidation -and $matrixShards.Count -eq 0)')) `
    'the empty-matrix fallback cannot distinguish an authorized non-runtime result from uncertainty'
Assert-Contract ($selectorText.Contains('enum ChangedPathImpact')) `
    'changed-path control flow is not represented by a closed enum'
Assert-Contract ($selectorText.Contains('SelectionControl')) `
    'selector-control changes are not represented separately from runtime/build invalidation'
Assert-Contract ($selectorText.Contains('diff --no-renames --name-only $BaseSha HEAD')) `
    'path classification can hide the source side of a rename'
Assert-Contract ($selectorText.Contains('diff --no-renames --name-only $MapSha HEAD')) `
    'normal shard selection can hide the source path of a rename'
Assert-Contract ($selectorText.Contains('diff --no-renames --no-ext-diff -U0 $MapSha HEAD')) `
    'normal shard range selection can omit the deleted side of a rename'
Assert-Contract ($selectorHeader.Contains(
        'coverage_run_without_instrumentation: ${{ steps.select.outputs.coverage_run_without_instrumentation }}')) `
    'select-shards does not publish the known always-run coverage disposition'
Assert-Contract ($selectStep.Contains('-NoCoverageShards $nn')) `
    'coverage splitting is not restricted to the workflow''s explicit heavy/timing boundary'
Assert-Contract ($selectStep.Contains('$runWithoutInstrumentation = @($coverageSplit.runWithoutCoverage)')) `
    'the selector drops the RunWithoutCoverage disposition before matrix execution'
Assert-Contract ($selectStep.Contains('runWithoutInstrumentationShardNames = @($runWithoutInstrumentation)')) `
    'coverage provenance does not record which shards deliberately ran without instrumentation'
Assert-Contract ($selectStep.Contains('coverage_run_without_instrumentation=$(ConvertTo-Json')) `
    'the typed coverage decision is not transported to the shard jobs'

# ---- Post-merge delta reuse. A pull request merged while behind master lands a tree its run never
# validated, so exact-tree reuse never matched and nearly every merge re-ran all 116 shards.
$sourceHeader = Get-JobHeader -JobBlock $resolver
Assert-Contract ($resolver.Contains("fetch-depth: `${{ github.event_name == 'push' && '0' || '1' }}") -and
        -not $resolver.Contains("== 'push' && 0 ||")) `
    'validation-source lacks the history to rebuild the validated tree and diff it in map coordinates'
$deltaMapStep = Get-StepBlock -JobBlock $resolver -Step 'Resolve certified shard map for delta reuse'
Assert-Contract ([regex]::Matches($deltaMapStep, '(?m)^        id: delta-map[ \t]*(?:#[^\r\n]*)?\r?$').Count -eq 1 -and
        [regex]::Matches($deltaMapStep, '(?m)^        id:').Count -eq 1) `
    'the delta-map step lacks the exact unique identity consumed by the reuse resolver'
Assert-Contract ([bool] $deltaMapStep -and $deltaMapStep.Contains('continue-on-error: true') -and
        $deltaMapStep.Contains('Resolve-CertifiedShardMap.ps1') -and $deltaMapStep.Contains('Test-CertifiedShardMap.ps1')) `
    'delta reuse does not select with an audited map, or a map failure can fail the push instead of disabling delta reuse'
$mapTimeout = [regex]::Match($deltaMapStep, '(?m)^        timeout-minutes: (?<minutes>[1-9][0-9]*)[ \t]*\r?$')
$jobTimeout = [regex]::Match($sourceHeader, '(?m)^    timeout-minutes: (?<minutes>[1-9][0-9]*)[ \t]*\r?$')
$evidenceWait = [regex]::Match($resolveStep, '(?m)^            -WaitMinutes (?<minutes>[0-9]+)[ \t]*\r?$')
Assert-Contract ($mapTimeout.Success -and $jobTimeout.Success -and $evidenceWait.Success -and
        [int] $mapTimeout.Groups['minutes'].Value + [int] $evidenceWait.Groups['minutes'].Value + 5 -le
            [int] $jobTimeout.Groups['minutes'].Value) `
    'delta-map resolution is not bounded within the job budget with resolver-wait and setup headroom'
Assert-Contract ($resolveStep.Contains("-MapFile '`${{ steps.delta-map.outputs.map_file }}'") -and
        $resolveStep.Contains("-ShardManifestFile '`${{ steps.delta-map.outputs.manifest_file }}'")) `
    'the reuse resolver is not given the delta-reuse map and manifest'
foreach ($output in @('delta_mode', 'partial_shards', 'import_run_id', 'import_sha', 'import_shards')) {
    Assert-Contract ($sourceHeader.Contains("${output}: `${{ steps.resolve.outputs.$output || steps.defaults.outputs.$output }}")) `
        "validation-source does not publish the fail-closed delta output '$output'"
}
Assert-Contract ($validationReuseResolverText.Contains('function Resolve-ValidatedTree') -and
        $validationReuseResolverText.Contains('$tree -cne $ExpectedTree')) `
    'delta reuse does not require the rebuilt tree to equal the validated tree exactly'
Assert-Contract ($validationReuseResolverText.Contains("-DecisionScope Validation -RunId `$candidate.RunId")) `
    'delta reuse can claim Complete scope although CodeQL and Sonar analysed a different tree'
Assert-Contract ($selectStep.Contains('$deltaPartial') -and $selectStep.Contains('PARTIAL_SHARDS: ${{ needs.validation-source.outputs.partial_shards }}')) `
    'a partial post-merge re-run does not reduce the shard matrix'
$mapDownload = Get-StepBlock -JobBlock $selectorJob -Step 'Download the shard map'
Assert-Contract ($mapDownload.Contains("MAP_BRANCH: `${{ startsWith(github.base_ref, 'ci-proof/') && 'master' || github.base_ref || 'master' }}")) `
    'a canary into a ci-proof/** branch looks for maps built on that branch, finds none, and cannot prove selection'
# A stacked pull request's base branch never has a map. It may use master's, but only when its own
# branch has no evidence at all, and only while the selector is told the map is master's so it selects
# for everything the stack adds to master.
Assert-Contract ($mapDownload.Contains("[ `"`$(jq -r '.status // empty' map-resolution.json)`" = 'NoCertifiedRun' ]") -and
        $mapDownload.Contains("[ `"`$MAP_BRANCH`" != 'master' ]") -and
        $mapDownload.Contains('-ResultFile map-resolution.json -MapBranch master')) `
    'a stacked pull request cannot fall back to the certified map on master, or falls back past negative evidence on its base branch'
Assert-Contract ($mapDownload.Contains("lineage_ref='origin/master'") -and
        $mapDownload.Contains('echo "lineage_ref=$lineage_ref" >> "$GITHUB_OUTPUT"') -and
        ([regex]::Matches($mapDownload, "lineage_ref='origin/master'")).Count -eq 1) `
    'the fallback to the map on master does not tell the selector which branch the map is from'
Assert-Contract ($selectStep.Contains('MAP_LINEAGE_REF: ${{ steps.map.outputs.lineage_ref }}') -and
        $selectStep.Contains("`$lineage['MapLineageRef'] = [string] `$env:MAP_LINEAGE_REF") -and
        $selectStep.Contains('@lineage `')) `
    'a stacked pull request selecting with the map on master is scoped to its own diff, which that map has never measured'
# A map that stands in for newer failed map runs must be visible: the report is handed the resolver's
# result, and the workflow leaves the age cap to the resolver's one documented setting.
Assert-Contract ($selectStep.Contains('-MapResolutionFile map-resolution.json -ReportFile selection-report.json')) `
    'the selection report is not told which certified map was used, so a failed-map-run fallback is invisible'
Assert-Contract (-not $validation.Contains('-FailedRunFallbackMaxAgeDays ')) `
    'the workflow overrides the failed-map-run age cap instead of leaving it to the single setting in Resolve-CertifiedShardMap.ps1'
# The Build job's test-level selection diffs against the base branch only, so it must learn of the lineage
# and keep that selection whole instead of narrowing away what the base branch adds.
Assert-Contract ($selectorHeader.Contains('map_lineage_ref: ${{ steps.map.outputs.lineage_ref }}') -and
        $impactStep.Contains('MAP_LINEAGE_REF: ${{ needs.select-shards.outputs.map_lineage_ref }}')) `
    'test-level selection narrows a stacked pull request against its base branch, dropping tests only the lineage selected'
$affectedLineageText = Get-Content -LiteralPath 'tools/TestImpact/Select-AffectedTests.ps1' -Raw
Assert-Contract ($affectedLineageText.Contains('if (-not [string]::IsNullOrWhiteSpace($env:MAP_LINEAGE_REF)) {')) `
    'Select-AffectedTests does not pass a lineage selection through'
$selectorLineageText = Get-Content -LiteralPath 'tools/TestImpact/Select-Shards.ps1' -Raw
Assert-Contract ($selectorLineageText.Contains('& git merge-base --is-ancestor $MapSha HEAD') -and
        $selectorLineageText.Contains('$BaseSha = Resolve-MapLineageBase -LineageRef $MapLineageRef -MapSha $mapSha')) `
    'the selector accepts a map from another branch without requiring the checkout to contain its commit'
# The precise fallbacks can be turned off from the repository settings: the select step hands the selector
# the repository variable, and the selector reads exactly that name.
Assert-Contract ($selectStep.Contains('TEST_IMPACT_PRECISE_FALLBACKS: ${{ vars.TEST_IMPACT_PRECISE_FALLBACKS }}') -and
        $selectorLineageText.Contains('return ([string] $env:TEST_IMPACT_PRECISE_FALLBACKS) -notmatch')) `
    'the precise-fallback kill switch does not reach the selector, so turning it off needs a revert'
Assert-Contract (-not $selectStep.Contains('-DeltaFromTree')) `
    'the select step computes its own master delta - a second, unaudited reuse mechanism'
Assert-Contract ($selectStep.Contains('foreach ($name in $importShards) { [void] $running.Add($name) }')) `
    'imported shards are reported to regression analysis as deliberately skipped'
foreach ($consumer in @(
        @{ Job = 'test-regression-analysis'; Prefix = 'coverage'; Download = 'Download pull-request shard results for delta import'; Import = 'Import pull-request shard results' },
        @{ Job = 'ci-test-analysis'; Prefix = 'test-results'; Download = 'Download pull-request diagnostics for delta import'; Import = 'Import pull-request diagnostics' },
        @{ Job = 'sonarcloud'; Prefix = 'coverage'; Download = 'Download pull-request coverage for delta import'; Import = 'Import pull-request coverage' })) {
    $consumerJob = Get-JobBlock -WorkflowText $validation -Job $consumer.Job
    $downloadStep = Get-StepBlock -JobBlock $consumerJob -Step $consumer.Download
    $importStep = Get-StepBlock -JobBlock $consumerJob -Step $consumer.Import
    $downloadInputs = [regex]::Match($downloadStep,
        '(?m)^        with:\r?\n(?<fields>(?:^          [^\r\n]*(?:\r?\n|\z))*)').Groups['fields'].Value
    $expectedRunId = [regex]::Escape('          run-id: ${{ needs.validation-source.outputs.import_run_id }}')
    $expectedPattern = [regex]::Escape("          pattern: $($consumer.Prefix)-`${{ needs.validation-source.outputs.import_sha }}-*")
    Assert-Contract ($downloadStep -match '(?m)^        uses: actions/download-artifact@[^\s#]+(?:[ \t]+#[^\r\n]*)?[ \t]*\r?$' -and
            $downloadInputs -match ('(?m)^' + $expectedRunId + '[ \t]*\r?$') -and
            $downloadInputs -match ('(?m)^' + $expectedPattern + '[ \t]*\r?$') -and
            $downloadInputs -match '(?m)^          path: delta-import-staging[ \t]*\r?$') `
        "$($consumer.Job) delta download is not bound to the matching PR artifacts"
    $expectedInvocation = '(?m)^        run: \|\r?\n' +
        '          \./tools/TestImpact/Import-PullRequestShardArtifacts\.ps1 -StagingDirectory delta-import-staging `\r?\n' +
        '            -DestinationDirectory [^\s]+ -ArtifactPrefix ' + [regex]::Escape($consumer.Prefix) + ' `\r?\n'
    Assert-Contract ($importStep -match $expectedInvocation) `
        "$($consumer.Job) delta importer is not bound to its matching download"
    foreach ($step in @($downloadStep, $importStep)) {
        $condition = [regex]::Match($step, '(?m)^        if: (?<expression>[^\r\n]+)').Groups['expression'].Value
        $expectedCondition = "needs.validation-source.outputs.import_run_id != '' && needs.select-shards.outputs.escalated == 'false'"
        if ($consumer.Job -ceq 'sonarcloud') { $expectedCondition = "`${{ fromJSON(env.SONAR_ANALYZE) && $expectedCondition }}" }
        Assert-Contract ($condition.Trim() -ceq $expectedCondition) `
            "$($consumer.Job) delta import is not disabled after selector escalation"
    }
}

# A 100+ shard fan-out must not resolve the same build artifact by name in every job. That path calls
# ListArtifacts concurrently and GitHub responds with a secondary-rate-limit 403. The build publishes
# the immutable ID and digest once; both consumer matrices use the tested direct receiver, retain hard
# failure on exhaustion, and suppress output uploads when their prerequisite never arrived.
$buildJob = Get-JobBlock -WorkflowText $validation -Job 'build'
$buildHeader = Get-JobHeader -JobBlock $buildJob
$buildUpload = Get-StepBlock -JobBlock $buildJob -Step 'Upload build artifacts'
Assert-Contract ($buildHeader.Contains('artifact_id: ${{ steps.upload-build-artifact.outputs.artifact-id }}')) `
    'build does not expose the immutable artifact ID to its consumers'
Assert-Contract ($buildHeader.Contains("artifact_digest: `${{ format('sha256:{0}', steps.upload-build-artifact.outputs.artifact-digest) }}")) `
    'build does not expose the upload digest in the receiver''s canonical SHA-256 form'
Assert-Contract ($buildUpload.Contains('id: upload-build-artifact')) `
    'the build artifact upload has no stable step identity for its outputs'

Assert-Contract ($requiredArtifactReceiverText.Contains('enum ArtifactRequestDisposition')) `
    'artifact retry state is represented by strings instead of a closed type'
Assert-Contract ($requiredArtifactReceiverText.Contains('actions/artifacts/$ArtifactId/zip')) `
    'required artifact transport does not use the immutable-ID archive endpoint'
Assert-Contract ($requiredArtifactReceiverText.Contains("'--proto-redir', '=https'")) `
    'required artifact transport permits a redirect to downgrade from HTTPS'
Assert-Contract (-not $requiredArtifactReceiverText.Contains('ArtifactService/ListArtifacts')) `
    'required artifact transport still performs the rate-limited artifact-list lookup'
Assert-Contract ($requiredArtifactReceiverText.Contains('Test-ArtifactDigest')) `
    'direct artifact transport does not validate the upload digest before extraction'
Assert-Contract ($requiredArtifactReceiverText.Contains('secondary rate limit')) `
    'artifact transport does not distinguish transient throttling from a permission denial'
Assert-Contract ($requiredArtifactReceiverText.Contains('Start-Sleep -Seconds $seconds')) `
    'artifact transport retries immediately instead of applying its tested backoff policy'
Assert-Contract ($requiredArtifactReceiverText.Contains('$PSNativeCommandUseErrorActionPreference = $false')) `
    'native-command error handling can bypass the typed artifact retry policy'

$githubApiRetryPath = Join-Path $PSScriptRoot 'Invoke-GitHubApiWithRetry.ps1'
$githubApiRetryText = Get-Content -LiteralPath $githubApiRetryPath -Raw
Assert-Contract ($githubApiRetryText.Contains('enum GitHubApiRequestDisposition')) `
    'GitHub API retry state is represented by strings instead of a closed type'
Assert-Contract ($githubApiRetryText.Contains('Get-GitHubApiRequestDisposition')) `
    'GitHub API requests do not distinguish transient and permanent failures'
Assert-Contract ($githubApiRetryText.Contains('Start-Sleep -Seconds $delay')) `
    'GitHub API transient failures retry immediately instead of applying bounded backoff'

$analysisJob = Get-JobBlock -WorkflowText $validation -Job 'ci-test-analysis'
$collectStateStep = Get-StepBlock -JobBlock $analysisJob `
    -Step 'Collect shard states and latest merged baseline'
Assert-Contract ($collectStateStep.Contains('. ./tools/TestImpact/Invoke-GitHubApiWithRetry.ps1')) `
    'aggregate test analysis does not load the tested GitHub API retry policy'
Assert-Contract (-not $collectStateStep.Contains('Invoke-RestMethod')) `
    'aggregate test analysis bypasses retry policy for a REST read'
Assert-Contract (-not $collectStateStep.Contains('Invoke-WebRequest')) `
    'aggregate test analysis bypasses retry policy for an artifact download'
Assert-Contract (([Regex]::Matches($collectStateStep, 'Invoke-GitHubApiWithRetry')).Count -eq 5) `
    'not every aggregate GitHub API read is routed through retry policy'

$artifactConsumers = @('test-net10-sharded')
foreach ($job in $artifactConsumers) {
    $consumer = Get-JobBlock -WorkflowText $validation -Job $job
    $header = Get-JobHeader -JobBlock $consumer
    $download = Get-StepBlock -JobBlock $consumer -Step 'Download required build artifact'
    Assert-Contract ([bool] $download) `
        "artifact consumer '$job' does not use the required-artifact transport"
    Assert-Contract ($download.Contains('./tools/TestImpact/Receive-RequiredArtifact.ps1')) `
        "artifact consumer '$job' bypasses the tested receiver"
    Assert-Contract ($download.Contains("-ArtifactId '`${{ needs.build.outputs.artifact_id }}'") -or
        $download.Contains("-ArtifactId '`${{ (needs.build.result == 'success' && needs.build.outputs.artifact_id || needs.build-hosted-fallback.outputs.artifact_id) }}'")) `
        "artifact consumer '$job' does not bind the immutable build artifact ID"
    Assert-Contract ($download.Contains("-ExpectedDigest '`${{ needs.build.outputs.artifact_digest }}'") -or
        $download.Contains("-ExpectedDigest '`${{ (needs.build.result == 'success' && needs.build.outputs.artifact_digest || needs.build-hosted-fallback.outputs.artifact_digest) }}'")) `
        "artifact consumer '$job' does not bind the build artifact digest"
    Assert-Contract (-not $download.Contains('continue-on-error: true')) `
        "artifact consumer '$job' can pass without its required build output"
    Assert-Contract ($download.Contains('timeout-minutes: 40')) `
        "artifact consumer '$job' does not reserve the bounded retry and extraction budget"
    Assert-Contract (-not $consumer.Contains('Retry build artifact download')) `
        "artifact consumer '$job' retains the immediate retry that caused repeated 403 responses"
    Assert-Contract ($header -match '(?m)^      actions: read\s*$') `
        "artifact consumer '$job' lacks actions:read for the archive endpoint"
}

# The shard step's script lives in .github/scripts/Invoke-Shard.ps1: inline it was 25,578
# characters against GitHub's 21,000-character expression limit, which made the workflow
# undispatchable (HTTP 422). Every assertion below is about what the shard job DOES, not about
# which file the text sits in, so the job block and the script it calls are checked as one.
$testConsumer = (Get-JobBlock -WorkflowText $validation -Job 'test-net10-sharded') +
    "`n" + (Get-Content -LiteralPath '.github/scripts/Invoke-Shard.ps1' -Raw) +
    "`n" + (Get-Content -LiteralPath '.github/scripts/Get-ShardCoveragePolicy.ps1' -Raw)
Assert-Contract ($testConsumer.Contains('enum CoverageDisposition')) `
    'coverage execution state is represented by string comparisons instead of a closed enum'
Assert-Contract ($testConsumer.Contains(
        'COVERAGE_RUN_WITHOUT_INSTRUMENTATION: ${{ needs.select-shards.outputs.coverage_run_without_instrumentation }}')) `
    'shard jobs do not consume the selected RunWithoutCoverage set'
Assert-Contract ($testConsumer.Contains(
        '$coverageDisposition = [CoverageDisposition]::RunWithoutCoverage')) `
    'shard execution cannot select the explicit RunWithoutCoverage state'
Assert-Contract ($testConsumer.Contains(
        '$coverageDisposition -eq [CoverageDisposition]::Instrument')) `
    'forced coverage is not authorized exclusively by the Instrument state'
Assert-Contract ($testConsumer.Contains(
        'coverage disposition for ''$shardName'' is both Carried and RunWithoutCoverage')) `
    'overlapping coverage dispositions do not fail closed'
Assert-Contract ($testConsumer.Contains(
        'coverage disposition ''$coverageDisposition'' is invalid for coverage-producing shard ''$shardName''')) `
    'non-instrumented coverage dispositions are not bounded to heavy/timing shards'

# Parse the exact embedded pwsh program after replacing GitHub's expression tokens. Text searches
# prove the wiring is present; the language parser proves a later YAML edit cannot leave that
# critical disposition code syntactically dead while the contract still sees its strings.
$testRunStep = Get-StepBlock -JobBlock $testConsumer -Step 'Run tests (sharded) with coverage'
Assert-Contract ([bool] $testRunStep) `
    'the sharded test execution step is absent'
$testStepLines = [Regex]::Split($testRunStep, '\r?\n')
# A build-only change must still compile but must reach no test. The build jobs and the shard
# matrix share requires_validation, so the matrix needs its own gate or the distinction is silently
# lost - which is how .editorconfig kept escalating PR #2112 to 130 shards.
Assert-Contract ($validation.Contains('requires_shards: ${{ steps.select.outputs.requires_shards }}')) `
    'the selection job does not publish requires_shards'
Assert-Contract ($validation.Contains('fromJSON(needs.select-shards.outputs.requires_shards)')) `
    'the shard matrix does not consume requires_shards, so a build-only change still runs every test'

$shardScriptPath = '.github/scripts/Invoke-Shard.ps1'
# A PowerShell single-quoted literal does not expand, so '$($env:SHARD_FRAMEWORK)' reaches the
# runner verbatim. Extracting this script from the workflow turned five ${{ }} interpolations -
# which HAD been inside single quotes - into exactly that, and the ones embedded in a longer path
# or filter survived the first sweep: the shard died with "runner config not found at
# tests/AiDotNet.Tests/bin/Release/$($env:SHARD_FRAMEWORK)/xunit.runner.json" and --filter was
# passed as a literal. Nothing else catches it - the file parses, and the workflow dispatches.
$shardScriptLines = @(Get-Content -LiteralPath $shardScriptPath)
$literalEnv = [System.Collections.Generic.List[string]]::new()
for ($i = 0; $i -lt $shardScriptLines.Count; $i++) {
    foreach ($m in [regex]::Matches($shardScriptLines[$i], "'[^']*'")) {
        if ($m.Value -match '\$\(\$env:') { [void] $literalEnv.Add("L$($i + 1): $($m.Value)") }
    }
}
Assert-Contract ($literalEnv.Count -eq 0) `
    "the shard script has environment expansions inside single quotes, which never expand: $($literalEnv -join '; ')"
$testRunLine = [Array]::IndexOf($testStepLines, '        run: |')
Assert-Contract ($testRunLine -ge 0) `
    'the sharded test step has no literal PowerShell run block to validate'
Assert-Contract (Test-Path -LiteralPath $shardScriptPath) `
    'the sharded test step calls no extracted shard script'
if ($testRunLine -ge 0) {
    # Read the script file rather than slicing it back out of the YAML. Inline, this block was
    # 25,578 characters against GitHub's 21,000-character expression limit and the workflow could
    # not be dispatched at all. The file is also the text CI actually runs, and using it drops the
    # indentation-stripping this extraction relied on - which is precisely what silently corrupted
    # four comment lines the first time the block was moved out.
    $testRunScript = Get-Content -LiteralPath $shardScriptPath -Raw
    $testRunScript = [Regex]::Replace($testRunScript, '\$\{\{[^\r\n]*?\}\}', 'placeholder')
    $parseTokens = $null
    $parseErrors = $null
    [void] [System.Management.Automation.Language.Parser]::ParseInput(
        $testRunScript, [ref] $parseTokens, [ref] $parseErrors)
    $parseErrorMessages = @($parseErrors | ForEach-Object { $_.Message }) -join '; '
    Assert-Contract (@($parseErrors).Count -eq 0) `
        "the embedded sharded-test PowerShell has syntax errors: $parseErrorMessages"

    # Execute the shared production policy called by the parsed shard program.
    # Integration D must retain its heavy classification and RunWithoutCoverage behavior.
    . '.github/scripts/Get-ShardCoveragePolicy.ps1'
    $decisionResult = Get-ShardCoveragePolicy -ShardName 'Integration D' -Heavy $false -EventName 'workflow_dispatch' `
        -ForceCoverage 'true' -CarriedJson '[]' -RunWithoutCoverageJson '["Integration D"]' -RollingJson '[]' -Quiet
    Assert-Contract ([bool] $decisionResult.HeavyShard) `
        'the production workflow no longer recognizes Integration D as a heavy shard'
    Assert-Contract (-not [bool] $decisionResult.CollectCoverage) `
        'RunWithoutCoverage still adds instrumentation to Integration D'
    Assert-Contract ($decisionResult.CoverageDisposition -ceq 'RunWithoutCoverage') `
        'Integration D did not consume the typed RunWithoutCoverage disposition'
}
foreach ($stepName in @(
    'Upload test-impact digest',
    'Upload coverage + test results',
    'Upload crash evidence',
    'Upload compact test diagnostics')) {
    $upload = Get-StepBlock -JobBlock $testConsumer -Step $stepName
    Assert-Contract ($upload.Contains("if: always() && steps.download-build-artifacts.outcome == 'success'")) `
        "'$stepName' can amplify an artifact-service failure after the required download failed"
}
# THE MODEL-INVENTORY SWEEPS AND CONFORMANCE WINDOWS ARE SHARDS. As two bespoke jobs they ran all
# 45 workloads on every validating run whatever the change touched, and nothing about them could
# be selected, reused or imported. Keeping them in .github/test-shards.yml is what lets the map,
# the delta planner and the audit treat them like every other shard, so their return as separate
# jobs - or an entry losing the configuration that bounds it - is a regression.
foreach ($retired in @('parameter-enumeration-sweep', 'model-shape-conformance-windows')) {
    Assert-Contract (-not [Regex]::IsMatch($validation, "(?m)^  $([Regex]::Escape($retired)):\s*\r?$")) `
        "'$retired' is back as a job that runs outside shard selection"
}
$shardList = Get-Content -LiteralPath $ShardManifest -Raw
$shardEntries = [Regex]::Split($shardList, '(?m)^  - name: ') | Select-Object -Skip 1
function Get-ShardEntry([string] $Name) {
    $shardEntries | Where-Object { $_.StartsWith($Name + "`n") -or $_.StartsWith($Name + "`r`n") } | Select-Object -First 1
}
$expectedInventoryShards = [System.Collections.Generic.List[object]]::new()
foreach ($k in 0..7) {
    [void] $expectedInventoryShards.Add(@{ Name = "Sweep - ParameterCountContractTests $k/8"; Filter = 'FullyQualifiedName~ParameterCountContractTests'; Env = @("AIDOTNET_PARAMETER_COUNT_SHARD: '$k'"); MustCover = 'src/NeuralNetworks/Layers/*' })
}
[void] $expectedInventoryShards.Add(@{ Name = 'Sweep - ParameterChunkParityTests'; Filter = 'FullyQualifiedName~ParameterChunkParityTests'; Env = @(); MustCover = 'src/NeuralNetworks/Layers/*' })
[void] $expectedInventoryShards.Add(@{ Name = 'Sweep - ParameterEnumerationParityTests'; Filter = 'FullyQualifiedName~ParameterEnumerationParityTests'; Env = @() })
# 34 windows cover the namespace's models. Each shard keeps its "offset" name but selects its models by the
# name-keyed window table (ADNSHAPE_CONF_WINDOW = offset / 5), so a new model moves only the window it joins.
foreach ($offset in (0..33 | ForEach-Object { $_ * 5 })) {
    [void] $expectedInventoryShards.Add(@{
        Name = "Conformance - VisionLanguage offset $offset"; Filter = 'FullyQualifiedName~ModelContractConformanceTests'
        MustCover = '*/VisionLanguage/*'
        Env = @("ADNSHAPE_CONF_NAMESPACE: 'VisionLanguage'", "ADNSHAPE_CONF_WINDOW: '$($offset / 5)'") })
}
# The two repaired model-shape sweeps. Both were Category=Sweep tests that no shard filter selected and
# that could not pass until their models were moved into the ParameterSweepWorker child process. They run
# their subject in that worker exactly like the count/chunk sweeps and the conformance windows, so losing
# heavy, mustCover, coverageIncludeDirectory or the env that pins the worker count is the same regression
# here as it is there, and is guarded identically.
foreach ($shape in @(
        @{ Name = 'Sweep - Model shape law'; Filter = 'FullyQualifiedName~ModelFamilyLawTests'
            MustCover = @('src/Audio/*', 'src/VisionLanguage/*', 'src/TextToSpeech/*', 'src/NeuralNetworks/DeclaredModelLayoutBases.cs') },
        @{ Name = 'Sweep - Model shape discovery'; Filter = 'FullyQualifiedName~ModelShapeDiscoveryProbeTests'
            MustCover = @('src/NeuralNetworks/*') })) {
    [void] $expectedInventoryShards.Add(@{
        Name = $shape.Name; Filter = $shape.Filter; MustCover = $shape.MustCover
        Env = @("ADNSHAPE_WORKERS: '2'", "ADNSHAPE_MODEL_TIMEOUT_SECONDS: '180'") })
}
foreach ($expected in $expectedInventoryShards) {
    $entry = Get-ShardEntry $expected.Name
    Assert-Contract ([bool] $entry) "inventory shard '$($expected.Name)' is missing from test-shards.yml"
    if (-not $entry) { continue }
    Assert-Contract ($entry.Contains("filter: '$($expected.Filter)'")) "inventory shard '$($expected.Name)' has the wrong filter"
    Assert-Contract ($entry -match '(?m)^    heavy: true\s*$') "inventory shard '$($expected.Name)' is not on the heavy path"
    $hangLimit = [regex]::Match($entry, '(?m)^    hangTimeout: (?<minutes>[1-9][0-9]*)min[ \t]*\r?$')
    Assert-Contract ($hangLimit.Success -and [int] $hangLimit.Groups['minutes'].Value -gt 5) `
        "inventory shard '$($expected.Name)' must declare a hang timeout greater than the 5-minute default"
    if ($expected.ContainsKey('MustCover')) {
        # A shard may declare several subject globs (the model-shape law covers four families), so the
        # expected line is rebuilt from the list. A single pattern renders exactly as it did before.
        $mustCoverLine = '    mustCover: [' + ((@($expected.MustCover) | ForEach-Object { "'$_'" }) -join ', ') + ']'
        Assert-Contract ($entry.Contains($mustCoverLine)) `
            "inventory shard '$($expected.Name)' can become selectable without its coverage reaching the model code it tests"
        Assert-Contract ($entry.Contains('    coverageIncludeDirectory: tests/AiDotNet.ParameterSweepWorker/bin/Release/net10.0')) `
            "inventory shard '$($expected.Name)' does not instrument the worker its models run in"
        # Worker-backed sweeps exercise every model, so they run nightly rather than on every pull
        # request. Asserted per shard, so the flag cannot drift onto a different shard unnoticed.
        Assert-Contract ($entry -match '(?m)^    nightlyOnly: true[ \t]*\r?$') `
            "worker-backed sweep '$($expected.Name)' is not nightlyOnly, so it runs on every pull request"
    }
    else {
        # Inventory shards with no worker (ParameterEnumerationParityTests, the contract surveys) are
        # cheap and stay on pull requests.
        Assert-Contract (-not ($entry -match '(?m)^    nightlyOnly:')) `
            "inventory shard '$($expected.Name)' has no worker yet is nightlyOnly, so pull requests stop running it"
    }
    foreach ($pair in $expected.Env) {
        Assert-Contract ($entry.Contains("      $pair")) "inventory shard '$($expected.Name)' lost its env '$pair'"
    }
}

Assert-Contract ($map.Contains('-CoverageRequirementsFile $requirements')) `
    'the map build ignores mustCover, so a shard whose subject coverage never reached can become selectable'

# The four Sweep-category surveys no job ran (every shard excludes Category=Sweep; the old sweep job named
# only its own three classes). They run in one gating heavy shard now; losing any of them silently
# returns it to never running.
$surveys = Get-ShardEntry 'Sweep - Layer and Model Contract Surveys'
# Get-ShardEntry emits nothing when that shard is absent, and PowerShell treats the resulting
# AutomationNull as an EMPTY COLLECTION on the left of -match: the assertions below would then hand
# Assert-Contract an Object[] and terminate the whole contract instead of reporting. Normalising to an
# empty string makes a missing or renamed survey shard fail cleanly with the messages below.
if ($null -eq $surveys) { $surveys = '' }
Assert-Contract ([bool] $surveys) 'the contract-survey sweeps have no shard and would never run'
Assert-Contract ($surveys -match '(?m)^    heavy: true\s*$') 'the contract-survey shard is not on the heavy path'
Assert-Contract ($surveys -match '(?m)^    hangTimeout: 35min\s*$') 'the contract-survey shard lost its 35-minute hang timeout'
foreach ($survey in @('LayerOverrideRedundancyTests', 'LayerParameterSurfaceTests', 'ContractShadowSweepTests', 'ModelBaseCoverageTests', 'ModelInputMeetsFirstLayerTests')) {
    Assert-Contract ($surveys -and $surveys.Contains("FullyQualifiedName~$survey")) "the survey sweep '$survey' is no longer selected by any shard"
}

# THE INVENTORY LIST IS CLOSED. Every 'Sweep - ' and 'Conformance - ' entry must be one this contract
# knows about, so a new worker-backed sweep cannot land in the manifest with nothing asserting its
# filter, heavy, hangTimeout, mustCover, coverageIncludeDirectory or env - which is exactly how the two
# model-shape sweeps first arrived. The contract-survey shard is exempt by EXACT name because it has its
# own dedicated assertions immediately above; renaming it makes this check fire, so the exemption cannot
# rot into an unconditional escape hatch.
$expectedInventoryNames = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($expected in $expectedInventoryShards) { [void] $expectedInventoryNames.Add([string] $expected.Name) }
[void] $expectedInventoryNames.Add('Sweep - Layer and Model Contract Surveys')
foreach ($inventoryEntry in $shardEntries) {
    $entryName = ($inventoryEntry -split '\r?\n', 2)[0].Trim()
    if ($entryName -notmatch '^(?:Sweep|Conformance) - ') { continue }
    Assert-Contract ($expectedInventoryNames.Contains($entryName)) `
        ("inventory shard '$entryName' is not in the contract's expected inventory list. A new " +
         "'Sweep - ' or 'Conformance - ' shard must be added to `$expectedInventoryShards in " +
         'tools/TestImpact/Test-CiImpactWorkflow.ps1 in the same commit that adds it to ' +
         '.github/test-shards.yml, so its filter, heavy, hangTimeout, mustCover, ' +
         'coverageIncludeDirectory and env stay guarded like every other inventory shard.')
}

# Get-StepBlock cuts at the next step, so the copy appended to $testConsumer is not in this slice.
$shardRun = (Get-StepBlock -JobBlock $testConsumer -Step 'Run tests (sharded) with coverage') +
    "`n" + (Get-Content -LiteralPath '.github/scripts/Invoke-Shard.ps1' -Raw)
Assert-Contract ($shardRun.Contains('SHARD_ENV: ${{ toJSON(matrix.shard.env) }}')) `
    'the shard step does not receive the entry env as data'
Assert-Contract ($shardRun.Contains('& ./.github/scripts/Set-ShardEnvironment.ps1 -Json $env:SHARD_ENV')) `
    'the shard step does not apply the entry env through the validated helper'
Assert-Contract ($shardRun.Contains('-Heavy ($env:SHARD_HEAVY -eq ''true'')') -and
    $testConsumer.Contains('$heavyShard = ($heavyShards -contains $shardName) -or ($Heavy)')) `
    'a shard declaring heavy: true does not get the heavy path'
# The 45 sweep and conformance shards exercise every model, so the map puts them on nearly every
# pull request (121 -> 75 shards measured on #2226). They are deferred to the nightly coverage run by
# Get-DeferredNightlyShards, whose keep rules Test-CiWorkloads.ps1 exercises; this guards the wiring.
Assert-Contract ($validation.Contains("if (-not `$escalate -and `$env:GITHUB_EVENT_NAME -in @('pull_request', 'push')) {") -and
    $validation.Contains("[string[]] @(Get-DeferredNightlyShards -Shards @(`$matrixShards) -Routes `$selectionRoutes),")) `
    'nightly-only sweep shards are no longer deferred out of pull request and push matrices'
Assert-Contract ($validation.Contains("`$selectionRoutes = @(`$routesProperty.Value | ForEach-Object { [string] `$_ })")) `
    'the nightly-only deferral no longer reads the selector''s per-shard routes'
# GitHub evaluates a run: block that contains an expression as ONE expression, capped at 21,000
# characters. Past it the workflow cannot load at all: no pull request run is created, only a 0-job
# push run "likely failed because of a workflow file issue" - which is how the Select step broke at
# 22,355. yq, the PowerShell parser and actionlint all accepted that file, so nothing else catches it.
foreach ($workflowFile in @(Get-ChildItem -LiteralPath (Split-Path -Parent $ValidationWorkflow) -Filter '*.yml')) {
    $lines = [IO.File]::ReadAllLines($workflowFile.FullName)
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $key = [regex]::Match($lines[$i], '^(?<indent>\s*)(?:- )?run: [|>][-+]?\s*$')
        if (-not $key.Success) { continue }
        $keyIndent = $key.Groups['indent'].Value.Length
        $body = [System.Collections.Generic.List[string]]::new()
        $bodyIndent = -1
        for ($j = $i + 1; $j -lt $lines.Count; $j++) {
            $line = $lines[$j]
            if ($line.Trim().Length -eq 0) { $body.Add(''); continue }
            $indent = $line.Length - $line.TrimStart().Length
            if ($indent -le $keyIndent) { break }
            if ($bodyIndent -lt 0) { $bodyIndent = $indent }
            $body.Add($line.Substring([Math]::Min($bodyIndent, $indent)))
        }
        $text = ($body -join "`n").TrimEnd()
        if ($text.Contains('${{')) {
            Assert-Contract ($text.Length -lt 21000) `
                "$($workflowFile.Name) line $($i + 1): run block is $($text.Length) characters with an expression; GitHub rejects the whole workflow at 21,000 - move logic into a script"
        }
    }
}# Every worker-backed inventory shard is nightlyOnly (asserted per shard above). Matching the total
# closes the other direction: no shard OUTSIDE that set can carry the flag either.
$workerBackedCount = @($expectedInventoryShards | Where-Object { $_.ContainsKey('MustCover') }).Count
$nightlyOnlyEntries = [regex]::Matches((Get-Content -LiteralPath $ShardManifest -Raw), '(?m)^    nightlyOnly: true[ \t]*\r?$').Count
Assert-Contract ($workerBackedCount -eq 45 -and $nightlyOnlyEntries -eq $workerBackedCount) `
    "expected nightlyOnly on exactly the 45 worker-backed sweep shards; found $nightlyOnlyEntries entries for $workerBackedCount worker-backed shards"
Assert-Contract ($shardRun.Contains('SHARD_COVERAGE_INCLUDE: ${{ matrix.shard.coverageIncludeDirectory }}') -and
        $shardRun.Contains('& ./.github/scripts/New-CoverageRunSettings.ps1 -Base coverlet.runsettings')) `
    'a shard whose models run in the worker never instruments the worker'
# IncludeDirectory is only half of it - coverlet deduplicates modules by filename, so the worker's
# own AiDotNet.dll stays uninstrumented without the hard link. This assertion previously covered
# only the half above, which is how the repo ran for months with Connect-WorkerCoverage.ps1 written,
# self-tested and policy-guarded but never called: every mustCover shard's digest missed its subject
# and stayed always-run, 46 of the certified map's 51 always-run entries.
Assert-Contract ($shardRun.Contains('& ./tools/TestImpact/Connect-WorkerCoverage.ps1 -ParentDirectory')) `
    'the shard step writes worker runsettings but never links the instrumented binary into the worker'
Assert-Contract ($shardRun.Contains("'--blame-hang-timeout', `$hangTimeout,")) `
    'a shard hangTimeout is not passed to the blame-hang collector'
$shardRetry = Get-StepBlock -JobBlock $testConsumer -Step 'Rerun PR-new failures once'
Assert-Contract ($shardRetry.Contains('& ./.github/scripts/Set-ShardEnvironment.ps1 -Json $env:SHARD_ENV')) `
    'a targeted retry runs without the shard env and would walk the whole inventory'
Assert-Contract ($selectStep.Contains("`$declared.PSObject.Properties['heavy'] -and `$declared.heavy -eq `$true")) `
    'a map-feeding run does not treat heavy: true entries as no-coverage shards'

$promotion = Get-JobBlock -WorkflowText $validation -Job 'promote-ci-test-analysis'
Assert-Contract ($promotion.Contains("needs.validation-source.outputs.reuse == 'true'")) `
    'certified artifact promotion is not restricted to exact-tree reuse'
Assert-Contract ($promotion.Contains('fromJSON(needs.validation-source.outputs.reused_requires_validation)')) `
    'non-runtime reuse can still attempt to promote test artifacts that do not exist'

$validationGate = Get-JobBlock -WorkflowText $validation -Job 'validation-gate'
Assert-Contract ($validationGate.Contains('./tools/TestImpact/Assert-CiGate.ps1')) `
    'the validation-only boundary bypasses the typed gate policy'
Assert-Contract ($validationGate.Contains('-Stage Validation')) `
    'the validation-only boundary invokes the complete gate by mistake'
foreach ($job in @('select-shards') + $validationJobs) {
    Assert-Contract ($validationGate -match "(?m)^\s+- $([Regex]::Escape($job))\s*$") `
        "Validation Gate does not depend on validation job '$job'"
}

$partialCertificate = Get-JobBlock -WorkflowText $validation -Job 'certify-expensive-validation'
Assert-Contract ($partialCertificate.Contains("needs.validation-gate.result == 'success'")) `
    'validation-only evidence can be published before Validation Gate succeeds'
Assert-Contract ($partialCertificate.Contains('-Scope Validation')) `
    'validation-only evidence is minted with the wrong typed scope'
Assert-Contract ($partialCertificate.Contains('ci-expensive-validation-certificate-')) `
    'validation-only evidence is not published as a distinct artifact'

$validationCertificate = Get-JobBlock -WorkflowText $validation -Job 'certify-validation'
Assert-Contract ($validationCertificate.Contains("needs.ci-gate.result == 'success'")) `
    'complete validation evidence can be published before CI Gate succeeds'
Assert-Contract ($validationCertificate.Contains('-Scope Complete')) `
    'complete validation evidence is minted with the wrong typed scope'
Assert-Contract ($validationCertificate.Contains('ci-validation-certificate-')) `
    'complete validation evidence is not published as a distinct artifact'
Assert-Contract ($validationCertificateWriterText.Contains('enum CiValidationCertificateScope')) `
    'certificate scope is represented by strings instead of a closed enum'
Assert-Contract ($validationCertificateWriterText.Contains('requiresValidation = $CertificateRequiresValidation')) `
    'the certificate omits the runtime-validation decision'
Assert-Contract ($resolver.Contains('reused_requires_validation: ${{ steps.resolve.outputs.reused_requires_validation || steps.defaults.outputs.reused_requires_validation }}')) `
    'exact-tree resolver does not publish the reused validation scope'
Assert-Contract ($validationReuseResolverText.Contains('$requiresValidation = $true')) `
    'legacy certificates are not conservatively treated as full runtime validation'

$gate = Get-JobBlock -WorkflowText $validation -Job 'ci-gate'
foreach ($job in @('validation-gate', 'select-shards') + $expensiveJobs) {
    Assert-Contract ($gate -match "(?m)^\s+- $([Regex]::Escape($job))\s*$") `
        "CI Gate does not depend on expensive job '$job', so its failure cannot block validation"
}
$knownProblemLists = Get-JobBlock -WorkflowText $validation -Job 'known-problem-lists'
Assert-Contract ($gate -match '(?m)^\s+- known-problem-lists\s*$' -and
    $gate.Contains('-RequiresKnownProblems ''${{ github.event_name == ''pull_request'' }}''') -and
    $gate.Contains('-KnownProblemsResult ''${{ needs.known-problem-lists.result }}''')) `
    'CI Gate does not require the known-problem comparison on pull requests'
Assert-Contract ($knownProblemLists.Contains('runs-on: ubuntu-latest') -and
    $knownProblemLists.Contains("git show 'HEAD^1:tools/ModelDone/Compare-KnownProblems.ps1'")) `
    'the known-problem comparison must run on a hosted runner with the base commit''s rules'
$modelDone = Get-JobBlock -WorkflowText $validation -Job 'model-done'
Assert-Contract ($modelDone.Contains('runs-on: ubuntu-latest') -and
    $modelDone.Contains("git show 'HEAD^1:tools/ModelDone/Update-ModelRecords.ps1'") -and
    (Get-JobBlock -WorkflowText $validation -Job 'validation-gate').Contains('-RequiresModelDone ''${{ github.event_name == ''pull_request'' }}''') -and
    (Get-JobBlock -WorkflowText $validation -Job 'validation-gate').Contains('-ModelDoneResult ''${{ needs.model-done.result }}''')) `
    'the model records must be judged on a hosted runner, with the base commit''s rules, and reach the gate'
# This mention is what makes Select-Shards treat a records-only change as needing validation.
Assert-Contract ($modelDone.Contains("'verification/'")) 'a hand-edited record would skip the job that checks it'
Assert-Contract ($gate.Contains('./tools/TestImpact/Assert-CiGate.ps1')) `
    'the complete CI boundary bypasses the typed gate policy'
Assert-Contract ($gate.Contains('-ReuseScope ''${{ needs.validation-source.outputs.reuse_scope }}''')) `
    'CI Gate does not consume the typed reuse scope'
Assert-Contract ($ciGatePolicyText.Contains('enum CiValidationReuseScope')) `
    'CI Gate reuse control flow is represented by strings instead of a closed enum'
Assert-Contract ($ciGatePolicyText.Contains('([CiValidationReuseScope]::Validation)')) `
    'CI Gate has no validation-only reuse mode'
Assert-Contract (-not $ciGatePolicyText.Contains("Add-RequiredSuccess `$requirements 'codeql'") -and
    -not $ciGatePolicyText.Contains('CodeQLResult')) `
    'CI Gate requires CodeQL, which no longer runs in the workflow it judges'
# SonarCloud is advisory: the gate reports it but must never require it, or its unfinished
# analysis blocks every merge again.
Assert-Contract (-not $ciGatePolicyText.Contains("Add-RequiredSuccess `$requirements 'sonarcloud'")) `
    'CI Gate requires SonarCloud, whose analysis does not finish on pull requests'
Assert-Contract ($ciGatePolicyText.Contains('Advisory (not required): sonarcloud')) `
    'CI Gate no longer reports the advisory SonarCloud result'

# SonarCloud Analysis may still be a required repository status. Its job must succeed cheaply for a
# non-runtime change and for every non-nightly event, and no setup, cache, download, restore,
# scanner, or build step may execute there.
$sonarJob = Get-JobBlock -WorkflowText $validation -Job 'sonarcloud'
$sonarSkipReport = Get-StepBlock -JobBlock $sonarJob -Step 'Report skipped analysis'
Assert-Contract ($sonarSkipReport.Contains('if: ${{ !fromJSON(env.SONAR_ANALYZE) }}')) `
    'the SonarCloud status has no lightweight success path when analysis is skipped'
foreach ($stepName in @(
    'Set up JDK 17', 'Checkout code', 'Setup .NET 10.0', 'Cache NuGet packages',
    'Set up pinned Tensors validation feed', 'Cache SonarCloud packages', 'Cache SonarCloud scanner', 'Install SonarCloud scanner',
    'Download current-run coverage artifacts', 'Restore dependencies', 'Begin SonarCloud analysis',
    'Build source generator first', 'Build (Release)', 'End SonarCloud analysis'
)) {
    $step = Get-StepBlock -JobBlock $sonarJob -Step $stepName
    Assert-Contract ($step.Contains('fromJSON(env.SONAR_ANALYZE')) `
        "SonarCloud step '$stepName' can run for a non-runtime change or outside the nightly run"
}
# Every Sonar step except the skip report must carry the analysis gate, so a step added later cannot
# run in the skipped-analysis path. Run 45309453002 ran the local Tensors feed action there without a
# checkout and failed the job.
foreach ($stepHeader in [Regex]::Matches($sonarJob, '(?m)^      - name: (?<name>[^\r\n]+?)\s*\r?$')) {
    $stepName = $stepHeader.Groups['name'].Value
    if ($stepName -ceq 'Report skipped analysis') { continue }
    $step = Get-StepBlock -JobBlock $sonarJob -Step $stepName
    Assert-Contract ([Regex]::IsMatch($step, '(?m)^        if: .*fromJSON\(env\.SONAR_ANALYZE\)')) `
        "SonarCloud step '$stepName' runs in the skipped-analysis path"
}
# A local action (uses: ./...) is read from the checkout. In every job, a step that uses one must carry
# the checkout step's condition, or the action is missing whenever that checkout is skipped.
foreach ($jobHeader in [Regex]::Matches($validation, '(?m)^  (?<job>[A-Za-z0-9_-]+):\s*\r?$')) {
    $jobName = $jobHeader.Groups['job'].Value
    $jobBlock = Get-JobBlock -WorkflowText $validation -Job $jobName
    foreach ($localStep in [Regex]::Matches($jobBlock,
            '(?ms)^      - name: (?<name>[^\r\n]+?)\s*\r?\n(?:(?!^      - ).)*?^        uses: \./')) {
        $checkout = [Regex]::Match($jobBlock.Substring(0, $localStep.Index),
            '(?ms)^      - name: [^\r\n]+\r?\n(?:(?!^      - ).)*?^        uses: actions/checkout@(?:(?!^      - ).)*', 'RightToLeft')
        $checkoutIf = [Regex]::Match($checkout.Value, '(?m)^        if: (?<cond>[^\r\n]+?)\s*\r?$')
        if (-not $checkoutIf.Success) { continue }
        $condition = $checkoutIf.Groups['cond'].Value -replace '^\$\{\{\s*|\s*\}\}$', ''
        $stepBlock = Get-StepBlock -JobBlock $jobBlock -Step $localStep.Groups['name'].Value
        Assert-Contract ($stepBlock.Contains($condition)) `
            "job '$jobName' step '$($localStep.Groups['name'].Value)' uses a local action without its checkout condition '$condition'"
    }
}
# actions/download-artifact extracts a lone pattern match into `path` itself rather than path/<name>,
# so a run with one shard, attempt or slice recorded its only result as Missing (run 45309453002).
# Every unmerged pattern download must be followed directly by the restore step for the same root,
# pattern, source run and condition.
$restoreScriptPath = Join-Path $PSScriptRoot 'Restore-ArtifactFolders.ps1'
Assert-Contract (Test-Path -LiteralPath $restoreScriptPath -PathType Leaf) 'Restore-ArtifactFolders.ps1 is missing'
$unmergedPatternDownloads = 0
foreach ($jobHeader in [Regex]::Matches($validation, '(?m)^  (?<job>[A-Za-z0-9_-]+):\s*\r?$')) {
    $jobName = $jobHeader.Groups['job'].Value
    $jobBlock = Get-JobBlock -WorkflowText $validation -Job $jobName
    $steps = @([Regex]::Matches($jobBlock, '(?ms)^      - .*?(?=^      - |\z)') | ForEach-Object Value)
    for ($index = 0; $index -lt $steps.Count; $index++) {
        $step = $steps[$index]
        if (-not $step.Contains('uses: actions/download-artifact@')) { continue }
        $patternLine = [Regex]::Match($step, '(?m)^          pattern: (?<value>[^\r\n]+?)\s*\r?$')
        if (-not $patternLine.Success -or [Regex]::IsMatch($step, '(?m)^          merge-multiple: true\s*\r?$')) { continue }
        $unmergedPatternDownloads++
        $stepName = [Regex]::Match($step, '(?m)^      - name: (?<name>[^\r\n]+?)\s*\r?$').Groups['name'].Value
        $path = [Regex]::Match($step, '(?m)^          path: (?<value>[^\r\n]+?)\s*\r?$').Groups['value'].Value
        $runIdLine = [Regex]::Match($step, '(?m)^          run-id: (?<value>[^\r\n]+?)\s*\r?$')
        $runId = if ($runIdLine.Success) { $runIdLine.Groups['value'].Value } else { '${{ github.run_id }}' }
        $condition = [Regex]::Match($step, '(?m)^        if: [^\r\n]+?\s*\r?$').Value.Trim()
        $restore = if ($index + 1 -lt $steps.Count) { $steps[$index + 1] } else { '' }
        Assert-Contract ($restore.Contains("./tools/TestImpact/Restore-ArtifactFolders.ps1 -Root '$path' -Pattern '$($patternLine.Groups['value'].Value)'") -and
            $restore.Contains("ARTIFACT_RUN_ID: $runId") -and $restore.Contains('GH_TOKEN: ${{ github.token }}') -and
            [Regex]::Match($restore, '(?m)^        if: [^\r\n]+?\s*\r?$').Value.Trim() -ceq $condition) `
            "job '$jobName' step '$stepName' downloads a pattern unmerged without restoring a lone artifact's folder for '$path'"
    }
}
Assert-Contract ($unmergedPatternDownloads -ge 10) "only $unmergedPatternDownloads unmerged pattern downloads were found; the contract no longer sees the workflow's downloads"
# The Sonar build must compile each project once for net10.0. The whole-solution build compiled the
# library and tests for three frameworks under analyzers and never finished inside the job limit, and a
# build per project recompiled the main library under Sonar for every project referencing it (run
# 41643755098 hit the job limit). Every solution project is checked for net10.0, and the net10.0 ones
# are built together through one generated solution filter.
$sonarBuild = Get-StepBlock -JobBlock $sonarJob -Step 'Build (Release)'
Assert-Contract ($sonarBuild.Contains('dotnet sln AiDotNet.sln list') -and
        $sonarBuild.Contains('$net10 += $project') -and
        $sonarBuild.Contains("solution = @{ path = 'AiDotNet.sln'; projects = `$net10 }") -and
        $sonarBuild.Contains('dotnet build $filter -c Release --no-restore -m:2 -f net10.0') -and
        -not [Regex]::IsMatch($sonarBuild, 'dotnet build\s+["'']?\$project\b')) `
    'the Sonar build is not one net10.0 compile of the solution projects through a solution filter'
Assert-Contract (-not [Regex]::IsMatch($sonarBuild, '(?m)^\s*(run:\s*)?dotnet build -c Release')) `
    'the Sonar build compiles the whole solution for every target framework again'
Assert-Contract ($sonarBuild.Contains('and not net10.0; decide how Sonar should analyse it')) `
    'a project that stops targeting net10.0 can silently drop out of Sonar analysis'
$certifiedCoverage = Get-StepBlock -JobBlock $sonarJob -Step 'Download certified coverage artifacts'
Assert-Contract ($certifiedCoverage.Contains("needs.validation-source.outputs.reuse == 'true'")) `
    'a quality-only landed run cannot consume the certified PR coverage'
Assert-Contract ($certifiedCoverage.Contains('run-id: ${{ needs.validation-source.outputs.run_id }}')) `
    'certified coverage download is not bound to the evidence source run'

# A repository variable left the shipped feature permanently in shadow mode. Certification is the
# authorization boundary now; no second switch may silently restore the full matrix.
Assert-Contract (-not $validation.Contains('TEST_IMPACT_MODE')) `
    'TEST_IMPACT_MODE shadow/enforce switching is still present'
Assert-Contract ($certifiedMapResolverText.Contains('--name certified-shard-map')) `
    'PR selection does not consume a certified map artifact'
Assert-Contract ($validation.Contains('candidate-shard-map')) `
    'coverage audit runs do not consume an explicit candidate map artifact'
Assert-Contract (
    $validation -match '(?s)if \[ "\$FORCE_COVERAGE" = ''true'' \].*?--name candidate-shard-map.*?else' -and
    $certifiedMapResolverText.Contains('--name certified-shard-map')) `
    'candidate and certified artifacts are not separated at the execution boundary'

# Only an explicit audited miss or an unclassified failure revokes older positive evidence.
# Cancellation and a typed zero-miss/no-reduction result are neutral, so queue cleanup cannot
# silently disable selective CI across the repository.
Assert-Contract ($mapDownload.Contains('./tools/TestImpact/Resolve-CertifiedShardMap.ps1')) `
    'PR selection bypasses the executable certified-map resolver'
Assert-Contract ($mapDownload.Contains('-ResultFile map-resolution.json')) `
    'PR selection does not consume the resolver decision explicitly'
Assert-Contract ($mapDownload.Contains('-MapBranch "$MAP_BRANCH"')) `
    'proof-branch PRs cannot resolve a certified map from their own target branch'
Assert-Contract ($validation.Contains('./tools/TestImpact/Resolve-CertifiedShardMap.ps1 -SelfTest')) `
    'the certified-map revocation policy is not executed against its adversarial fixtures'
Assert-Contract ($certifiedMapResolverText.Contains('enum ShardMapAuditDisposition')) `
    'map audit disposition is represented by strings instead of a closed enum'
Assert-Contract ($certifiedMapResolverText.Contains('([ShardMapAuditDisposition]::RevokedMiss)')) `
    'an explicit audited selection miss does not revoke older evidence'
Assert-Contract ($certifiedMapResolverText.Contains("if (`$candidate.Conclusion -ceq 'cancelled') { continue }")) `
    'a cancelled maintenance run can still revoke older positive evidence'
Assert-Contract ($certifiedMapResolverText.Contains('UnclassifiedFailure')) `
    'an old failed audit without typed evidence does not fail closed'

# The map builder publishes a candidate separately from its certificate. Historical replay is
# preferred; typed FreshCoverage is limited to bootstrap/no-reduction re-seeding and cannot hide a
# historical miss. Reusing one artifact name for both states recreates the unproven-rollout bug.
Assert-Contract ($map.Contains('name: candidate-shard-map')) `
    'map workflow does not publish candidate-shard-map'
Assert-Contract ($map.Contains('name: certified-shard-map')) `
    'map workflow does not publish certified-shard-map'
Assert-Contract ($map.Contains('name: shard-map-audit-decision')) `
    'map workflow does not publish the typed audit disposition'
Assert-Contract ($map.Contains("always() && steps.source.outputs.found == 'true' && hashFiles('map-audit-decision.json') != ''")) `
    'map workflow cannot publish revocation evidence after a miss fails the audit step'
Assert-Contract ($map.Contains('certification.json')) `
    'certified map artifact has no provenance record'
Assert-Contract ($map.Contains('./tools/TestImpact/Measure-SelectionMiss.ps1 -SelfTest')) `
    'map certification can run without first proving that skipped failures are detected'
Assert-Contract ($map.Contains('./tools/TestImpact/New-ShardMapCertificate.ps1 -SelfTest')) `
    'the shipping certification policy is not tested before use'
Assert-Contract ($map.Contains('./tools/TestImpact/Test-ValidationReuseModes.ps1')) `
    'the map workflow does not exercise post-merge certificate modes'
Assert-Contract ($map.Contains('found=false')) `
    'automatic no-source bootstrap is still represented as a workflow failure'
Assert-Contract ($map.Contains('[ "$conclusion" != ''cancelled'' ]')) `
    'a cancelled workflow with a fully completed shard matrix cannot be harvested'
Assert-Contract ($map.Contains('.status == "completed" and (.conclusion == "success" or .conclusion == "failure")')) `
    'cancelled coverage workflows are accepted without proving every shard independently completed'
Assert-Contract ($map.Contains("candidate_ready: `${{ steps.source.outputs.found }}")) `
    'map workflow does not expose whether this invocation produced a candidate'
Assert-Contract ($map.Contains("if: steps.audit.outputs.certified == 'true'")) `
    'certified artifact upload is not gated by the audit decision'
$mapBuildJob = Get-JobBlock -WorkflowText $map -Job 'build-map'
$auditStep = Get-StepBlock -JobBlock $mapBuildJob -Step 'Audit selection against the source run'
$certificateInvocation = "& (Join-Path `$auditTools 'New-ShardMapCertificate.ps1')"
Assert-Contract ($auditStep.Contains($certificateInvocation)) `
    'the workflow does not execute the tested certification policy'
Assert-Contract ($auditStep.Contains('-Basis HistoricalReplay')) `
    'the map lifecycle lost its non-circular historical replay path'
Assert-Contract ($auditStep.Contains('-Basis FreshCoverage')) `
    'a complete fresh coverage map cannot break a bootstrap/no-reduction deadlock'
Assert-Contract ($mapCertificateText.Contains('enum ShardMapCertificationBasis')) `
    'map certification basis is represented by strings instead of a closed enum'
Assert-Contract ($auditStep.Contains('-MapFile shard-map.json')) `
    'fresh coverage certification does not audit the candidate map that was just measured'
Assert-Contract ($auditStep.Contains('-CurrentChangeBaseSha $sourceSha')) `
    'historically merged selector-control changes still wedge every later selection audit'
Assert-Contract ($auditStep.Contains('-ShardManifestFile $auditManifest') -and
        $auditStep.Contains("yq -o=json -I=0 '.shard' .github/test-shards.yml")) `
    'the nightly audit does not replay test-source routing, so its misses are never measured'
Assert-Contract ($auditStep.Contains('if ([int] $historicalDecision.missCount -gt 0)')) `
    'a historical selection miss can be hidden by fresh-coverage fallback'
Assert-Contract ($auditStep.Contains('(-not $certified -and $auditExit -eq 0)')) `
    'fresh-coverage fallback can run after a historical miss failed the audit'
Assert-Contract ($auditStep.Contains('-CandidateMapRunId ([long] $env:GITHUB_RUN_ID)')) `
    'fresh coverage evidence is not bound to the run that published its candidate map'
Assert-Contract ($map -match "if \[ '.*needs\.build-map\.result.*' = 'success' \] && \[ '.*candidate_ready.*' = 'true' \]") `
    'coverage dispatch can cite the current map run when no candidate was produced'

# coverage-run has no checkout by design. Every gh command in that job must therefore identify the
# repository explicitly instead of asking git to infer it from a nonexistent worktree.
$coverageRun = Get-JobBlock -WorkflowText $map -Job 'coverage-run'
$runListCommands = @(Get-ContinuedShellCommand -Text $coverageRun -CommandPattern `
    '^\s*(?:[A-Za-z_][A-Za-z0-9_]*=\$\()?gh run list\b')
Assert-Contract ($runListCommands.Count -ge 2) `
    'coverage-run no longer performs both source and in-flight run lookups'
foreach ($command in $runListCommands) {
    Assert-Contract ($command.Contains('--repo "$GITHUB_REPOSITORY"')) `
        "coverage-run has an unscoped gh run list command: $command"
}

$workflowRunCommands = @(Get-ContinuedShellCommand -Text $coverageRun -CommandPattern `
    '^\s*gh workflow run\b')
Assert-Contract ($workflowRunCommands.Count -ge 2) `
    'coverage-run no longer covers both mapped and bootstrap dispatches'
foreach ($command in $workflowRunCommands) {
    Assert-Contract ($command.Contains('--repo "$GITHUB_REPOSITORY"')) `
        "coverage-run has an unscoped gh workflow run command: $command"
}

$apiCommands = @(Get-ContinuedShellCommand -Text $coverageRun -CommandPattern `
    '^\s*(?:[A-Za-z_][A-Za-z0-9_]*=\$\()?gh api\b')
Assert-Contract ($apiCommands.Count -ge 1) `
    'coverage-run no longer validates candidate artifact availability'
foreach ($command in $apiCommands) {
    Assert-Contract ($command.Contains('repos/${GITHUB_REPOSITORY}/')) `
        "coverage-run has a gh api command without an explicit repository endpoint: $command"
}

# MAP FRESHNESS. One coverage-everywhere run a week is the map's only source. Each failure below
# is a way a single lost run left the map stale, or unbuildable, until the following weekend.
$buildFallbackJob = Get-JobBlock -WorkflowText $validation -Job 'build-hosted-fallback'
$buildFallbackHeader = Get-JobHeader -JobBlock $buildFallbackJob
Assert-Contract ([bool] $buildFallbackHeader -and
    $buildFallbackHeader.Contains('runs-on: ubuntu-latest') -and
    (Test-JobDependency -JobHeader $buildFallbackHeader -Dependency 'build')) `
    'build-hosted-fallback is missing or no longer runs on ubuntu-latest after build'
$buildCanceller = Get-JobBlock -WorkflowText $validation -Job 'cancel-after-build-failure'
Assert-Contract ($buildCanceller.Contains('build-hosted-fallback') -and
    $buildCanceller.Contains("needs.build-hosted-fallback.result != 'success'")) `
    'cancel-after-build-failure cancels the run before build-hosted-fallback can recover'

$compatCanceller = Get-JobBlock -WorkflowText $validation -Job 'cancel-after-compat-build-failure'
Assert-Contract ($compatCanceller -match "(?m)^    if: \`$\{\{ always\(\) && (?:\(needs\.build-compat\.result == 'failure' \|\| needs\.build-compat\.result == 'cancelled'\)|needs\.build-compat\.result == 'failure')(?: && needs\.build-compat-hosted-fallback\.result != 'success')? && !inputs\.collect_coverage_everywhere \}\}\s*$") `
    'a compat build failure cancels the coverage-everywhere shard matrix that feeds the map'
$shardJobHeader = Get-JobHeader -JobBlock (Get-JobBlock -WorkflowText $validation -Job 'test-net10-sharded')
$shardNeeds = [regex]::Match($shardJobHeader, '(?m)^    needs: \[(?<needs>[^\]]*)\]\s*$')
# The matrix may wait for the compat build (so an ordinary run never starts shards a red compat build
# will throw away), but only if its own condition still lets a coverage-everywhere run proceed past a
# compat failure: without !cancelled() a failed need skips the job before the condition is read.
$shardIf = [regex]::Match($shardJobHeader, '(?m)^    if:[^
]+').Value
$waitsForCompat = $shardNeeds.Success -and
    @($shardNeeds.Groups['needs'].Value -split ',' | ForEach-Object { $_.Trim() }) -ccontains 'build-compat'
Assert-Contract ($shardNeeds.Success -and (-not $waitsForCompat -or (
        $shardIf.Contains('!cancelled()') -and
        ($shardIf.Contains("needs.build.result == 'success'") -or
         $shardIf.Contains("!(needs.build.result != 'success' && needs.build-hosted-fallback.result != 'success')")) -and
        ($shardIf.Contains("!(needs.build-compat.result == 'failure' && !inputs.collect_coverage_everywhere)") -or
         $shardIf.Contains("!(needs.build-compat.result == 'failure' && needs.build-compat-hosted-fallback.result != 'success' && !inputs.collect_coverage_everywhere)"))))) `
    'the shard matrix depends on the compat build, so a coverage run can no longer outlive its failure'

# The source must outlive more than one weekly cycle, or a single lost run leaves nothing to rebuild from.
$coverageSourceUploads = @(
    @{ Job = 'select-shards'; Step = 'Upload carried digests' },
    @{ Job = 'select-shards'; Step = 'Upload coverage-source marker' },
    @{ Job = 'test-net10-sharded'; Step = 'Upload test-impact digest' }
)
foreach ($upload in $coverageSourceUploads) {
    $uploadStep = Get-StepBlock -JobBlock (Get-JobBlock -WorkflowText $validation -Job $upload.Job) -Step $upload.Step
    $retention = [regex]::Match($uploadStep,
        '(?m)^          retention-days: (?:(?<days>\d+)|\$\{\{ inputs\.collect_coverage_everywhere && (?<days>\d+) \|\| (?:\(.+\) \|\| )?\d+ \}\})\s*$')
    Assert-Contract ($retention.Success -and [int] $retention.Groups['days'].Value -ge 21) `
        "'$($upload.Step)' keeps a coverage-everywhere source for less than three weekly cycles"
}

# The map workflow runs on every master push, so the resolver's window is counted in merges.
$resolverWindow = [regex]::Match($certifiedMapResolverText, '--status completed --limit (?<limit>\d+) ')
Assert-Contract ($resolverWindow.Success -and [int] $resolverWindow.Groups['limit'].Value -ge 60) `
    'the certified map resolver looks back fewer than 60 map runs, so a few merges without a harvestable source hide the last certified map'

Assert-Contract ($map.Contains('source_run_id: ${{ steps.source.outputs.run_id }}')) `
    'the map build no longer reports which coverage run it harvested'
$coverageRunHeader = Get-JobHeader -JobBlock $coverageRun
Assert-Contract (-not $coverageRunHeader.Contains("github.event.schedule != '0 0 * * 0'")) `
    'the Sunday schedule can never dispatch, so a lost Saturday coverage run is not retried for a week'
Assert-Contract ($coverageRunHeader.Contains("github.event_name != 'push'")) `
    'a merge can dispatch the instrumented matrix'
$sundayGate = $coverageRun.IndexOf('if [ "$EVENT_SCHEDULE" = ''0 0 * * 0'' ]; then', [StringComparison]::Ordinal)
$firstDispatch = $coverageRun.IndexOf('gh workflow run sonarcloud.yml', [StringComparison]::Ordinal)
Assert-Contract ($sundayGate -ge 0 -and $firstDispatch -gt $sundayGate) `
    'the Sunday schedule dispatches a second weekly run instead of only a retry'
Assert-Contract ($coverageRun.Contains('SOURCE_RUN_ID: ${{ needs.build-map.outputs.source_run_id }}') -and
        $coverageRun.Contains("date -u -d '2 days ago' +%s") -and
        $coverageRun.Contains('if [ "$fresh" = ''true'' ]; then')) `
    'the Sunday retry is not decided by the age of the harvested coverage run'
Assert-Contract ($map.Contains("- cron: '0 0 * * 6'") -and $map.Contains("- cron: '0 0 * * 0'")) `
    'the Saturday dispatch or the Sunday harvest-and-retry schedule is gone'

# NIGHTLY AUXILIARY WORKLOADS. The census, samples and docs wiki are not pull-request work: a PR's
# runner time goes to the tests its change can affect. Each failure below is a way one of them
# could come back onto every pull request, or silently stop running at all.
$selectShardsJob = Get-JobBlock -WorkflowText $validation -Job 'select-shards'
foreach ($output in 'census_mode', 'census_scope', 'run_samples', 'run_docs_wiki') {
    Assert-Contract (-not $selectShardsJob.Contains("${output}:")) `
        "select-shards still publishes the pull-request auxiliary decision '$output'"
}
foreach ($auxiliary in '.github/workflows/model-performance-census.yml', '.github/workflows/samples.yml', '.github/workflows/docs-wiki.yml') {
    Assert-Contract (-not $validation.Contains("uses: ./$auxiliary")) `
        "the validation pipeline still calls $auxiliary"
    $called = Get-Content -LiteralPath $auxiliary -Raw
    $triggers = [Regex]::Match($called, '(?ms)^on:\s*\r?\n(?<body>.*?)(?=^\S)').Groups['body'].Value
    Assert-Contract ([bool] $triggers) "$auxiliary has no parsable on: block"
    Assert-Contract (-not ($triggers -match '(?m)^  pull_request')) "$auxiliary triggers on pull requests"
    Assert-Contract ($triggers -match "(?m)^  schedule:\s*\r?\n\s+- cron: '[^']+'") "$auxiliary has no nightly schedule, so it would never run"
}

$census = Get-Content -LiteralPath '.github/workflows/model-performance-census.yml' -Raw
$censusShardJob = Get-JobBlock -WorkflowText $census -Job 'census'
Assert-Contract ($censusShardJob.Contains('shard: ${{ fromJSON(needs.prepare.outputs.matrix) }}') -and
        $censusShardJob.Contains('-ShardCount ${{ needs.prepare.outputs.shard_count }}')) `
    'the census matrix is not sized by the scoped inventory, so shards and hash partitions disagree'
Assert-Contract ($censusShardJob.Contains("if: needs.prepare.outputs.count != '0'")) `
    'a scope owning no fixture still starts census shards'
$censusPrepare = Get-JobBlock -WorkflowText $census -Job 'prepare'
Assert-Contract ($censusPrepare.Contains('./tools/ModelPerfProbe/Select-CensusFixtures.ps1 @selectArguments') -and
        $censusPrepare.Contains('Scope = $env:CENSUS_SCOPE')) `
    'the census prepares its inventory without applying the pull request scope'
Assert-Contract ($censusPrepare.Contains("-Destination 'artifacts/model-performance/test-bundle/test-list.txt'") -and
        $censusPrepare.Contains("'artifacts/model-performance/inventory/test-list.txt'")) `
    'the shards or the verifier read a different inventory than the scoped one'

# ROLLING MAP: WITH THE FLAG OFF, NOTHING CHANGES. Repository variable TEST_IMPACT_ROLLING_MAP is unset by
# default. These hold the workflow to that: every rolling step is skipped, the Select step reads the rolling
# tooling only behind its mode, the selection file handed to the matrix is the weekly map's, and the list of
# shards to instrument is empty - which Test-RollingShardMap.ps1 proves leaves Invoke-Shard.ps1's coverage
# decision, for every shard kind and event, exactly the rule it was.
$rollingFlag = "(vars.TEST_IMPACT_ROLLING_MAP == 'shadow' || vars.TEST_IMPACT_ROLLING_MAP == 'on')"
$rollingMarkers = @('rolling-shard-map', 'rolling-source', 'rolling-shadow-outcome', 'Invoke-RollingSelection', 'New-RollingShardMap',
    'Select-RollingCoverageShards')
# The steps allowed to mention the rolling map without being skipped by the flag: they only carry values that
# are empty when it is off, and each is checked below.
$rollingUnguarded = @('Select', 'Upload shard selection report')
$rollingSteps = 0
foreach ($workflowText in $validation, $map) {
    foreach ($step in [regex]::Matches($workflowText, '(?ms)^      - name: (?<name>[^\r\n]+)\r?\n.*?(?=^      - [A-Za-z0-9_-]+:|^  [A-Za-z0-9_-]+:\s*\r?\n|\z)')) {
        $body = $step.Value
        if (@($rollingMarkers | Where-Object { $body.Contains($_) }).Count -eq 0) { continue }
        $name = $step.Groups['name'].Value.Trim()
        if ($name -cin $rollingUnguarded) { continue }
        $rollingSteps++
        $condition = [regex]::Match($body, '(?m)^        if: (?<if>.+)$').Groups['if'].Value
        Assert-Contract ($condition.Contains($rollingFlag)) "step '$name' touches the rolling map but is not skipped when TEST_IMPACT_ROLLING_MAP is off"
        Assert-Contract ($body -match '(?m)^        continue-on-error: true\s*$') "step '$name' is part of the rolling map and can fail its job"
    }
}
Assert-Contract ($rollingSteps -eq 6) "expected 6 flag-guarded rolling steps across the two workflows, found $rollingSteps"
Assert-Contract ($selectStep.Contains('TEST_IMPACT_ROLLING_MAP: ${{ vars.TEST_IMPACT_ROLLING_MAP }}')) 'the Select step does not read the rolling-map flag from the repository variable'

# The mode, evaluated exactly as the step computes it: anything but shadow and on is off.
$modeBlock = [regex]::Match($selectStep, '(?ms)^          \$rollingMode = ''off''\r?\n.*?^          \}\r?\n')
Assert-Contract $modeBlock.Success 'the Select step does not compute the rolling mode in one block'
if ($modeBlock.Success) {
    $savedRollingFlag = $env:TEST_IMPACT_ROLLING_MAP
    try {
        foreach ($case in @(@{ Value = $null; Mode = 'off' }, @{ Value = ''; Mode = 'off' }, @{ Value = ' '; Mode = 'off' }, @{ Value = 'off'; Mode = 'off' },
                @{ Value = 'true'; Mode = 'off' }, @{ Value = 'shadow'; Mode = 'shadow' }, @{ Value = 'On'; Mode = 'on' })) {
            $env:TEST_IMPACT_ROLLING_MAP = $case.Value
            $computed = & ([scriptblock]::Create($modeBlock.Value + "`n`$rollingMode"))
            Assert-Contract ([string] $computed -ceq $case.Mode) "TEST_IMPACT_ROLLING_MAP='$($case.Value)' is read by the Select step as '$computed', not '$($case.Mode)'"
        }
    }
    finally { $env:TEST_IMPACT_ROLLING_MAP = $savedRollingFlag }
}
# Between the weekly map's selector call and the parse of its output there is the guarded rolling block and
# nothing else, and it sits inside the certified-map branch: no certified anchor, no rolling selection.
Assert-Contract ($selectStep -match '(?s)-OutFile selection\.json\r?\n\s+if \(\$LASTEXITCODE -ne 0\) \{ throw "shard selector exited \$LASTEXITCODE" \}\r?\n\s+if \(\$rollingMode -ne ''off''\) \{.*?Invoke-RollingSelection\.ps1.*?\r?\n                \}\r?\n\s+\$result = Get-Content selection\.json -Raw \| ConvertFrom-Json') `
    'the rolling selection is not confined to one guarded block between the weekly map''s selector call and the parse of selection.json'
Assert-Contract ([regex]::Matches($selectStep, 'Invoke-RollingSelection\.ps1').Count -eq 1 -and
        $selectStep.IndexOf('elseif ($mapCertified) {') -lt $selectStep.IndexOf('Invoke-RollingSelection.ps1') -and
        $selectStep.IndexOf('Invoke-RollingSelection.ps1') -lt $selectStep.IndexOf("Write-Host '::warning::no certified shard map - running the full matrix'")) `
    'the rolling selection can run without a certified weekly map to fall back to'
Assert-Contract ($selectStep.Contains('-AnchorMapFile map/shard-map.json -AnchorRunId ([long] $env:MAP_RUN_ID)') -and
        $selectStep.Contains('-RollingDirectory rolling-map -AnchorSelectionFile selection.json')) `
    'the rolling selection is not bound to the certified map run the resolver returned'
$rollingDownload = Get-StepBlock -JobBlock $selectorJob -Step 'Download the rolling shard map'
Assert-Contract ($rollingDownload.Contains('gh run download "$MAP_RUN_ID"') -and $rollingDownload.Contains('MAP_RUN_ID: ${{ steps.map.outputs.run_id }}') -and
        $rollingDownload.Contains("steps.map.outputs.kind == 'certified'")) `
    'the rolling map is not fetched from exactly the run that certified the weekly map in use'

# The nightly's list of shards to instrument, evaluated as written: empty with the flag off on every event,
# and empty on every event but the schedule whatever the flag says.
$rollingBlock = [regex]::Match($selectStep, '(?ms)^          \$rollingCoverage = @\(\)\r?\n.*?^          "coverage_rolling=[^\r\n]+\r?\n\s+Out-File[^\r\n]+\r?\n')
Assert-Contract $rollingBlock.Success 'the Select step does not emit coverage_rolling from one block'
if ($rollingBlock.Success) {
    $savedRollingEnvironment = @{ Event = $env:GITHUB_EVENT_NAME; Output = $env:GITHUB_OUTPUT; Everywhere = $env:COLLECT_COVERAGE_EVERYWHERE; Summary = $env:GITHUB_STEP_SUMMARY }
    $rollingOutput = Join-Path ([IO.Path]::GetTempPath()) "rolling-contract-$PID.txt"
    try {
        $env:GITHUB_OUTPUT = $rollingOutput
        $env:GITHUB_STEP_SUMMARY = "$rollingOutput.summary"
        foreach ($case in @(
            @{ Mode = 'off'; Event = 'schedule' }, @{ Mode = 'off'; Event = 'pull_request' }, @{ Mode = 'off'; Event = 'push' }, @{ Mode = 'off'; Event = 'workflow_dispatch' },
            @{ Mode = 'shadow'; Event = 'pull_request' }, @{ Mode = 'on'; Event = 'push' }, @{ Mode = 'on'; Event = 'workflow_dispatch' }, @{ Mode = 'on'; Event = 'merge_group' },
            # On the schedule with the flag on but nothing to refresh, the block fails closed to an empty list.
            @{ Mode = 'on'; Event = 'schedule' }
        )) {
            Remove-Item -LiteralPath $rollingOutput -ErrorAction SilentlyContinue
            $env:GITHUB_EVENT_NAME = $case.Event
            $env:COLLECT_COVERAGE_EVERYWHERE = ''
            $rollingMode = $case.Mode
            $selectorTrusted = $true
            $mapCertified = $false
            & ([scriptblock]::Create($rollingBlock.Value)) 6>$null
            $emitted = if (Test-Path -LiteralPath $rollingOutput) { (Get-Content -LiteralPath $rollingOutput -Raw).Trim() } else { '' }
            Assert-Contract ($emitted -ceq 'coverage_rolling=[]') "with the rolling map '$($case.Mode)' on a '$($case.Event)' event the Select step emitted '$emitted', not an empty instrumentation list"
        }
    }
    finally {
        Remove-Item -LiteralPath $rollingOutput, "$rollingOutput.summary" -ErrorAction SilentlyContinue
        $env:GITHUB_EVENT_NAME = $savedRollingEnvironment.Event; $env:GITHUB_OUTPUT = $savedRollingEnvironment.Output
        $env:COLLECT_COVERAGE_EVERYWHERE = $savedRollingEnvironment.Everywhere; $env:GITHUB_STEP_SUMMARY = $savedRollingEnvironment.Summary
    }
}
$selectorOutputs = [regex]::Match($selectorJob, '(?ms)^    outputs:\r?\n.*?^    steps:').Value
Assert-Contract ($selectorOutputs.Contains('coverage_rolling: ${{ steps.select.outputs.coverage_rolling }}')) 'select-shards does not publish coverage_rolling'
# The test job: an empty list makes the timeout's middle term false, so the expression is the one it was; and
# the list reaches Invoke-Shard.ps1, which instruments nothing extra for an empty one.
Assert-Contract ($shardJobHeader.Contains("timeout-minutes: `${{ inputs.collect_coverage_everywhere && 90 || (contains(fromJSON(needs.select-shards.outputs.coverage_rolling || '[]'), matrix.shard.name) && 90) || matrix.shard.timeout || 60 }}")) `
    'the shard job''s timeout is not the previous expression with one term that is false for an empty rolling list'
Assert-Contract ($testConsumer.Contains('COVERAGE_ROLLING: ${{ needs.select-shards.outputs.coverage_rolling }}')) 'the shard job does not receive the rolling instrumentation list'
$rollingShardScript = Get-Content -LiteralPath '.github/scripts/Get-ShardCoveragePolicy.ps1' -Raw
Assert-Contract ($rollingShardScript -match '(?s)\$rollingCoverage = \$false\r?\n\s*if \(\$RollingJson -and -not \$forcedCoverageRun -and -not \$measuresTiming -and\r?\n\s+"\$\(\$EventName\)" -eq ''schedule''\)') `
    'Invoke-Shard.ps1 can instrument for the rolling map outside a scheduled run, on a timing shard, or without a list'
Assert-Contract ($testConsumer.Contains('. "$PSScriptRoot/Get-ShardCoveragePolicy.ps1"') -and
    $testConsumer.Contains('$policy = Get-ShardCoveragePolicy -ShardName $shardName') -and
    $testConsumer.Contains('$collectCoverage = $policy.CollectCoverage')) `
    'the executed shard does not consume the shared coverage policy it publishes in attempt evidence'
$rollingDigestUpload = Get-StepBlock -JobBlock (Get-JobBlock -WorkflowText $validation -Job 'test-net10-sharded') -Step 'Upload test-impact digest'
Assert-Contract ($rollingDigestUpload.Contains("retention-days: `${{ inputs.collect_coverage_everywhere && 30 || (github.event_name == 'schedule' && $rollingFlag && 14) || 7 }}")) `
    'digest retention is not the previous expression with one term that is false when the rolling map is off'
# The map workflow builds the rolling map only on top of a map it has just certified, and uploads it from the same run.
$rollingBuild = Get-StepBlock -JobBlock (Get-JobBlock -WorkflowText $map -Job 'build-map') -Step 'Build the rolling map'
Assert-Contract ($rollingBuild.Contains("if: `${{ steps.audit.outputs.certified == 'true' && $rollingFlag }}") -and
        $rollingBuild.Contains('-AnchorRunId ([long] $env:GITHUB_RUN_ID)') -and
        $rollingBuild.Contains('-AnchorMapFile certified-map/shard-map.json -AnchorCertificateFile certified-map/certification.json') -and
        $map.IndexOf('- name: Upload certified map') -lt $map.IndexOf('- name: Build the rolling map')) `
    'the rolling map is not built by, and bound to, the run that certified its anchor, after that anchor is uploaded'

# Runner recovery is an intermediate attempt. The independently required reconciler decides
# whether each original logical shard has trustworthy evidence before downstream consumers run.
$primaryAttempt = Get-JobBlock $validation 'test-net10-sharded'
$alternateAttempt = Get-JobBlock $validation 'test-net10-alternate'
$primaryAttemptHeader = Get-JobHeader $primaryAttempt
$alternateAttemptHeader = Get-JobHeader $alternateAttempt
$reconciliation = Get-JobBlock $validation 'reconcile-shard-attempts'
$reconciliationHeader = Get-JobHeader $reconciliation
Assert-Contract ($primaryAttempt -match '(?m)^    steps: &shard-attempt-steps\r?$' -and
    $alternateAttempt -match '(?m)^    steps: \*shard-attempt-steps\r?$' -and
    $alternateAttempt -notmatch '(?m)^      - ') 'primary and alternate attempts do not share the exact same step object'
foreach ($header in @($primaryAttemptHeader, $alternateAttemptHeader)) {
    Assert-Contract ($header -match '(?m)^    continue-on-error: true\r?$') 'intermediate runner attempts must defer their outcome to mandatory reconciliation'
}
foreach ($key in @('COVERAGE_CARRIED', 'COVERAGE_RUN_WITHOUT_INSTRUMENTATION', 'COVERAGE_ROLLING', 'SHARD_FORCE_COVERAGE')) {
    $pattern = '(?m)^      ' + [regex]::Escape($key) + ':[ \t]*(?<value>[^\r\n]+)\r?$'
    $primaryPolicy = [regex]::Matches($primaryAttemptHeader, $pattern)
    $alternatePolicy = [regex]::Matches($alternateAttemptHeader, $pattern)
    Assert-Contract ($primaryPolicy.Count -eq 1 -and $alternatePolicy.Count -eq 1 -and
        $primaryPolicy[0].Groups['value'].Value.Trim() -ceq $alternatePolicy[0].Groups['value'].Value.Trim()) "alternate coverage input $key differs from primary"
}
Assert-Contract ($alternateAttemptHeader.Contains("needs.runner-failover-plan.outputs.has_recovery == 'true'") -and
    $primaryAttempt.Contains('Assert-RunnerAlternateAuthorization.ps1') -and
    $primaryAttempt.Contains("env.SHARD_ATTEMPT == 'alternate'")) 'alternate execution is not bound to independently authorized runner-loss evidence'
Assert-Contract ($reconciliationHeader.Contains('always()') -and $reconciliationHeader -notmatch '(?m)^    continue-on-error:') `
    'logical shard reconciliation can be skipped by an attempt failure or treated as nonfatal'
foreach ($attemptJob in @('test-net10-sharded', 'test-net10-alternate', 'runner-failover-plan')) {
    Assert-Contract (Test-JobDependency $reconciliationHeader $attemptJob) "reconciliation does not await $attemptJob"
}
foreach ($consumerJob in @('test-regression-analysis', 'ci-test-analysis', 'validation-gate')) {
    $consumerHeader = Get-JobHeader (Get-JobBlock $validation $consumerJob)
    Assert-Contract (Test-JobDependency $consumerHeader 'reconcile-shard-attempts') "$consumerJob does not require logical shard reconciliation"
}
Assert-Contract ((Get-JobBlock $validation 'validation-gate').Contains('-TestsResult ''${{ needs.reconcile-shard-attempts.result }}''')) `
    'validation gate does not evaluate the reconciled logical shard result'
Assert-Contract ((Get-JobBlock $validation 'ci-gate').Contains('-ValidationGateResult ''${{ needs.validation-gate.result }}''')) `
    'CI Gate does not require the validation gate that enforces reconciliation'
Assert-Contract ($primaryAttempt -notmatch '(?m)^          overwrite: true\s*$' -and
    $primaryAttempt.Contains("overwrite: `${{ env.SHARD_ATTEMPT == 'alternate' }}")) 'canonical uploads can overwrite a successful primary without an authorized alternate'

if ($failures.Count -gt 0) {
    Write-Host 'CI impact workflow contract FAILED:'
    foreach ($failure in $failures) { Write-Host "  - $failure" }
    exit 1
}

Write-Host "CI impact workflow contract passed ($($expensiveJobs.Count) expensive jobs gated)."
exit 0
