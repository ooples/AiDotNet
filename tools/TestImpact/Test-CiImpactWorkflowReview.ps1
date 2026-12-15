<#
.SYNOPSIS
    Proves workflow contract checks reject unsafe wiring, not just the checked-in happy path.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'ReviewFixtureCleanup.ps1')

$repositoryRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$workflowPath = Join-Path $repositoryRoot '.github/workflows/sonarcloud.yml'
$contractPath = Join-Path $PSScriptRoot 'Test-CiImpactWorkflow.ps1'
$workflow = Get-Content -LiteralPath $workflowPath -Raw
$manifestPath = Join-Path $repositoryRoot '.github/test-shards.yml'
$manifest = Get-Content -LiteralPath $manifestPath -Raw
$mapHeadLine = '(?m)^[ \t]+-PullRequestHeadSha \$changeHeadSha `[ \t]*\r?$'
if ([regex]::Matches($workflow, $mapHeadLine).Count -ne 1) {
    throw 'The fixture must identify exactly one map-backed PR-head argument, excluding the classifier.'
}
$cases = @(
    [pscustomobject]@{
        Name = 'execution-impact-proof-commented'
        Reason = 'CI execution-impact contracts must execute'
        Content = $workflow.Replace('./tools/TestImpact/Test-CiPolicyImpact.ps1', '# ./tools/TestImpact/Test-CiPolicyImpact.ps1')
    },
    [pscustomobject]@{
        Name = 'execution-impact-failure-ignored'
        Reason = 'CI execution-impact contracts must execute'
        Content = $workflow.Replace("throw 'CI execution-impact proof failed'", "Write-Warning 'CI execution-impact proof failed'")
    },
    [pscustomobject]@{
        Name = 'superseded-push-green'
        Reason = 'superseded push must explicitly block'
        Content = $workflow.Replace("if: steps.resolve.outputs.blocked == 'true'", "if: steps.resolve.outputs.blocked == 'false'")
    },
    [pscustomobject]@{
        Name = 'rerun-cancels-newer-push'
        Reason = 'push retry concurrency must not cancel'
        Content = $workflow.Replace("(github.event_name == 'push' && github.run_attempt > 1 && format('push-retry-{0}', github.run_id))", 'github.ref')
    },
    [pscustomobject]@{
        Name = 'deferred-validation-green'
        Reason = 'deferred validation must explicitly fail'
        Content = $workflow.Replace("if: steps.resolve.outputs.deferred == 'true'", "if: steps.resolve.outputs.deferred == 'false'")
    },
    [pscustomobject]@{
        Name = 'pending-validation-polls'
        Reason = 'pending PR validation occupies a runner'
        Content = $workflow.Replace('-WaitMinutes 0', '-WaitMinutes 40')
    },
    [pscustomobject]@{
        Name = 'map-head-removed'
        Reason = 'map-backed selector.*pull.request'
        Content = [regex]::Replace($workflow, $mapHeadLine, '')
    },
    [pscustomobject]@{
        Name = 'map-head-wrong-variable'
        Reason = 'map-backed selector.*pull.request'
        Content = [regex]::Replace($workflow, $mapHeadLine, '                    -PullRequestHeadSha $env:WRONG_HEAD_SHA `')
    },
    [pscustomobject]@{
        Name = 'map-head-only-in-comment'
        Reason = 'map-backed selector.*pull.request'
        Content = [regex]::Replace($workflow, $mapHeadLine, '                    # -PullRequestHeadSha $changeHeadSha `')
    },
    [pscustomobject]@{
        Name = 'delta-map-id-renamed'
        Reason = 'delta.map step.*identity'
        Content = $workflow.Replace('        id: delta-map', '        id: wrong-delta-map')
    },
    [pscustomobject]@{
        Name = 'delta-map-id-only-in-comment'
        Reason = 'delta.map step.*identity'
        Content = $workflow.Replace('        id: delta-map', '        # id: delta-map')
    }
)
$deltaMapPattern = '(?ms)^      - name: Resolve certified shard map for delta reuse\r?\n.*?(?=^      - name:|\z)'
$checkoutPattern = '(?ms)^      - name: Checkout validation reuse policy\r?\n.*?(?=^      - name:|\z)'
$checkout = [regex]::Match($workflow, $checkoutPattern).Value
$credentialInput = '          persist-credentials: false'
if (-not $checkout.Contains($credentialInput)) { throw 'Missing checkout credential input for negative controls.' }
foreach ($mutation in @(
    @{ Name = 'checkout-credentials-comment-decoy'; Value = "          persist-credentials: true`n          # persist-credentials: false" },
    @{ Name = 'checkout-credentials-comment-only'; Value = '          # persist-credentials: false' },
    @{ Name = 'checkout-credentials-duplicate'; Value = "          persist-credentials: false`n          persist-credentials: true" },
    @{ Name = 'checkout-credentials-duplicate-false'; Value = "$credentialInput`n$credentialInput" },
    @{ Name = 'checkout-credentials-outside-with'; Value = "        env:`n$credentialInput" },
    @{ Name = 'checkout-credentials-nested-decoy'; Value = "          unused: |`n            persist-credentials: false" },
    @{ Name = 'checkout-credentials-duplicate-with'; Value = "        with:`n$credentialInput" }
)) {
    $cases += [pscustomobject]@{
        Name = $mutation.Name
        Reason = 'validation-source persists checkout credentials'
        Content = $workflow.Replace($checkout, $checkout.Replace($credentialInput, $mutation.Value))
    }
}
$deltaMapMatch = [regex]::Match($workflow, $deltaMapPattern)
if (-not $deltaMapMatch.Success) { throw 'The fixture must identify the delta-map step.' }
$unboundedMapStep = [regex]::Replace($deltaMapMatch.Value, '(?m)^        timeout-minutes:[^\r\n]*\r?\n', '')
$cases += @(
    [pscustomobject]@{
        Name = 'delta-map-timeout-removed'
        Reason = 'delta.map.*bounded|delta.map.*budget'
        Content = $workflow.Replace($deltaMapMatch.Value, $unboundedMapStep)
    },
    [pscustomobject]@{
        Name = 'delta-map-timeout-consumes-job'
        Reason = 'delta.map.*bounded|delta.map.*budget'
        Content = $workflow.Replace($deltaMapMatch.Value, $unboundedMapStep.Replace(
            '        id: delta-map', "        id: delta-map`n        timeout-minutes: 50"))
    },
    [pscustomobject]@{
        Name = 'resolver-wait-consumes-job'
        Reason = 'delta.map.*budget'
        Content = [regex]::Replace($workflow, '(?m)^            -WaitMinutes [0-9]+[ \t]*\r?$', '            -WaitMinutes 45')
    },
    [pscustomobject]@{
        Name = 'resolver-job-budget-shrunk'
        Reason = 'delta.map.*budget'
        Content = [regex]::Replace($workflow, '(?ms)(^  validation-source:\r?\n.*?^    timeout-minutes:) [0-9]+', '${1} 5')
    }
)

$importGate = "needs.validation-source.outputs.import_run_id != '' && needs.select-shards.outputs.escalated == 'false'"
foreach ($stepName in @('Download pull-request shard results for delta import', 'Import pull-request shard results',
        'Download pull-request diagnostics for delta import', 'Import pull-request diagnostics',
        'Download pull-request coverage for delta import', 'Import pull-request coverage')) {
    $stepPattern = '(?ms)^      - name: ' + [regex]::Escape($stepName) + '\r?\n.*?(?=^      - name:|\z)'
    $stepBlock = [regex]::Match($workflow, $stepPattern).Value
    if (-not $stepBlock.Contains($importGate)) { throw "Missing complete import gate on $stepName" }
    $cases += [pscustomobject]@{
        Name = ($stepName -replace ' ', '-') + '-escalation-guard-removed'
        Reason = 'delta import.*escalation'
        Content = $workflow.Replace($stepBlock, $stepBlock.Replace($importGate, "needs.validation-source.outputs.import_run_id != ''"))
    }
    $cases += [pscustomobject]@{
        Name = ($stepName -replace ' ', '-') + '-guard-disjoined'
        Reason = 'delta import.*escalation'
        Content = $workflow.Replace($stepBlock, $stepBlock.Replace($importGate, $importGate.Replace(' && ', ' || ')))
    }
}
foreach ($pair in @(
        @{ Download = 'Download pull-request shard results for delta import'; Import = 'Import pull-request shard results' },
        @{ Download = 'Download pull-request diagnostics for delta import'; Import = 'Import pull-request diagnostics' },
        @{ Download = 'Download pull-request coverage for delta import'; Import = 'Import pull-request coverage' })) {
    $downloadPattern = '(?ms)^      - name: ' + [regex]::Escape($pair.Download) + '\r?\n.*?(?=^      - name:|\z)'
    $download = [regex]::Match($workflow, $downloadPattern).Value
    $runId = '          run-id: ${{ needs.validation-source.outputs.import_run_id }}'
    if (-not $download.Contains($runId)) { throw 'Missing source-bound download run id.' }
    # Put the right text in the importer's comment, in the SAME job: a job-wide Contains passes.
    $mutated = $workflow.Replace($download, $download.Replace($runId, '          run-id: 1'))
    $mutated = $mutated.Replace('      - name: ' + $pair.Import,
        '      - name: ' + $pair.Import + "`n        # run-id: `${{ needs.validation-source.outputs.import_run_id }}")
    $cases += [pscustomobject]@{
        Name = ($pair.Download -replace ' ', '-') + '-run-id-decoy'
        Reason = 'delta download.*matching PR artifacts'
        Content = $mutated
    }
    foreach ($field in @('uses', 'run-id', 'pattern', 'path')) {
        $fieldPattern = '(?m)^(?<indent> +)' + $field + ': (?<value>[^\r\n]+)\r?$'
        $fieldMatch = [regex]::Match($download, $fieldPattern)
        if (-not $fieldMatch.Success) { throw "Missing download field $field for a comment decoy." }
        $replacement = $fieldMatch.Groups['indent'].Value + $field + ': wrong-value' + "`n" +
            $fieldMatch.Groups['indent'].Value + '# ' + $field + ': ' + $fieldMatch.Groups['value'].Value
        $cases += [pscustomobject]@{
            Name = ($pair.Download -replace ' ', '-') + '-' + $field + '-same-step-comment-decoy'
            Reason = 'delta download.*matching PR artifacts'
            Content = $workflow.Replace($download, $download.Replace($fieldMatch.Value, $replacement))
        }
    }
    $importPattern = '(?ms)^      - name: ' + [regex]::Escape($pair.Import) + '\r?\n.*?(?=^      - name:|\z)'
    $import = [regex]::Match($workflow, $importPattern).Value
    $invocation = '          ./tools/TestImpact/Import-PullRequestShardArtifacts.ps1'
    if (-not $import.Contains($invocation)) { throw 'Missing importer invocation for a comment decoy.' }
    $cases += [pscustomobject]@{
        Name = ($pair.Import -replace ' ', '-') + '-invocation-commented'
        Reason = 'delta importer.*matching download'
        Content = $workflow.Replace($import, $import.Replace($invocation, '          # ./tools/TestImpact/Import-PullRequestShardArtifacts.ps1'))
    }
}
$surveyPattern = '(?ms)^  - name: Sweep - Layer and Model Contract Surveys\r?\n.*?(?=^  - name:|\z)'
$survey = [regex]::Match($manifest, $surveyPattern).Value
if (-not $survey) { throw 'Missing contract survey shard for negative controls.' }
foreach ($mutation in @(
        @{ Name = 'survey-heavy-removed'; Before = '    heavy: true'; After = '    heavy: false'; Reason = 'contract-survey shard.*heavy' },
        @{ Name = 'survey-timeout-default'; Before = '    hangTimeout: 35min'; After = '    hangTimeout: 5min'; Reason = 'contract-survey shard.*35-minute' })) {
    $cases += [pscustomobject]@{
        Name = $mutation.Name; Reason = $mutation.Reason; Content = $workflow
        ManifestContent = $manifest.Replace($survey, $survey.Replace($mutation.Before, $mutation.After))
    }
}
$cases += [pscustomobject]@{
    Name = 'inventory-timeout-default'; Reason = 'inventory shard.*greater than.*5-minute'; Content = $workflow
    ManifestContent = $manifest.Replace('    hangTimeout: 20min', '    hangTimeout: 5min')
}

# The two repaired model-shape sweeps run their models in the ParameterSweepWorker child process, so the
# fields that keep them honest are the same four the other worker-backed sweeps rely on. Strip each one
# from each shard and the contract must reject it, naming that shard and that field: without these
# controls a silent edit could stop either shard from ever being selected again.
foreach ($shape in @('Sweep - Model shape law', 'Sweep - Model shape discovery')) {
    $shapePattern = '(?ms)^  - name: ' + [regex]::Escape($shape) + '\r?\n.*?(?=^  - name:|\z)'
    $shapeBlock = [regex]::Match($manifest, $shapePattern).Value
    if (-not $shapeBlock) { throw "Missing '$shape' shard for negative controls." }
    foreach ($strip in @(
            @{ Field = 'heavy'; Pattern = '(?m)^    heavy: true\r?\n'
                Reason = "inventory shard '$shape' is not on the heavy path" },
            @{ Field = 'mustCover'; Pattern = '(?m)^    mustCover: \[[^\r\n]*\]\r?\n'
                Reason = "inventory shard '$shape' can become selectable" },
            @{ Field = 'coverageIncludeDirectory'; Pattern = '(?m)^    coverageIncludeDirectory: [^\r\n]+\r?\n'
                Reason = "inventory shard '$shape' does not instrument the worker" },
            @{ Field = 'env'; Pattern = "(?m)^      ADNSHAPE_WORKERS: '2'\r?\n"
                Reason = "inventory shard '$shape' lost its env" })) {
        $strippedBlock = [regex]::Replace($shapeBlock, $strip.Pattern, '')
        if ($strippedBlock -ceq $shapeBlock) { throw "$shape/$($strip.Field): negative control stripped nothing." }
        $cases += [pscustomobject]@{
            Name = ($shape -replace '[^A-Za-z0-9]+', '-') + '-' + $strip.Field + '-removed'
            Reason = $strip.Reason; Content = $workflow
            ManifestContent = $manifest.Replace($shapeBlock, $strippedBlock)
        }
    }
}

# The inventory list is closed (see Test-CiImpactWorkflow.ps1). Prove it two ways: an unknown 'Sweep - '
# or 'Conformance - ' entry must be rejected by name, and the contract-survey exemption must be an exact
# name match rather than a blanket escape hatch, so renaming that shard has to make the check fire.
$surveyAnchor = '  - name: Sweep - Layer and Model Contract Surveys'
if (-not $manifest.Contains($surveyAnchor)) { throw 'Missing survey shard anchor for closed-list controls.' }
foreach ($fake in @('Sweep - Something', 'Conformance - Something')) {
    $fakeEntry = "  - name: $fake" + [Environment]::NewLine +
        '    project: tests/AiDotNet.Tests/AiDotNetTests.csproj' + [Environment]::NewLine +
        '    framework: net10.0' + [Environment]::NewLine +
        "    filter: 'FullyQualifiedName~SomethingTests'" + [Environment]::NewLine +
        '    heavy: true' + [Environment]::NewLine +
        '    hangTimeout: 35min' + [Environment]::NewLine
    $cases += [pscustomobject]@{
        Name = ($fake -replace '[^A-Za-z0-9]+', '-') + '-not-in-expected-inventory'
        Reason = "inventory shard '$fake' is not in the contract's expected inventory list"
        Content = $workflow
        ManifestContent = $manifest.Replace($surveyAnchor, $fakeEntry + $surveyAnchor)
    }
}
$cases += [pscustomobject]@{
    Name = 'survey-shard-renamed-loses-exemption'
    Reason = "inventory shard 'Sweep - Layer and Model Contract Surveys RENAMED' is not in the contract's expected inventory list"
    Content = $workflow
    ManifestContent = $manifest.Replace($surveyAnchor, $surveyAnchor + ' RENAMED')
}

$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$fixture = Join-Path $tempRoot ('aidotnet-ci-contract-review-' + [guid]::NewGuid().ToString('N'))
$failures = [System.Collections.Generic.List[string]]::new()
try {
    New-Item -ItemType Directory -Path $fixture | Out-Null
    Push-Location $repositoryRoot
    try {
        $baseline = @(& pwsh -NoProfile -File $contractPath 2>&1)
        if ($LASTEXITCODE -ne 0) { throw "The unmodified workflow must pass first: $($baseline -join [Environment]::NewLine)" }
        # Each case runs the whole contract in its own pwsh process (a fresh parse of the 5,000-line workflow).
        # Run serially, the cases alone took 15-20 minutes on the hosted control runner and the "Verify the impact
        # tooling" step hit its 20-minute limit; the cases are independent, so they run in parallel and are
        # judged afterwards in their declared order.
        $prepared = [System.Collections.Generic.List[object]]::new()
        foreach ($case in $cases) {
            $hasManifestMutation = $null -ne $case.PSObject.Properties['ManifestContent']
            if ($case.Content -ceq $workflow -and -not $hasManifestMutation) { throw "$($case.Name): negative control did not mutate the workflow" }
            if (-not $case.Content.Contains('-PullRequestHeadSha $changeHeadSha -OutFile path-classification.json')) {
                throw 'A map-scoping negative control accidentally changed the classifier.'
            }
            $path = Join-Path $fixture ($case.Name + '.yml')
            Set-Content -LiteralPath $path -Value $case.Content -Encoding utf8
            $caseManifest = $manifestPath
            if ($hasManifestMutation) {
                if ($case.ManifestContent -ceq $manifest) { throw "$($case.Name): negative control did not mutate the manifest" }
                $caseManifest = Join-Path $fixture ($case.Name + '.shards.yml')
                Set-Content -LiteralPath $caseManifest -Value $case.ManifestContent -Encoding utf8
            }
            $prepared.Add([pscustomobject]@{ Name = $case.Name; Reason = $case.Reason; Path = $path; Manifest = $caseManifest })
        }

        $throttle = [Math]::Max(2, [Environment]::ProcessorCount)
        $location = (Get-Location).Path
        $results = @($prepared | ForEach-Object -ThrottleLimit $throttle -Parallel {
            Set-Location -LiteralPath $using:location
            $output = @(& pwsh -NoProfile -File $using:contractPath -ValidationWorkflow $_.Path -ShardManifest $_.Manifest 2>&1)
            [pscustomobject]@{ Name = $_.Name; Reason = $_.Reason; ExitCode = $LASTEXITCODE; Output = ($output -join [Environment]::NewLine) }
        })
        $byName = @{}
        foreach ($result in $results) { $byName[$result.Name] = $result }
        foreach ($case in $prepared) {
            $result = $byName[$case.Name]
            if ($null -eq $result) {
                [void] $failures.Add("$($case.Name): the contract did not report a result")
            }
            elseif ($result.ExitCode -eq 0) {
                [void] $failures.Add("$($case.Name): unsafe workflow wiring passed the contract")
            }
            elseif ($result.Output -notmatch $case.Reason) {
                [void] $failures.Add("$($case.Name): rejected for an unrelated reason: $($result.Output)")
            }
            else {
                Write-Host "Rejected unsafe workflow: $($case.Name)"
            }
        }
    }
    finally { Pop-Location }
}
finally {
    Remove-ReviewFixtureDirectory -LiteralPath $fixture -ExpectedLeafPrefix 'aidotnet-ci-contract-review-'
}

if ($failures.Count -gt 0) {
    foreach ($failure in $failures) { Write-Host $failure }
    exit 1
}
Write-Host "Workflow review controls passed: baseline accepted, $($cases.Count) unsafe mutations rejected."
exit 0
