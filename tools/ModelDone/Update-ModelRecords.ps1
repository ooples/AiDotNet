<#
.SYNOPSIS
    Builds the "done" record of every recorded model from one test run, and fails when a committed record differs.

.DESCRIPTION
    verification/<model>.json says which of the eight points of the definition of done (issue #3182) are proven for a
    model and by which test. Nobody writes one by hand: this script builds it from what a run left behind, so a record
    that claims more than the run shows differs from the rebuilt one and fails.

    -EvidenceDirectory holds, at any depth:
      *.jsonl  one line per measurement, written by the tests (ModelDoneEvidence.cs, PaperFidelityResultLog.cs)
      *.trx    the test results. A measurement counts only when the test that made it passed here.

    The speed point rests on verification/speed/<model>.json, which speed-receipts.yml measures on the benchmark machine
    and signs (<model>.sigstore.json). The GitHub CLI checks the signature, so it needs GH_TOKEN. A receipt counts only
    while the files that define the model are the ones it measured. A pull request cannot measure speed, so losing this
    point does not fail the check; the model is no longer "done" until it is measured again.

    Exit code 0: every record equals the rebuilt one and no proven point was lost. 1: not so. 2: the check could not run.

.PARAMETER Write
    Write the rebuilt records instead of comparing them. Models with evidence but no record get one.
.PARAMETER BaseCommit
    When given, a point that is proven in this commit's records must still be proven.
.PARAMETER OutputDirectory
    When given, the rebuilt records are also written here, to be committed by the author.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $EvidenceDirectory,
    [string] $Repository = '.',
    [string] $BaseCommit = '',
    [string] $OutputDirectory = '',
    [string] $SummaryFile = '',
    [switch] $Write
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$recordFolder = 'verification'
$speedRepository = 'ooples/AiDotNet'
$speedWorkflow = "$speedRepository/.github/workflows/speed-receipts.yml"
$speedGpu = 'NVIDIA GeForce RTX 3090 Ti'
$points = 'output', 'trainingStep', 'options', 'features', 'builder', 'speed', 'lists', 'start'
# What a measurement of the point has to cover. A model without gradients compares its fitted state instead.
$required = @{
    output       = @(, @('output'))
    trainingStep = @(@('loss', 'gradients', 'weights'), @('fittedState', 'predictions'))
    start        = @(, @('weights'))
    builder      = @(, @('train', 'predict', 'saveLoad', 'clone', 'trainAfterLoad'))
}
# Strongest first; a model is only as verified as its weakest comparison.
$kinds = 'official', 'independent', 'paper', 'approximation'
$statusOf = @{
    official = 'VerifiedAgainstOfficialCode'; independent = 'VerifiedAgainstIndependentCode'
    paper = 'VerifiedAgainstPaperOnly'; approximation = 'Approximation'
}

function Read-Evidence([string] $Directory) {
    $lines = [Collections.Generic.List[object]]::new()
    foreach ($file in (Get-ChildItem -LiteralPath $Directory -Recurse -File -Filter '*.jsonl' | Sort-Object FullName)) {
        foreach ($line in [IO.File]::ReadAllLines($file.FullName)) {
            if ($line.Trim()) { $lines.Add(($line | ConvertFrom-Json)) }
        }
    }
    return , $lines
}

# Keep each theory case as well as the method-level verdict for checks covering every row.
function Read-TestResults([string] $Directory) {
    $results = [Collections.Generic.Dictionary[string, bool]]::new([StringComparer]::Ordinal)
    foreach ($file in (Get-ChildItem -LiteralPath $Directory -Recurse -File -Filter '*.trx')) {
        $xml = [xml] [IO.File]::ReadAllText($file.FullName)
        foreach ($row in $xml.GetElementsByTagName('UnitTestResult')) {
            $caseName = $row.GetAttribute('testName')
            $name = $caseName.Split('(')[0]
            $passed = $row.GetAttribute('outcome') -ceq 'Passed'
            if ($name -cne $caseName) {
                $results[$caseName] = $passed -and (-not $results.ContainsKey($caseName) -or $results[$caseName])
            }
            $results[$name] = $passed -and (-not $results.ContainsKey($name) -or $results[$name])
        }
    }
    return , $results
}

function Get-Field($Object, [string] $Name) {
    if ($Object.PSObject.Properties[$Name]) { return $Object.$Name }
    return $null
}

function Get-TextHash([string] $Path) {
    $text = [IO.File]::ReadAllText($Path).Replace("`r`n", "`n")
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($text))).ToLowerInvariant()
}

function New-Point([string[]] $Missing, [string[]] $Tests = @(), [object[]] $Fixtures = @()) {
    $point = [ordered]@{ proven = ($Missing.Count -eq 0) }
    if ($Missing.Count -gt 0) { $point['missing'] = @($Missing | Sort-Object -Unique) }
    if ($Tests.Count -gt 0) { $point['tests'] = @($Tests | Sort-Object -Unique) }
    if ($Fixtures.Count -gt 0) { $point['fixtures'] = $Fixtures }
    return $point
}

function Test-Passed([string] $Name) { return $testResults.ContainsKey($Name) -and $testResults[$Name] }

function Get-MeasuredPoint([string] $Point, [object[]] $Evidence) {
    $rows = @($Evidence | Where-Object { $_.check -ceq 'ModelDone' -and $_.point -ceq $Point })
    if ($rows.Count -eq 0) { return New-Point @('no measurement') }
    $missing = [Collections.Generic.List[string]]::new()
    $covered = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $fixtures = [Collections.Generic.SortedDictionary[string, object]]::new([StringComparer]::Ordinal)
    foreach ($row in $rows) {
        if ($row.outcome -cne 'Passed' -or -not (Test-Passed $row.test)) { $missing.Add("$($row.test) did not pass"); continue }
        if ($Point -cne 'builder') {
            $kind = Get-Field $row 'referenceKind'
            $fixture = Get-Field $row 'fixture'
            if ($kind -cnotin $kinds) { $missing.Add("$($row.test) names no known reference kind"); continue }
            $path = if ($fixture) { Join-Path $Repository $fixture } else { '' }
            if (-not $path -or -not (Test-Path -LiteralPath $path -PathType Leaf)) { $missing.Add("$($row.test) names no committed fixture"); continue }
            if ((Get-TextHash $path) -cne (Get-Field $row 'fixtureSha256')) { $missing.Add("$fixture is not the file $($row.test) read"); continue }
            if ($Point -ceq 'start') {
                # The fixture, not the test, says who states the start.
                $start = Get-Field ([IO.File]::ReadAllText($path) | ConvertFrom-Json) 'start'
                $source = if ($null -ne $start) { Get-Field $start 'source' } else { $null }
                if ($source -cne (Get-Field $row 'startSource') -or $kind -cne @{ official = 'official'; paper = 'paper'; assumed = 'approximation' }["$source"]) {
                    $missing.Add("$($row.test) claims another source of the start than $fixture"); continue
                }
                if ($source -ceq 'assumed') { $missing.Add("the start is assumed: $(Get-Field $start 'reason')") }
                elseif (-not (Get-Field $start 'code')) { $missing.Add("$fixture does not say where the start is stated") }
            }
            $fixtures[$fixture] = [ordered]@{ path = $fixture; sha256 = $row.fixtureSha256; referenceKind = $kind }
        }
        foreach ($quantity in @($row.quantities)) { [void] $covered.Add($quantity) }
    }
    $best = $null
    foreach ($set in $required[$Point]) {
        $open = @($set | Where-Object { -not $covered.Contains($_) })
        if ($null -eq $best -or $open.Count -lt $best.Count) { $best = $open }
    }
    foreach ($quantity in $best) { $missing.Add("not compared: $quantity") }
    return New-Point $missing.ToArray() @($rows.test) @($fixtures.Values)
}

function Get-OptionPoint($Inventory, [object[]] $Evidence) {
    if ($null -eq $Inventory) { return New-Point @('no inventory of the options') }
    if (-not $Inventory.optionsType) { return New-Point @('the model has no options class to check') }
    $missing = [Collections.Generic.List[string]]::new()
    foreach ($option in @($Inventory.options)) {
        if ($option.exempt) { continue }
        $rows = @($Evidence | Where-Object { $_.check -ceq 'OptionSensitivity' -and $_.property -ceq $option.name })
        foreach ($row in $rows) {
            if (-not (Test-Passed (Get-Field $row 'test'))) { $missing.Add("$($option.name): sensitivity test missing or did not pass") }
        }
        $outcomes = @($rows | ForEach-Object { $_.outcome } | Sort-Object -Unique)
        if ($outcomes.Count -eq 0) { $missing.Add("$($option.name): not measured") }
        elseif ($outcomes.Count -ne 1 -or $outcomes[0] -cne 'Sensitive') { $missing.Add("$($option.name): $($outcomes -join ', ')") }
    }
    $rows = @($allEvidence | Where-Object { $_.check -ceq 'PaperDefaults' -and $_.property -ceq $Inventory.optionsType })
    foreach ($row in $rows) {
        if (-not (Test-Passed (Get-Field $row 'test'))) { $missing.Add('defaults: test missing or did not pass') }
    }
    $defaults = @($rows | ForEach-Object { $_.outcome } | Sort-Object -Unique)
    if ($defaults.Count -ne 1 -or $defaults[0] -cne 'Matches') { $missing.Add('defaults: not shown to match the paper') }
    $point = New-Point $missing.ToArray()
    $exempt = @($Inventory.options | Where-Object { $_.exempt } | ForEach-Object { $_.name } | Sort-Object)
    if ($exempt.Count -gt 0) { $point['exempt'] = $exempt }
    return $point
}

function Get-FeaturePoint($Inventory) {
    if ($null -eq $Inventory) { return New-Point @('no inventory of the public members') }
    $missing = [Collections.Generic.List[string]]::new()
    $tests = [Collections.Generic.List[string]]::new()
    foreach ($member in @($Inventory.members)) {
        $covering = @($member.tests)
        if ($covering.Count -eq 0) { $missing.Add("$($member.name): no test"); continue }
        foreach ($test in $covering) {
            $tests.Add($test)
            if (-not (Test-Passed $test)) { $missing.Add("$($member.name): $test did not pass") }
        }
    }
    return New-Point $missing.ToArray() $tests.ToArray()
}

function Get-ListPoint([string] $Model, $Inventory) {
    if ($null -eq $Inventory) { return New-Point @('no inventory of the options, so their list entries are unknown') }
    $found = [Collections.Generic.List[string]]::new()
    $bases = @($Inventory.optionBases)
    foreach ($type in @($Model, $Inventory.optionsType) + $bases) {
        if (-not $type) { continue }
        $pattern = '(?<![\w.])' + [regex]::Escape($type.Split('`')[0]) + '(?:<[^>]*>|`\d+)?'
        # A shared base class counts only through the options it declares, which this model inherits.
        $pattern += if ($type -cin $bases) { '(?:\.|::)\w' } else { '(?!\w)' }
        foreach ($file in $listLines.Keys) {
            $count = 0
            foreach ($line in $listLines[$file]) { if ($line -cmatch $pattern) { $count++ } }
            if ($count -gt 0) { $found.Add("$([IO.Path]::GetFileName($file)): $count for $($type.Split('.')[-1])") }
        }
    }
    return New-Point $found.ToArray()
}

function Get-SpeedPoint([string] $Model) {
    $name = "$recordFolder/speed/$($Model.Replace('`', '-'))"
    $receiptPath = Join-Path $Repository "$name.json"
    $signaturePath = Join-Path $Repository "$name.sigstore.json"
    if (-not (Test-Path -LiteralPath $receiptPath) -or -not (Test-Path -LiteralPath $signaturePath)) { return New-Point @('no signed speed receipt') }
    $output = & gh attestation verify $receiptPath --bundle $signaturePath --repo $speedRepository --signer-workflow $speedWorkflow `
        --source-ref refs/heads/master --deny-self-hosted-runners 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host $output
        return New-Point @("$name.json: the signature could not be verified")
    }
    $receipt = [IO.File]::ReadAllText($receiptPath) | ConvertFrom-Json
    $missing = [Collections.Generic.List[string]]::new()
    if ($receipt.schema -ne 1 -or $receipt.model -cne $Model) { $missing.Add("$name.json is not a receipt for this model") }
    if ($receipt.gpu -cne $speedGpu) { $missing.Add("measured on $($receipt.gpu), not on $speedGpu") }

    $class = $Model.Split('.')[-1].Split('`')[0]
    $files = @(& git -C $Repository grep -lE "\bclass $class<" -- ':(glob)src/**/*.cs')
    if ($LASTEXITCODE -gt 1) { throw "git grep exited $LASTEXITCODE" }
    if ($files.Count -eq 0) { return New-Point @("no declaration for $class") }
    $rules = Get-Content -Raw -LiteralPath (Join-Path $Repository 'tools/ModelDone/speed-sources.json') | ConvertFrom-Json -AsHashtable
    $patterns = @($rules.shared)
    if ($rules.models.ContainsKey($class)) { $patterns += $rules.models[$class] }
    $files += @(& git -C $Repository ls-files --error-unmatch -- @patterns)
    if ($LASTEXITCODE -ne 0) { throw "git ls-files exited $LASTEXITCODE" }
    $measured = @($receipt.sources.PSObject.Properties | ForEach-Object { $_.Name })
    $changed = @($files + $measured | Sort-Object -Unique | Where-Object {
        $_ -cnotin $files -or $_ -cnotin $measured -or (Get-TextHash (Join-Path $Repository $_)) -cne $receipt.sources.$_ })
    if ($files.Count -eq 0 -or $changed.Count -gt 0) { $missing.Add("changed since the measurement: $($changed -join ', ')") }

    $rows = @($receipt.measurements)
    if ($rules.ContainsKey('pilots') -and $rules.pilots.ContainsKey($Model)) {
        $pilot = $rules.pilots[$Model]
        if ($pilot.scope -cne 'model') {
            $missing.Add("$($pilot.row) measures a stage only")
        } else {
            $required = @("train/$($pilot.batch)") + @($pilot.inference | ForEach-Object { "inference/$_" })
            $actual = @($rows | ForEach-Object { "$($_.operation)/$($_.batch)" })
            if ($rows.Count -ne $required.Count -or @($required | Where-Object { $_ -cnotin $actual }).Count -or
                @($rows | Where-Object { $_.row -cne $pilot.row -or -not $_.PSObject.Properties['launches'] -or $_.launches -ne 9 }).Count) {
                $missing.Add("missing or unexpected full-model measurements for $($pilot.row)")
            }
        }
    }
    if ('train' -cnotin $rows.operation -or 'inference' -cnotin $rows.operation) { $missing.Add('training and inference are not both measured') }
    foreach ($row in $rows) {
        if (-not ($row.aiDotNetMs -gt 0 -and $row.aiDotNetMs -le $row.pytorchMs)) {
            $missing.Add("$($row.row) $($row.operation) $($row.batch): $($row.aiDotNetMs) ms, PyTorch $($row.pytorchMs) ms")
        }
    }
    return New-Point $missing.ToArray()
}

function Get-Record([string] $Model) {
    $evidence = @($allEvidence | Where-Object { $_.model -ceq $Model })
    $inventories = @($evidence | Where-Object { $_.check -ceq 'ModelDoneInventory' -and (Test-Passed $_.test) })
    $inventory = if ($inventories.Count -gt 0) { $inventories[0] } else { $null }
    $result = [ordered]@{
        output       = Get-MeasuredPoint 'output' $evidence
        trainingStep = Get-MeasuredPoint 'trainingStep' $evidence
        options      = Get-OptionPoint $inventory $evidence
        features     = Get-FeaturePoint $inventory
        builder      = Get-MeasuredPoint 'builder' $evidence
        speed        = Get-SpeedPoint $Model
        lists        = Get-ListPoint $Model $inventory
        start        = Get-MeasuredPoint 'start' $evidence
    }
    $done = @($points | Where-Object { -not $result[$_].proven }).Count -eq 0
    $status = 'NotYetVerified'
    if ($done) {
        $used = @(@($result.output.fixtures) + @($result.trainingStep.fixtures) + @($result.start.fixtures) | ForEach-Object { $kinds.IndexOf($_.referenceKind) })
        $status = $statusOf[$kinds[($used | Measure-Object -Maximum).Maximum]]
    }
    return [ordered]@{ model = $Model; status = $status; done = $done; points = $result }
}

function ConvertTo-RecordText($Record) { return ((ConvertTo-Json -InputObject $Record -Depth 8) -replace "`r`n", "`n") + "`n" }
function Get-RecordPath([string] $Model) { return "$recordFolder/$($Model.Replace('`', '-')).json" }

try {
    if (-not (Test-Path -LiteralPath $EvidenceDirectory -PathType Container)) { throw "no evidence directory: $EvidenceDirectory" }
    $Repository = (Resolve-Path -LiteralPath $Repository).Path
    $kinds = [Collections.Generic.List[string]] $kinds
    $allEvidence = Read-Evidence $EvidenceDirectory
    $testResults = Read-TestResults $EvidenceDirectory
    if ($testResults.Count -eq 0) { throw "no test result under $EvidenceDirectory" }

    $listLines = [ordered]@{}
    foreach ($folder in 'src', 'tests') {
        $files = @(& git -C $Repository ls-files -- $folder | Where-Object { $_ -cmatch 'Baselines?\.(cs|txt)$' })
        if ($LASTEXITCODE -ne 0) { throw "git ls-files exited $LASTEXITCODE" }
        foreach ($file in $files) {
            $listLines[$file] = @([IO.File]::ReadAllLines((Join-Path $Repository $file)) | Where-Object { $_ -notmatch '^\s*(//|#)' })
        }
    }
    if ($listLines.Count -eq 0) { throw 'no known-problem list found' }

    $committed = @{}
    $folder = Join-Path $Repository $recordFolder
    if (Test-Path -LiteralPath $folder) {
        foreach ($file in (Get-ChildItem -LiteralPath $folder -File -Filter '*.json')) {
            $text = [IO.File]::ReadAllText($file.FullName).Replace("`r`n", "`n")
            $model = Get-Field ($text | ConvertFrom-Json) 'model'
            if (-not $model -or (Get-RecordPath $model) -cne "$recordFolder/$($file.Name)") { throw "$recordFolder/$($file.Name): the file name does not belong to its model" }
            $committed[$model] = $text
        }
    }

    $before = @{}
    if ($BaseCommit) {
        $names = @(& git -C $Repository ls-tree --name-only $BaseCommit -- "$recordFolder/")
        if ($LASTEXITCODE -ne 0) { throw "git ls-tree exited $LASTEXITCODE" }
        foreach ($name in ($names | Where-Object { $_.EndsWith('.json', [StringComparison]::Ordinal) })) {
            $text = @(& git -C $Repository show "${BaseCommit}:$name") -join "`n"
            if ($LASTEXITCODE -ne 0) { throw "git show ${BaseCommit}:$name exited $LASTEXITCODE" }
            $record = $text | ConvertFrom-Json
            $before[$record.model] = $record
        }
    }

    $measured = @($allEvidence | Where-Object { $_.check -clike 'ModelDone*' -and $_.model } | ForEach-Object { $_.model })
    $models = @(@($committed.Keys) + @($before.Keys) + $measured | Sort-Object -Unique)
    $problems = [Collections.Generic.List[string]]::new()
    $rows = [Collections.Generic.List[string]]::new()
    foreach ($model in $models) {
        $record = Get-Record $model
        $text = ConvertTo-RecordText $record
        $path = Get-RecordPath $model
        $targets = @()
        if ($Write) { $targets += Join-Path $Repository $path }
        if ($OutputDirectory) { $targets += Join-Path $OutputDirectory $path }
        foreach ($target in $targets) {
            New-Item -ItemType Directory -Force -Path (Split-Path $target) | Out-Null
            [IO.File]::WriteAllText($target, $text)
        }
        if (-not $Write) {
            if (-not $committed.ContainsKey($model)) { $problems.Add("${path}: missing. The run has evidence for this model, or the base commit has its record.") }
            elseif ($committed[$model] -cne $text) { $problems.Add("${path}: differs from what this run shows. Commit the rebuilt record; do not edit it by hand.") }
        }
        if ($before.ContainsKey($model)) {
            foreach ($point in ($points | Where-Object { $_ -cne 'speed' })) {
                if ($before[$model].points.$point.proven -and -not $record.points[$point].proven) {
                    $problems.Add("${model}: '$point' was proven and no longer is: $($record.points[$point].missing -join '; ')")
                }
            }
        }
        $rows.Add("| ``$model`` | $(($points | ForEach-Object { if ($record.points[$_].proven) { 'yes' } else { 'no' } }) -join ' | ') | $($record.status) |")
    }
}
catch {
    Write-Host "::error title=Model records::$($_.Exception.Message)"
    exit 2
}

$report = @("## Model records", '', "| Model | $($points -join ' | ') | Status |", "|---$('|---' * $points.Count)|---|") + $rows
if ($problems.Count -gt 0) { $report += @('', '### Problems') + @($problems | ForEach-Object { "- $_" }) }
$report = $report -join "`n"
if ($SummaryFile) { Add-Content -LiteralPath $SummaryFile -Value $report -Encoding utf8 }
Write-Host $report
if ($problems.Count -gt 0) {
    Write-Host "::error title=Model records::$($problems.Count) problem(s); see the list above."
    exit 1
}
exit 0
