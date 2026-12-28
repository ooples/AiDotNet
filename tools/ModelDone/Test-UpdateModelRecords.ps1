<#
.SYNOPSIS
    Checks that Update-ModelRecords.ps1 rejects a record the run does not support.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'Update-ModelRecords.ps1'
$root = Join-Path ([IO.Path]::GetTempPath()) "model-records-$([guid]::NewGuid().ToString('N'))"
$failures = [Collections.Generic.List[string]]::new()
$pwshPath = (Get-Command pwsh -CommandType Application | Select-Object -First 1).Source
$model = 'N.A.Foo`1'
$recordPath = 'repo/verification/N.A.Foo-1.json'

function Write-File([string] $Path, [string] $Text) {
    $full = Join-Path $root $Path
    New-Item -ItemType Directory -Force -Path (Split-Path $full) | Out-Null
    [IO.File]::WriteAllText($full, $Text)
}
function Invoke-TestGit { & git -C (Join-Path $root 'repo') -c user.name=test -c user.email=test@example.invalid -c commit.gpgsign=false -c core.autocrlf=false @args | Out-Null; if ($LASTEXITCODE -ne 0) { throw "git $args failed" } }
function Get-Hash([string] $Text) { return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($Text))).ToLowerInvariant() }

$sourceText = "class Foo<T> { }`n"
$fixtureText = "{ `"output`": [1], `"start`": { `"source`": `"official`", `"code`": `"foo/train.py`" } }`n"
function New-Evidence {
    $hash = Get-Hash $fixtureText
    $reference = @{ check = 'ModelDone'; model = $model; outcome = 'Passed'; referenceKind = 'official'; fixture = 'tests/foo.json'; fixtureSha256 = $hash }
    return @(
        ($reference + @{ point = 'output'; test = 'N.T.Output'; quantities = @('output') }),
        ($reference + @{ point = 'trainingStep'; test = 'N.T.Step'; quantities = @('loss', 'gradients', 'weights') }),
        @{ check = 'ModelDone'; model = $model; outcome = 'Passed'; point = 'builder'; test = 'N.T.Builder'; quantities = @('train', 'predict', 'saveLoad', 'clone', 'trainAfterLoad') },
        @{ check = 'ModelDoneInventory'; model = $model; test = 'N.T.Inventory'; requiresChangedSettings = $false; optionsType = 'N.A.FooOptions'; optionBases = @('N.A.BaseOptions`1')
            options = @(@{ name = 'Rate'; exempt = $false }, @{ name = 'Seed'; exempt = $true }); members = @(@{ name = 'Predict'; tests = @('N.T.Feature') }) },
        @{ check = 'OptionSensitivity'; model = $model; property = 'Rate'; outcome = 'Sensitive'; test = 'N.T.Options(option: "Rate")' },
        @{ check = 'PaperDefaults'; model = $null; property = 'N.A.FooOptions'; outcome = 'Matches'; test = 'N.T.Defaults' },
        ($reference + @{ point = 'start'; test = 'N.T.Start'; quantities = @('weights'); startSource = 'official' }))
}
function Write-Run([object[]] $Evidence, [hashtable] $Outcomes = @{}) {
    Write-File 'run/a/results.jsonl' ((($Evidence | ForEach-Object { ConvertTo-Json -InputObject $_ -Compress -Depth 6 }) -join "`n") + "`n")
    $rows = foreach ($test in 'Output', 'Step', 'Builder', 'Inventory', 'Feature', 'Start', 'Options(option: "Rate")', 'Options(option: "Depth")', 'Defaults') {
        $outcome = if ($Outcomes.ContainsKey($test)) { $Outcomes[$test] } else { 'Passed' }
        if ($outcome) { "<UnitTestResult testName=`"N.T.$([Security.SecurityElement]::Escape($test))`" outcome=`"$outcome`" />" }
    }
    Write-File 'run/a/tests.trx' "<TestRun xmlns=`"http://microsoft.com/schemas/VisualStudio/TeamTest/2010`"><Results>$($rows -join '')</Results></TestRun>"
}
function Reset-Case {
    Invoke-TestGit checkout -q -f base
    Invoke-TestGit clean -qfd
    Write-Run (New-Evidence)
}
function Invoke-Script([string[]] $More) {
    $output = (& $pwshPath -NoProfile -File $script -EvidenceDirectory (Join-Path $root 'run') -Repository (Join-Path $root 'repo') @More 2>&1 | Out-String)
    return [pscustomobject]@{ Exit = $LASTEXITCODE; Output = $output }
}
function Assert-Case([string] $Name, [int] $Expected, [scriptblock] $Change, [string] $Mentions = '') {
    Reset-Case
    & $Change
    $result = Invoke-Script @('-BaseCommit', 'base')
    if ($result.Exit -ne $Expected -or ($Mentions -and -not $result.Output.Contains($Mentions))) {
        $failures.Add("${Name}: exit $($result.Exit), expected $Expected (must mention '$Mentions')`n$($result.Output)")
    }
    else { Write-Host "ok: $Name" }
}
# The fixture says who states the start; the evidence repeats it.
function Write-Start([string] $Source, [string] $Kind, [string] $Claimed = $Source, [string] $Code = 'foo/train.py') {
    $text = ConvertTo-Json -Compress -Depth 4 -InputObject @{ output = @(1); start = @{ source = $Source; code = $Code; reason = 'only the inference code is public' } }
    Write-File 'repo/tests/foo.json' $text
    Edit-Evidence {
        param($e)
        foreach ($i in 0, 1, 6) { $e[$i].fixtureSha256 = Get-Hash $text }
        $e[6].referenceKind = $Kind
        $e[6].startSource = $Claimed
    }
}
# The run loses something and the author commits the record rebuilt from it: only the comparison with the base can object.
# Stands in for the GitHub CLI: a signature is good when the file next to it says so.
function Write-Speed([hashtable] $Change = @{}, [string] $Signature = 'good', [double] $Milliseconds = 1.0) {
    $receipt = @{
        schema = 1; model = $model; gpu = 'NVIDIA GeForce RTX 3090 Ti'; sources = @{
            'src/Foo.cs' = (Get-Hash $sourceText); 'src/Helper.cs' = (Get-Hash 'class Helper {}')
            'Directory.Packages.props' = (Get-Hash '<Project />')
        }
        measurements = @(
            @{ row = 'foo'; operation = 'train'; batch = 64; aiDotNetMs = $Milliseconds; pytorchMs = 2.0 },
            @{ row = 'foo'; operation = 'inference'; batch = 1; aiDotNetMs = 2.0; pytorchMs = 2.0 })
    }
    foreach ($key in $Change.Keys) { $receipt[$key] = $Change[$key] }
    Write-File 'repo/verification/speed/N.A.Foo-1.json' (ConvertTo-Json -InputObject $receipt -Depth 5)
    Write-File 'repo/verification/speed/N.A.Foo-1.sigstore.json' $Signature
}
function Assert-Speed([string] $Name, [bool] $Done, [scriptblock] $Change, [string] $Mentions = '') {
    Reset-Case
    & $Change
    $result = Invoke-Script @('-Write')
    $text = [IO.File]::ReadAllText((Join-Path $root $recordPath))
    $record = $text | ConvertFrom-Json
    $status = if ($Done) { 'VerifiedAgainstOfficialCode' } else { 'NotYetVerified' }
    if ($result.Exit -ne 0 -or $record.done -ne $Done -or $record.status -cne $status -or -not $text.Contains($Mentions)) { $failures.Add("${Name}: $($result.Output)`n$text") }
    else { Write-Host "ok: $Name" }
}
function Assert-Lost([string] $Name, [string] $Point, [scriptblock] $Lose, [string] $Why = '') {
    Assert-Case $Name 1 { & $Lose; [void] (Invoke-Script @('-Write')) } "'$Point' was proven and no longer is: $Why"
}
function Edit-Evidence([scriptblock] $Edit) {
    $evidence = New-Evidence
    & $Edit $evidence
    Write-Run $evidence
}

try {
    New-Item -ItemType Directory -Force -Path (Join-Path $root 'repo') | Out-Null
    & git init -q (Join-Path $root 'repo')
    if ($LASTEXITCODE -ne 0) { throw 'git init failed' }
    # In place of the GitHub CLI. Its exit code is all the checker reads.
    Write-File 'bin/gh.ps1' 'if ([IO.File]::ReadAllText($args[$args.IndexOf("--bundle") + 1]) -cne "good" -or "--deny-self-hosted-runners" -notin $args -or $args[$args.IndexOf("--source-ref") + 1] -cne "refs/heads/master") { exit 1 }; exit 0'
    $env:PATH = (Join-Path $root 'bin') + [IO.Path]::PathSeparator + $env:PATH
    Write-File 'repo/src/Foo.cs' $sourceText
    Write-File 'repo/src/Helper.cs' 'class Helper {}'
    Write-File 'repo/Directory.Packages.props' '<Project />'
    Write-File 'repo/tools/ModelDone/speed-sources.json' '{"shared":["Directory.Packages.props"],"models":{"Foo":["src/Helper.cs"]}}'
    Write-File 'repo/tests/foo.json' $fixtureText
    Write-File 'repo/src/DefectBaselines.cs' "class D {`n  // `"global::N.A.Foo<T>`"`n  `"global::N.A.FooBar<T>`",`n}`n"
    Invoke-TestGit add -A
    Write-Run (New-Evidence)
    $artifact = Join-Path $root 'artifact'
    $missing = Invoke-Script @('-OutputDirectory', $artifact)
    if ($missing.Exit -ne 1 -or -not $missing.Output.Contains('N.A.Foo-1.json: missing')) {
        throw "the first run must fail for a missing record: $($missing.Output)"
    }
    $first = Invoke-Script @('-Write')
    if ($first.Exit -ne 0) { throw "could not write the first record: $($first.Output)" }
    $good = [IO.File]::ReadAllText((Join-Path $root $recordPath))
    if ([IO.File]::ReadAllText((Join-Path $artifact 'verification/N.A.Foo-1.json')) -cne $good) {
        throw 'The first run did not publish the exact record needed for the next run.'
    }

    # Capture the filter without running a test project. Bar has no committed record, Foo already has one.
    Write-File 'bin/Capture-Filter.ps1' @'
$filter = $args[$args.IndexOf('--filter') + 1]
$directory = $env:AIDOTNET_PAPER_FIDELITY_RESULTS
if ($filter.Contains('StreamingStepTrainingTests.')) {
    $cases = @(
        'StreamingStepTrainingTests.StoppedAndResumedRun_MatchesUninterruptedRun',
        'StreamingStepTrainingTests.StoppedAndResumedRun_OnTheFusedPath_ContinuesTheOptimizerExactly',
        'StreamingDistributedEnablersTests.Resume_WithDropout_DrawsTheUninterruptedRunsMasks(worldSize: 1)',
        'StreamingDistributedEnablersTests.Resume_WithDropout_DrawsTheUninterruptedRunsMasks(worldSize: 2)'
    )
    $rows = $cases | ForEach-Object { "<UnitTestResult testName='N.$_' outcome='Passed'/>" }
    [IO.File]::WriteAllText((Join-Path $directory 'checkpoint-resume.trx'), "<TestRun><Results>$($rows -join '')</Results></TestRun>")
    exit 0
}
if ($filter -ceq 'Category=ModelDone') {
    [IO.File]::WriteAllText((Join-Path $directory 'inventory.jsonl'), '{"check":"ModelDoneInventory","model":"N.A.Bar`1"}')
} else {
    [IO.File]::WriteAllText((Join-Path $directory 'filter.txt'), $filter)
}
exit 0
'@
    Write-File 'bin/Select-Tests.ps1' @'
Set-Alias -Name dotnet -Value (Join-Path $PSScriptRoot 'Capture-Filter.ps1')
& $args[0] -ResultsDirectory $args[1] -RecordDirectory $args[2]
exit $LASTEXITCODE
'@
    $runner = Join-Path $PSScriptRoot 'Invoke-ModelDoneTests.ps1'
    $selection = Join-Path $root 'selection'
    & $pwshPath -NoProfile -File (Join-Path $root 'bin/Select-Tests.ps1') $runner $selection (Join-Path $root 'repo/verification')
    if ($LASTEXITCODE -ne 0) { throw 'Failed to select model option tests.' }
    $filter = [IO.File]::ReadAllText((Join-Path $selection 'filter.txt'))
    foreach ($class in 'GeneratedPaperDefaultsTests', 'BarTests', 'FooTests') {
        if (-not $filter.Contains("FullyQualifiedName~.Generated.$class.")) { throw "$class missing from $filter" }
    }
    Write-Host 'ok: first run publishes a missing record and selects new and existing models'
    $parsed = $good | ConvertFrom-Json
    $open = @($parsed.points.PSObject.Properties | Where-Object { -not $_.Value.proven } | ForEach-Object { $_.Name })
    if (($open -join ',') -cne 'speed' -or $parsed.done -or $parsed.status -cne 'NotYetVerified') { $failures.Add("the full run must leave only 'speed' open: $good") }
    Invoke-TestGit add -A
    Invoke-TestGit commit -q -m base
    Invoke-TestGit tag base

    Assert-Case 'an unchanged record passes' 0 { }
    Assert-Case 'a hand-written "done" fails' 1 { Write-File $recordPath ($good -replace '"done": false', '"done": true' -replace 'NotYetVerified', 'VerifiedAgainstOfficialCode') } 'differs from what this run shows'
    Assert-Case 'a hand-written proven point fails' 1 { Write-File $recordPath ($good -replace '"proven": false', '"proven": true') } 'differs from what this run shows'
    Assert-Case 'a record without any evidence fails' 1 { Write-File 'repo/verification/N.A.Other-1.json' ($good.Replace('N.A.Foo`1', 'N.A.Other`1')) } 'N.A.Other-1.json: differs'
    Assert-Case 'a deleted record fails' 1 { Remove-Item (Join-Path $root $recordPath) } 'missing'
    Assert-Case 'a record under another name is an error' 2 { Write-File 'repo/verification/Wrong.json' $good } 'does not belong'
    Assert-Case 'a run without test results is an error' 2 { Remove-Item (Join-Path $root 'run/a/tests.trx') } 'no test result'

    Assert-Lost 'a failed test proves nothing' 'output' { Write-Run (New-Evidence) @{ Output = 'Failed' } }
    Assert-Lost 'a skipped test proves nothing' 'output' { Write-Run (New-Evidence) @{ Output = 'NotExecuted' } }
    Assert-Lost 'evidence of a test that did not run proves nothing' 'builder' { Write-Run (New-Evidence) @{ Builder = '' } }
    Assert-Lost 'a changed fixture must be measured again' 'output' { Write-File 'repo/tests/foo.json' '{ "output": [2] }' }
    Assert-Lost 'a step without gradients is not a training step' 'trainingStep' { Edit-Evidence { param($e) $e[1].quantities = @('loss', 'weights') } }
    Assert-Lost 'an unknown reference kind is not a reference' 'output' { Edit-Evidence { param($e) $e[0].referenceKind = 'ours' } }
    Assert-Lost 'a dead option is a fault' 'options' { Edit-Evidence { param($e) $e[4].outcome = 'Insensitive' } }
    Assert-Lost 'sensitivity test failed' 'options' { Write-Run (New-Evidence) @{ 'Options(option: "Rate")' = 'Failed' } }
    Assert-Lost 'a missing theory case cannot borrow another pass' 'options' { Write-Run (New-Evidence) @{ 'Options(option: "Rate")' = '' } }
    Assert-Lost 'a skipped defaults test is unproven' 'options' { Write-Run (New-Evidence) @{ Defaults = 'NotExecuted' } }
    Assert-Lost 'defaults test missing' 'options' { Write-Run (New-Evidence) @{ Defaults = '' } }
    Assert-Lost 'sensitivity has no test identity' 'options' { Edit-Evidence { param($e) $e[4].Remove('test') } }
    Assert-Lost 'defaults have no test identity' 'options' { Edit-Evidence { param($e) $e[5].Remove('test') } }
    Assert-Lost 'an option nobody measured is a fault' 'options' { Edit-Evidence { param($e) $e[3].options += @{ name = 'Depth'; exempt = $false } } }
    Assert-Lost 'a default that differs from the paper is a fault' 'options' { Edit-Evidence { param($e) $e[5].outcome = 'Mismatch' } }
    Assert-Lost 'a public member without a test is a fault' 'features' { Edit-Evidence { param($e) $e[3].members += @{ name = 'Export'; tests = @() } } }
    Assert-Lost 'a member whose test fails is a fault' 'features' { Write-Run (New-Evidence) @{ Feature = 'Failed' } }
    Assert-Lost 'a builder test without saving is incomplete' 'builder' { Edit-Evidence { param($e) $e[2].quantities = @('train', 'predict', 'clone', 'trainAfterLoad') } }
    Assert-Lost 'a failed start test proves nothing' 'start' { Write-Run (New-Evidence) @{ Start = 'Failed' } }
    Assert-Lost 'a start nobody measured is open' 'start' { Edit-Evidence { param($e) $e[6].point = 'other' } }
    Assert-Lost 'an assumed start is not proven' 'start' { Write-Start 'assumed' 'approximation' } 'the start is assumed: only the inference code is public'
    Assert-Lost 'an assumed start cannot be claimed as official' 'start' { Write-Start 'assumed' 'official' 'official' } 'N.T.Start claims another source'
    Assert-Lost 'the reference kind must fit the source of the start' 'start' { Write-Start 'paper' 'official' } 'N.T.Start claims another source'
    Assert-Lost 'an official start must name its code' 'start' { Write-Start 'official' 'official' -Code '' } 'tests/foo.json does not say where'
    Assert-Lost 'a list entry for the model is a fault' 'lists' { Write-File 'repo/src/DefectBaselines.cs' "`"global::N.A.Foo<T>`",`n" }
    $newList = { Write-File 'repo/tests/NewBaseline.txt' "1`tDefaults|$model|Options.Rate=1`n"; Invoke-TestGit add -A }
    Assert-Case 'a gap on a list this change introduces is not a lost point' 0 { & $newList; [void] (Invoke-Script @('-Write')) }
    Assert-Case 'the record has to name a gap on a new list' 1 { & $newList } 'differs from what this run shows'
    Assert-Lost 'a new list does not hide an entry on an old one' 'lists' { & $newList; Write-File 'repo/src/DefectBaselines.cs' "`"N.A.Foo<T>::Rate`",`n" }
    Assert-Case 'a new list without an entry for the model changes nothing' 0 { Write-File 'repo/tests/NewBaseline.txt' "1`tDefaults|N.A.Elsewhere|Options.Rate=1`n"; Invoke-TestGit add -A }
    Assert-Lost 'a new list does not hide an old one with the same file name' 'lists' { Write-File 'repo/tests/DefectBaselines.cs' "`"N.A.Elsewhere`",`n"; Write-File 'repo/src/DefectBaselines.cs' "`"global::N.A.Foo<T>`",`n"; Invoke-TestGit add -A }
    Assert-Lost 'a list entry for the options class is a fault' 'lists' { Write-File 'repo/src/DefectBaselines.cs' "`"N.A.FooOptions::Rate`",`n" }
    Assert-Lost 'a list entry for an inherited option is a fault' 'lists' { Write-File 'repo/src/DefectBaselines.cs' "`"N.A.BaseOptions<T>.Rate`",`n" }
    Assert-Case 'an entry for the base class as a whole is not about this model' 0 { Write-File 'repo/src/DefectBaselines.cs' "`"N.A.BaseOptions<T>`",`n" }
    Assert-Case 'fitted state replaces gradients for a model without them' 0 { Edit-Evidence { param($e) $e[1].quantities = @('fittedState', 'predictions') } }

    # The scoreboard: every enrolled model, with or without a record.
    function Assert-Board([string] $Name, [string] $Row, [scriptblock] $Change) {
        Reset-Case
        & $Change
        $board = Join-Path $root 'board'
        $result = Invoke-Script @('-ScoreboardDirectory', $board)
        $table = if ($result.Exit -eq 0) { [IO.File]::ReadAllText((Join-Path $board 'scoreboard.tsv')) } else { '' }
        if (-not $table.Contains($Row.Replace(' ', "`t") + "`n")) { $failures.Add("${Name}: expected '$Row'`n$table`n$($result.Output)") }
        else { Write-Host "ok: $Name" }
    }
    $other = 'N.A.Other`1'
    function Add-Other([object[]] $More = @()) {
        $enrolled = @{ check = 'ModelInventory'; model = $other; test = 'N.T.Inventory'; requiresChangedSettings = $false; optionsType = 'N.A.OtherOptions'; optionBases = @()
            options = @(@{ name = 'Rate'; exempt = $false }); members = @(@{ name = 'Predict'; tests = @() }) }
        Write-Run (@(New-Evidence) + $enrolled + $More)
    }
    function New-Lifecycle([string] $Step, [string] $Outcome = 'Matches') { return @{ check = 'Lifecycle'; model = $other; property = "Double.$Step"; outcome = $Outcome; failure = $null; test = 'N.T.Builder' } }
    $steps = 'Train', 'Reload', 'Copy', 'ResultClone', 'TrainAfterLoad'
    Assert-Board 'a model that lacks only speed is correct' "A $model proven proven proven proven proven - proven proven Correct" { }
    function Add-NetworkSettings([string[]] $Names) {
        $e = New-Evidence
        $e[3].requiresChangedSettings = $true
        foreach ($name in $Names) {
            $e += @{ check = 'ChangedSettings'; model = $model; property = $name; outcome = 'Matches'
                failure = $null; test = 'N.T.Options(option: "Rate")' }
        }
        Write-Run $e
    }
    Assert-Board 'missing applicability metadata is not a negative declaration' "A $model proven proven - proven proven - proven proven Open" {
        Edit-Evidence { param($e) $e[3].Remove('requiresChangedSettings') }
    }
    Assert-Board 'a network with no changed settings row stays open' "A $model proven proven - proven proven - proven proven Open" {
        Add-NetworkSettings @()
    }
    Assert-Board 'different precisions cannot supply missing changed settings' "A $model proven proven - proven proven - proven proven Open" {
        Add-NetworkSettings @('Single.Unchanged', 'Double.LearningRate')
    }
    Assert-Board 'a network with both control and changed rate can prove options' "A $model proven proven proven proven proven - proven proven Correct" {
        Add-NetworkSettings @('Double.Unchanged', 'Double.LearningRate')
    }
    Assert-Board 'a nontraining network needs a passed explicit capability check' "A $model proven proven proven proven proven - proven proven Correct" {
        $e = New-Evidence
        $e[3].requiresChangedSettings = $true
        Write-Run ($e + @{ check = 'ChangedSettings'; model = $model; property = 'Double.SupportsTraining'
            outcome = 'NotApplicable'; failure = 'SupportsTraining=false'; test = 'N.T.Options(option: "Rate")' })
    }
    function Add-SettingsResult([string] $Outcome, [string] $Reason, [string] $Test = 'N.T.Options(option: "Rate")') {
        Write-Run (@(New-Evidence) + @{ check = 'ChangedSettings'; model = $model; property = 'All'
            outcome = $Outcome; failure = $Reason; test = $Test })
    }
    Assert-Board 'a model above the compiled settings limit has no evidence for that check' "A $model proven proven - proven proven - proven proven Open" {
        Add-SettingsResult 'NotMeasured' '20000001 parameters, more than 20000000'
    }
    Assert-Board 'a known changed setting failure is failing even with a passing fixture' "A $model proven proven failing proven proven - proven proven Open" {
        Add-SettingsResult 'Failed' 'ignored change'
    }
    Assert-Board 'matching changed settings need a test result' "A $model proven proven - proven proven - proven proven Open" {
        Add-SettingsResult 'Matches' '' 'N.T.Absent'
    }
    Assert-Board 'matching changed settings keep a measured options point' "A $model proven proven proven proven proven - proven proven Correct" {
        Add-SettingsResult 'Matches' ''
    }
    Assert-Board 'a feature test that did not run is no evidence' "A $model proven proven proven - proven - proven proven Open" { Write-Run (New-Evidence) @{ Feature = '' } }
    Assert-Board 'a feature test that failed is failing' "A $model proven proven proven failing proven - proven proven Open" { Write-Run (New-Evidence) @{ Feature = 'Failed' } }
    Assert-Board 'a reference test without a result is no evidence' "A $model - proven proven proven proven - proven proven Open" { Write-Run (New-Evidence) @{ Output = '' } }
    Assert-Board 'a reference test that failed is failing' "A $model failing proven proven proven proven - proven proven Open" { Write-Run (New-Evidence) @{ Output = 'Failed' } }
    Assert-Board 'a builder test without a result is no evidence' "A $model proven proven proven proven - - proven proven Open" { Write-Run (New-Evidence) @{ Builder = '' } }
    Assert-Board 'defaults without a result are no evidence' "A $model proven proven - proven proven - proven proven Open" { Write-Run (New-Evidence) @{ Defaults = '' } }
    Assert-Board 'defaults whose test failed are failing' "A $model proven proven failing proven proven - proven proven Open" { Write-Run (New-Evidence) @{ Defaults = 'Failed' } }
    Assert-Board 'an earlier scoreboard among the evidence is not read' "A $model proven proven proven proven proven - proven proven Correct" {
        Write-File 'run/model-scoreboard/open-points.jsonl' "{`"model`":`"$model`",`"point`":`"output`"}`n" }
    Assert-Board 'a model without a reference test is enrolled with no evidence' "A $other - - - - - - proven - Open" { Add-Other }
    Assert-Board 'a dead option is failing' "A $other - - failing - - - proven - Open" { Add-Other @{ check = 'OptionSensitivity'; model = $other; property = 'Rate'; outcome = 'Insensitive'; test = 'N.T.Options(option: "Rate")' } }
    Assert-Board 'an option the harness could not measure is no evidence' "A $other - - - - - - proven - Open" { Add-Other @{ check = 'OptionSensitivity'; model = $other; property = 'Rate'; outcome = 'NonDeterministic'; test = 'N.T.Options(option: "Rate")' } }
    Assert-Board 'the family check proves the builder point' "A $other - - - - proven - proven - Open" { Add-Other @($steps | ForEach-Object { New-Lifecycle $_ }) }
    Assert-Board 'a family check whose test has no result is no evidence' "A $other - - - - - - proven - Open" { Add-Other @($steps | ForEach-Object { (New-Lifecycle $_) + @{ } } | ForEach-Object { $_.test = 'N.T.Absent'; $_ }) }
    Assert-Board 'a family check without a second training is incomplete' "A $other - - - - - - proven - Open" { Add-Other @($steps[0..3] | ForEach-Object { New-Lifecycle $_ }) }
    Assert-Board 'copying the underlying model alone does not prove result cloning' "A $other - - - - - - proven - Open" {
        Add-Other @('Train', 'Reload', 'Copy', 'TrainAfterLoad' | ForEach-Object { New-Lifecycle $_ })
    }
    Assert-Board 'a result clone mismatch remains a failure' "A $other - - - - failing - proven - Open" {
        Add-Other (@('Train', 'Reload', 'Copy', 'TrainAfterLoad' | ForEach-Object { New-Lifecycle $_ }) + (New-Lifecycle 'ResultClone' 'Failed'))
    }
    Assert-Board 'partial lifecycles from different precisions cannot complete each other' "A $other - - - - - - proven - Open" {
        $single = @('Train', 'Reload' | ForEach-Object { $row = New-Lifecycle $_; $row.property = "Single.$_"; $row })
        Add-Other ($single + @('Train', 'Copy', 'ResultClone', 'TrainAfterLoad' | ForEach-Object { New-Lifecycle $_ }))
    }
    Assert-Board 'partial lifecycles from different tests cannot complete each other' "A $other - - - - - - proven - Open" {
        $rows = @($steps | ForEach-Object { New-Lifecycle $_ })
        $rows[1].test = 'N.T.Feature'
        Add-Other $rows
    }
    Assert-Board 'a complete run cannot hide an incomplete configuration' "A $other - - - - - - proven - Open" {
        $partial = New-Lifecycle 'Train'
        $partial.property = 'Builder.Double.Train'
        Add-Other (@($steps | ForEach-Object { New-Lifecycle $_ }) + $partial)
    }
    Assert-Board 'a complete run cannot hide an unmeasured train' "A $other - - - - - - proven - Open" {
        $partial = New-Lifecycle 'Train' 'NotMeasured'
        $partial.property = 'Single.Train'
        Add-Other (@($steps | ForEach-Object { New-Lifecycle $_ }) + $partial)
    }
    Assert-Board 'a measured network cannot hide a fixture that skipped the whole builder lane' "A $other - - - - - - proven - Open" {
        # NeuralNetworkModelTestBase records the entire lane as Builder when targets do not align.
        $skipped = New-Lifecycle 'Train' 'NotMeasured'
        $skipped.property = 'Builder'
        $skipped.failure = 'its answers are not one per input row'
        Add-Other (@($steps | ForEach-Object { New-Lifecycle $_ }) + $skipped)
    }
    Assert-Board 'two complete precisions prove the builder point' "A $other - - - - proven - proven - Open" {
        $single = @($steps | ForEach-Object { $row = New-Lifecycle $_; $row.property = "Single.$_"; $row })
        Add-Other ($single + @($steps | ForEach-Object { New-Lifecycle $_ }))
    }
    Assert-Board 'two partial builder measurements cannot supply one complete lifecycle' "A $other - - - - - - proven - Open" {
        $first = (New-Evidence)[2]
        $first.model = $other
        $first.quantities = @('train', 'predict')
        $second = (New-Evidence)[2]
        $second.model = $other
        $second.test = 'N.T.Feature'
        $second.quantities = @('saveLoad', 'clone', 'trainAfterLoad')
        Add-Other @($first, $second)
    }
    Assert-Board 'a complete run cannot hide a reload without training' "A $other - - - - - - proven - Open" {
        $partial = New-Lifecycle 'Reload'
        $partial.property = 'Single.Reload'
        Add-Other (@($steps | ForEach-Object { New-Lifecycle $_ }) + $partial)
    }
    Assert-Board 'a separate network prediction check does not require a builder train' "A $other - - - - proven - proven - Open" {
        $raw = @('Predict', 'Reload', 'Copy' | ForEach-Object { $row = New-Lifecycle $_; $row.property = "Single.$_"; $row })
        Add-Other (@($steps | ForEach-Object { New-Lifecycle $_ }) + $raw)
    }
    Assert-Board 'different answers after loading are failing' "A $other - - - - failing - proven - Open" { Add-Other @((New-Lifecycle 'Train'), (New-Lifecycle 'Reload' 'Failed')) }
    Assert-Board 'a list entry is failing' "A $other - - - - - - failing - Open" { Add-Other; Write-File 'repo/src/DefectBaselines.cs' "`"global::N.A.Other<T>`",`n" }
    Assert-Board 'a feature point without features does not apply' "A $model proven proven proven n/a proven - proven proven Correct" { Edit-Evidence { param($e) $e[3].members = @() } }
    Assert-Speed 'a model without features of its own can be done' $true { Edit-Evidence { param($e) $e[3].members = @() }; Write-Speed } 'notApplicable'
    Assert-Board 'a model without an options class keeps the point open' "A $model proven proven - proven proven - proven proven Open" { Edit-Evidence { param($e) $e[3].optionsType = $null; $e[3].options = @() } }
    Assert-Board 'running uncompiled on purpose does not open the builder point' "A $other - - - - proven - proven - Open" { Add-Other (@($steps | ForEach-Object { New-Lifecycle $_ }) + (New-Lifecycle 'Compiled' 'NotMeasured')) }
    Assert-Case 'an enrolled model needs no record' 0 { Add-Other }

    Assert-Speed 'a fast model with a signed receipt is done' $true { Write-Speed }
    $manifest = 'repo/tools/ModelDone/speed-sources.json'
    $ordinary = [IO.File]::ReadAllText((Join-Path $root $manifest))
    $scoped = ($ordinary | ConvertFrom-Json -AsHashtable)
    $scoped.pilots = @{ $model = @{ scope = 'stage'; row = 'foo'; batch = 64; inference = @(1) } }
    Assert-Speed 'token stage evidence cannot certify the full model' $false { Write-File $manifest (ConvertTo-Json -InputObject $scoped -Depth 8); Write-Speed } 'measures a stage only'
    $scoped.pilots[$model].scope = 'model'
    Assert-Speed 'every pilot row must have all launches' $false { Write-File $manifest (ConvertTo-Json -InputObject $scoped -Depth 8); Write-Speed } 'missing or unexpected full-model'
    $matchedRows = @(
        @{ row = 'foo'; operation = 'train'; batch = 64; launches = 9; aiDotNetMs = 1.0; pytorchMs = 2.0 },
        @{ row = 'foo'; operation = 'inference'; batch = 1; launches = 9; aiDotNetMs = 1.0; pytorchMs = 2.0 })
    Assert-Speed 'matched complete model evidence qualifies' $true { Write-File $manifest (ConvertTo-Json -InputObject $scoped -Depth 8); Write-Speed @{ measurements = $matchedRows } }
    $matchedRows[1].row = 'another-pilot'
    Assert-Speed 'another pilot cannot fill an inference row' $false { Write-File $manifest (ConvertTo-Json -InputObject $scoped -Depth 8); Write-Speed @{ measurements = $matchedRows } } 'missing or unexpected full-model'
    Assert-Speed 'a dependency version change invalidates the receipt' $false { Write-Speed; Write-File 'repo/Directory.Packages.props' '<Project><ItemGroup /></Project>' } 'Directory.Packages.props'
    Write-File 'repo/Directory.Packages.props' '<Project />'
    Assert-Speed 'a receipt without a valid signature proves nothing' $false { Write-Speed -Signature 'forged' } 'could not be verified'
    Assert-Speed 'a receipt without a signature proves nothing' $false { Write-Speed; Remove-Item (Join-Path $root 'repo/verification/speed/N.A.Foo-1.sigstore.json') } 'no signed speed receipt'
    Assert-Speed 'a slower model is not done' $false { Write-Speed -Milliseconds 2.1 } 'foo train 64: 2.1 ms'
    Assert-Speed 'the receipt of another model proves nothing' $false { Write-Speed @{ model = 'N.A.Bar`1' } } 'not a receipt for this model'
    Assert-Speed 'another graphics card proves nothing' $false { Write-Speed @{ gpu = 'NVIDIA GeForce RTX 3080' } } 'measured on'
    Assert-Speed 'a receipt without inference is incomplete' $false { Write-Speed @{ measurements = @(@{ row = 'foo'; operation = 'train'; batch = 1; aiDotNetMs = 1.0; pytorchMs = 2.0 }) } } 'not both measured'
    Assert-Speed 'a changed runtime helper invalidates the receipt' $false { Write-Speed; Write-File 'repo/src/Helper.cs' 'class Helper { int x; }' } 'src/Helper.cs'
    Write-File 'repo/src/Helper.cs' 'class Helper {}'
    Assert-Speed 'a changed model must be measured again' $false { Write-Speed; Write-File 'repo/src/Foo.cs' "class Foo<T> { int x; }`n" } 'changed since the measurement'
    Assert-Speed 'a new part of the model must be measured' $false { Write-Speed; Write-File 'repo/src/Foo.More.cs' "partial class Foo<T> { }`n"; Invoke-TestGit add -A } 'src/Foo.More.cs'
}
finally {
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue }
}

if ($failures.Count -gt 0) { $failures | ForEach-Object { Write-Host "FAILED $_" }; exit 1 }
Write-Host 'Update-ModelRecords: every case behaves.'
exit 0
