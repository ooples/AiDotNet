<#
.SYNOPSIS
    Checks that Compare-KnownProblems.ps1 fails when a list grows and passes when it does not.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'Compare-KnownProblems.ps1'
$root = Join-Path ([IO.Path]::GetTempPath()) "known-problems-$([guid]::NewGuid().ToString('N'))"
$failures = [Collections.Generic.List[string]]::new()
$pwshPath = (Get-Command pwsh -CommandType Application | Select-Object -First 1).Source

function Invoke-TestGit { & git -C $root -c user.name=test -c user.email=test@example.invalid -c commit.gpgsign=false -c core.autocrlf=false @args | Out-Null; if ($LASTEXITCODE -ne 0) { throw "git $args failed" } }
function Write-File([string] $Path, [string] $Text) {
    $full = Join-Path $root $Path
    New-Item -ItemType Directory -Force -Path (Split-Path $full) | Out-Null
    [IO.File]::WriteAllText($full, $Text)
}
function New-Lists([string[]] $Runtime, [string[]] $Untested, [string] $Counted) {
    Write-File 'tests/Base/RuntimeFidelityBaseline.cs' ("class RuntimeFidelityBaseline {`n  // { `"Commented::Out`", X.Y },`n  static readonly object OptionSensitivity =`n    new Dictionary<string, X>(StringComparer.Ordinal)`n    {`n" + (($Runtime | ForEach-Object { "      $_,`n" }) -join '') + "    };`n}`n")
    Write-File 'src/Gen/DefectBaselines.cs' ("class DefectBaselines {`n  static readonly HashSet<string> UntestedModels =`n    new HashSet<string>(StringComparer.Ordinal)`n    {`n" + (($Untested | ForEach-Object { "      `"$_`",`n" }) -join '') + "    };`n}`n")
    Write-File 'src/ElementWiseBaseline.txt' "# header`n$Counted`n"
}
function New-FailingTests([string[]] $Tests, [string[]] $Shards = @('Unit A')) {
    $failures = @($Tests | ForEach-Object { $class = $_.Substring(0, $_.LastIndexOf('.')); @{ identity = "${class}::$_" } })
    Write-File '.github/ci-test-baseline.json' (ConvertTo-Json -Depth 4 -InputObject @{ failures = $failures; shards = @($Shards | ForEach-Object { @{ name = $_; conclusion = 'failure' } }) })
}
function Assert-Exit([string] $Name, [int] $Expected, [scriptblock] $Change, [string] $Mentions = '', [string] $Base = 'base') {
    Invoke-TestGit checkout -q -f $Base
    Invoke-TestGit clean -qfd
    & $Change
    Invoke-TestGit add -A
    Invoke-TestGit commit -q --allow-empty -m $Name
    $output = (& $pwshPath -NoProfile -File $script -BaseCommit $Base -Repository $root 2>&1 | Out-String)
    $code = $LASTEXITCODE
    if ($code -ne $Expected -or ($Mentions -and -not $output.Contains($Mentions))) {
        $failures.Add("${Name}: exit $code, expected $Expected (must mention '$Mentions')`n$output")
    }
    else { Write-Host "ok: $Name" }
}

try {
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    & git init -q $root
    if ($LASTEXITCODE -ne 0) { throw 'git init failed' }
    $a = '{ "N.A.Foo`1::Rate", X.Insensitive }'
    $b = '{ "N.A.Foo`1::Depth", X.Insensitive }'
    New-Lists @($a, $b) @('global::N.A.Bar<T>') "2`tADNELEM001|N.A.Foo<T>.Run(int)"
    $kept = '[OptionBehaviourExempt("Kept, see [1] // here.", ModelType = typeof(N.A.Foo<>))]'
    function New-Options([string] $Attributes, [string] $Class = 'O') {
        return "/// <see cref=`"OptionBehaviourExemptAttribute`"/> on a class like this`nclass $Class {`n  $Attributes`n  [Other(`"x`")]`n  public int Pace { get; set; } = 1;`n}`n"
    }
    Write-File 'src/Options.cs' (New-Options $kept)
    New-FailingTests @('N.A.FooTests.Runs', 'N.A.FooTests.Stops')
    Invoke-TestGit add -A
    Invoke-TestGit commit -q -m base
    Invoke-TestGit tag base

    $counted = "2`tADNELEM001|N.A.Foo<T>.Run(int)"
    Assert-Exit 'an unchanged list passes' 0 { }
    Assert-Exit 'a shorter list passes' 0 { New-Lists @($a) @() $counted } 'Removed entries: 2'
    Assert-Exit 'a new runtime entry fails' 1 { New-Lists @($a, $b, '{ "N.A.Foo`1::Heads", X.Insensitive }') @('global::N.A.Bar<T>') $counted } 'Foo`1::Heads'
    Assert-Exit 'a swapped entry fails although the list is no longer' 1 { New-Lists @($a, '{ "N.A.Foo`1::Heads", X.Insensitive }') @('global::N.A.Bar<T>') $counted } 'Foo`1::Heads'
    Assert-Exit 'a new generator entry fails' 1 { New-Lists @($a, $b) @('global::N.A.Bar<T>', 'global::N.A.Baz<T>') $counted } 'Baz<T>'
    Assert-Exit 'a higher count fails' 1 { New-Lists @($a, $b) @('global::N.A.Bar<T>') "3`tADNELEM001|N.A.Foo<T>.Run(int)" } '2 -> 3'
    Assert-Exit 'a lower count passes' 0 { New-Lists @($a, $b) @('global::N.A.Bar<T>') "1`tADNELEM001|N.A.Foo<T>.Run(int)" }
    Assert-Exit 'a moved class keeps its entries' 0 { New-Lists @(($a -replace 'N\.A\.', 'N.B.C.'), ($b -replace 'N\.A\.', 'N.B.C.')) @('global::N.B.C.Bar<T>') "2`tADNELEM001|N.B.C.Foo<T>.Run(int)" }
    Assert-Exit 'a copy in another namespace fails' 1 { New-Lists @($a, $b, ($a -replace 'N\.A\.', 'N.B.')) @('global::N.A.Bar<T>') $counted } 'N.B.Foo`1::Rate'
    Assert-Exit 'a changed outcome is reported' 0 { New-Lists @(($a -replace 'Insensitive', 'OptionsNotHeld'), $b) @('global::N.A.Bar<T>') $counted } 'Changed outcomes: 1'
    Assert-Exit 'a list in a new file fails' 1 { Write-File 'src/Gen/OtherBaselines.cs' 'class O { static HashSet<string> More = new HashSet<string>() { "N.A.Foo<T>" }; }' } 'OtherBaselines.cs / More'
    Assert-Exit 'inline array initializers fail closed' 2 { Write-File 'src/Gen/DefectBaselines.cs' 'class D { static string[] More = { "N.A.Foo<T>" }; }' }
    Assert-Exit 'another directory cannot hide a new entry' 1 { Write-File 'src/Gen/RuntimeFidelityBaseline.cs' 'class D { static HashSet<string> OptionSensitivity = new() { "Hidden" }; }' } 'src/Gen/RuntimeFidelityBaseline.cs / OptionSensitivity'
    Assert-Exit 'a verbatim first entry cannot hide a list' 2 { Write-File 'tests/Base/RuntimeFidelityBaseline.cs' 'class D { static string[] OptionSensitivity = { @"Hidden" }; }' } 'unsupported string initializer'
    Assert-Exit 'an expression-bodied list cannot escape comparison' 2 { Write-File 'tests/Base/RuntimeFidelityBaseline.cs' 'class D { static string[] OptionSensitivity => new[] { "Hidden" }; }' } 'unsupported string initializer'
    Assert-Exit 'an entry the parser cannot read is an error' 2 { Write-File 'src/Gen/DefectBaselines.cs' "class D { static string[] More => [`n  `"N.A.Foo<T>`",`n ];`n}`n" }
    Assert-Exit 'a new known failing test fails' 1 { New-FailingTests @('N.A.FooTests.Runs', 'N.A.FooTests.Stops', 'N.A.FooTests.Waits') } 'FooTests.Waits'
    Assert-Exit 'a swapped failing test fails' 1 { New-FailingTests @('N.A.FooTests.Runs', 'N.A.FooTests.Waits') } 'FooTests.Waits'
    Assert-Exit 'a new known failing shard fails' 1 { New-FailingTests @('N.A.FooTests.Runs', 'N.A.FooTests.Stops') @('Unit A', 'Unit B') } 'Unit B'
    Assert-Exit 'a shorter list of failing tests passes' 0 { New-FailingTests @('N.A.FooTests.Runs') } 'Removed entries: 1'
    Assert-Exit 'a moved test class keeps its entries' 0 { New-FailingTests @('N.B.C.FooTests.Runs', 'N.B.C.FooTests.Stops') }
    Assert-Exit 'an empty list of failing tests passes' 0 { New-FailingTests @() @() }
    Assert-Exit 'deleting the list of failing tests fails' 1 { Remove-Item (Join-Path $root '.github/ci-test-baseline.json') } 'Empty its lists instead'
    Assert-Exit 'a list of failing tests that cannot be read is an error' 2 { Write-File '.github/ci-test-baseline.json' '{ "shards": [], "failures": [{ "name": "x" }] }' } 'identity'
    $extra = '[AiDotNet.Attributes.OptionBehaviourExempt("Too " + "slow to show.")]'
    $file = '.github/accepted-option-exemptions.json'
    function New-Acceptance([string] $Exemption, [string] $Reason, [string] $Because) {
        return ConvertTo-Json -InputObject @(@{ exemption = $Exemption; reason = $Reason; acceptedBecause = $Because })
    }
    $because = 'Checked by hand: the unit test covers it.'
    Assert-Exit 'a new exemption fails and says how to accept it' 1 { Write-File 'src/Options.cs' (New-Options "$kept`n  $extra") } $file
    Assert-Exit 'a new exemption in a new file fails' 1 { Write-File 'src/More.cs' (New-Options $extra 'P') } 'P.Pace'
    Assert-Exit 'an accepted exemption passes' 0 { Write-File 'src/Options.cs' (New-Options "$kept`n  $extra"); Write-File $file (New-Acceptance 'O.Pace' 'Too slow to show.' $because) } '1 accepted'
    Assert-Exit 'an acceptance of another reason fails' 1 { Write-File 'src/Options.cs' (New-Options "$kept`n  $extra"); Write-File $file (New-Acceptance 'O.Pace' 'Something else.' $because) } 'O.Pace'
    Assert-Exit 'an acceptance of another option fails' 1 { Write-File 'src/Options.cs' (New-Options "$kept`n  $extra"); Write-File $file (New-Acceptance 'O.Speed' 'Too slow to show.' $because) } 'O.Pace'
    Assert-Exit 'an acceptance without a written reason is an error' 2 { Write-File 'src/Options.cs' (New-Options "$kept`n  $extra"); Write-File $file (New-Acceptance 'O.Pace' 'Too slow to show.' '<why the owner agrees>') } 'acceptedBecause'
    Assert-Exit 'an exemption widened to every model fails' 1 { Write-File 'src/Options.cs' (New-Options '[OptionBehaviourExempt("Kept, see [1] // here.")]') } 'O.Pace'
    Assert-Exit 'an exemption swapped to another model fails' 1 { Write-File 'src/Options.cs' (New-Options ($kept -replace 'Foo', 'Bar')) } 'for Bar<>'
    Assert-Exit 'a duplicated exemption fails' 1 { Write-File 'src/More.cs' (New-Options $kept) } 'O.Pace for Foo<>'
    Assert-Exit 'an exemption in a combined attribute list is read' 1 { Write-File 'src/Options.cs' (New-Options "$kept`n  [Obsolete, OptionBehaviourExempt(`"Hidden.`"), Other]") } 'O.Pace: Hidden.'
    Assert-Exit 'an exemption the parser cannot read is an error' 2 { Write-File 'src/Options.cs' ("using Skip = AiDotNet.Attributes.OptionBehaviourExemptAttribute;`n" + (New-Options '[Skip("reason")]')) }
    Assert-Exit 'a moved exemption passes' 0 { Remove-Item (Join-Path $root 'src/Options.cs'); Write-File 'src/Sub/Options.cs' (New-Options ($kept -replace 'N\.A\.', 'N.B.')) }
    $listsFile = '.github/accepted-problem-lists.json'
    $newList = 'src/NewCheckBaseline.txt'
    $start = "# header`n2`tN.A.Foo<T>.Rate`n1`tN.A.Foo<T>.Depth`n"
    function New-ListAcceptance([string] $List, [string] $Because = 'The check is new; these cases existed before it.') {
        return ConvertTo-Json -InputObject @(@{ list = $List; acceptedBecause = $Because })
    }
    Assert-Exit 'a new list without an acceptance fails' 1 { Write-File $newList $start } $listsFile
    Assert-Exit 'an accepted new list passes' 0 { Write-File $newList $start; Write-File $listsFile (New-ListAcceptance $newList) } "$newList (2 entries)"
    Assert-Exit 'an accepted new list in code passes' 0 { Write-File 'src/Gen/OtherBaselines.cs' 'class O { static HashSet<string> More = new HashSet<string>() { "N.A.Foo<T>" }; }'; Write-File $listsFile (New-ListAcceptance 'src/Gen/OtherBaselines.cs / More') } 'OtherBaselines.cs / More (1 entries)'
    Assert-Exit 'an acceptance of another list fails' 1 { Write-File $newList $start; Write-File $listsFile (New-ListAcceptance 'src/OtherBaseline.txt') } 'N.A.Foo<T>.Rate'
    Assert-Exit 'an acceptance of a list without a written reason is an error' 2 { Write-File $newList $start; Write-File $listsFile (New-ListAcceptance $newList '<why the owner agrees>') } 'acceptedBecause'
    Assert-Exit 'an acceptance cannot enlarge an existing list' 1 { New-Lists @($a, $b) @('global::N.A.Bar<T>') "3`tADNELEM001|N.A.Foo<T>.Run(int)"; Write-File $listsFile (New-ListAcceptance 'src/ElementWiseBaseline.txt') } '2 -> 3'
    Assert-Exit 'an acceptance cannot enlarge an existing list in code' 1 { New-Lists @($a, $b) @('global::N.A.Bar<T>', 'global::N.A.Baz<T>') $counted; Write-File $listsFile (New-ListAcceptance 'src/Gen/DefectBaselines.cs / UntestedModels') } 'Baz<T>'
    Assert-Exit 'an acceptance cannot add a failing test' 1 { New-FailingTests @('N.A.FooTests.Runs', 'N.A.FooTests.Stops', 'N.A.FooTests.Waits'); Write-File $listsFile (New-ListAcceptance '.github/ci-test-baseline.json / failures') } 'FooTests.Waits'
    Assert-Exit 'an accepted list cannot replace a removed one' 1 { Remove-Item (Join-Path $root 'src/ElementWiseBaseline.txt'); Write-File $newList $start; Write-File $listsFile (New-ListAcceptance $newList) } 'N.A.Foo<T>.Rate'
    Assert-Exit 'an existing list copied to another directory cannot be accepted' 1 { Write-File 'tests/ElementWiseBaseline.txt' $start; Write-File $listsFile (New-ListAcceptance 'tests/ElementWiseBaseline.txt') } 'N.A.Foo<T>.Rate'

    Invoke-TestGit checkout -q -f base
    Invoke-TestGit clean -qfd
    Write-File $newList $start
    Write-File $listsFile (New-ListAcceptance $newList)
    Invoke-TestGit add -A
    Invoke-TestGit commit -q -m accepted
    Invoke-TestGit tag accepted
    Assert-Exit 'an accepted list may shrink' 0 { Write-File $newList "# header`n1`tN.A.Foo<T>.Rate`n" } 'Removed entries: 1' accepted
    Assert-Exit 'an accepted list may not grow' 1 { Write-File $newList "${start}1`tN.A.Foo<T>.Heads`n" } 'Foo<T>.Heads' accepted
    Assert-Exit 'an accepted list may not raise a count' 1 { Write-File $newList ($start -replace '2', '3') } '2 -> 3' accepted
    Assert-Exit 'a new reason does not reopen an accepted list' 1 { Write-File $newList "${start}1`tN.A.Foo<T>.Heads`n"; Write-File $listsFile (New-ListAcceptance $newList 'Another reason that is long enough.') } 'Foo<T>.Heads' accepted
    Invoke-TestGit checkout -q -f accepted
    Remove-Item (Join-Path $root $newList)
    Invoke-TestGit add -A
    Invoke-TestGit commit -q -m deleted
    Invoke-TestGit tag deleted
    Assert-Exit 'an old acceptance does not bring a deleted list back' 1 { Write-File $newList $start } 'N.A.Foo<T>.Rate' deleted
    Assert-Exit 'a removed exemption passes' 0 { Write-File 'src/Options.cs' (New-Options '') } 'Removed exemptions: 1'
}
finally {
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue }
}

if ($failures.Count -gt 0) { $failures | ForEach-Object { Write-Host "FAILED $_" }; exit 1 }
Write-Host 'Compare-KnownProblems: every case behaves.'
exit 0
