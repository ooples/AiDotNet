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
$pwshPath = (Get-Process -Id $PID).Path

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
function Assert-Exit([string] $Name, [int] $Expected, [scriptblock] $Change, [string] $Mentions = '') {
    Invoke-TestGit checkout -q -f base
    Invoke-TestGit clean -qfd
    & $Change
    Invoke-TestGit add -A
    Invoke-TestGit commit -q --allow-empty -m $Name
    $output = (& $pwshPath -NoProfile -File $script -BaseCommit base -Repository $root 2>&1 | Out-String)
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
    Write-File 'src/Options.cs' "class O { }`n"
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
    Assert-Exit 'a list in a new file fails' 1 { Write-File 'src/Gen/OtherBaselines.cs' "class O { static HashSet<string> More = new HashSet<string>()`n {`n `"N.A.Foo<T>`",`n };`n}`n" } 'OtherBaselines.cs / More'
    Assert-Exit 'an entry the parser cannot read is an error' 2 { Write-File 'src/Gen/DefectBaselines.cs' "class D { static string[] More => [`n  `"N.A.Foo<T>`",`n ];`n}`n" }
    Assert-Exit 'a new exemption is reported' 0 { Write-File 'src/Options.cs' "class O {`n  [OptionBehaviourExempt(`"reason`")]`n  int P;`n}`n" } '0 before, 1 after'
}
finally {
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue }
}

if ($failures.Count -gt 0) { $failures | ForEach-Object { Write-Host "FAILED $_" }; exit 1 }
Write-Host 'Compare-KnownProblems: every case behaves.'
exit 0
