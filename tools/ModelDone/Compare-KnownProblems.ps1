<#
.SYNOPSIS
    Fails when a list of known problems has an entry that the base commit does not have.

.DESCRIPTION
    The lists are every tracked src/ or tests/ file named *Baseline.cs, *Baselines.cs or *Baseline.txt. They may only
    shrink: a stale entry already fails the build, and this stops new ones. An entry whose namespace alone changed is
    the same entry when the old one is gone. An entry that kept its key but changed its recorded outcome is reported,
    not failed. New [OptionBehaviourExempt] uses are reported too, because an exemption hides an option the same way.

    Exit code 0: no list grew. 1: a list grew. 2: the lists could not be compared.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $BaseCommit,
    [string] $HeadCommit = 'HEAD',
    [string] $Repository = '.',
    [string] $SummaryFile = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Invoke-Git {
    param([string[]] $Arguments, [int[]] $Allowed = @(0))
    $output = @(& git -C $Repository -c core.quotepath=off @Arguments)
    if ($LASTEXITCODE -notin $Allowed) { throw "git $($Arguments -join ' ') exited $LASTEXITCODE" }
    return , [string[]] $output
}

function Get-ListFiles([string] $Commit) {
    $files = Invoke-Git @('ls-tree', '-r', '--name-only', $Commit, '--', 'src', 'tests')
    return , @($files | Where-Object { $_ -cmatch 'Baselines?\.(cs|txt)$' })
}

# Entries of one file as "list -> key -> value"; the value is a count (text lists), a recorded outcome or ''.
function Get-Entries([string] $Commit, [string] $Path) {
    $lines = Invoke-Git @('show', "${Commit}:$Path")
    $lists = @{}
    if ($Path.EndsWith('.txt', [StringComparison]::Ordinal)) {
        $entries = [Collections.Generic.Dictionary[string, string]]::new([StringComparer]::Ordinal)
        foreach ($line in $lines) {
            if (-not $line.Trim() -or $line.StartsWith('#', [StringComparison]::Ordinal)) { continue }
            $parts = $line.Split("`t", 2)
            $count = 0
            if ($parts.Count -ne 2 -or -not [int]::TryParse($parts[0], [ref] $count)) { throw "${Path}: not a counted entry: $line" }
            $entries[$parts[1]] = [string] $count
        }
        $lists[''] = $entries
        return $lists
    }

    $text = (@($lines | Where-Object { $_ -notmatch '^\s*//' }) -join "`n")
    $claimed = 0
    foreach ($head in [regex]::Matches($text, '(?<name>\w+)\s*=\s*new\b[^;{]*\{')) {
        $end = $text.IndexOf('};', $head.Index + $head.Length, [StringComparison]::Ordinal)
        if ($end -lt 0) { throw "${Path}: the initializer of $($head.Groups['name'].Value) does not end with '};'" }
        $body = $text.Substring($head.Index + $head.Length, $end - $head.Index - $head.Length)
        $entries = [Collections.Generic.Dictionary[string, string]]::new([StringComparer]::Ordinal)
        $literal = '"(?<k>(?:[^"\\]|\\.)*)"'
        foreach ($m in [regex]::Matches($body, "\{\s*$literal\s*,\s*(?<v>[^{}]*?)\s*\}|$literal")) {
            $entries[$m.Groups['k'].Value] = $m.Groups['v'].Value
            $claimed++
        }
        $lists[$head.Groups['name'].Value] = $entries
    }
    # An entry written in a form this parser does not read must not pass as "no growth".
    $literals = [regex]::Matches($text, '(?m)^\s*(?:\{\s*)?"(?:[^"\\]|\\.)*"').Count
    if ($claimed -lt $literals) { throw "${Path}: read $claimed of $literals entries" }
    return $lists
}

# The entry without the namespace of its first generic type, so a moved class keeps its entries.
function Get-MoveKey([string] $Key) {
    return [regex]::Replace($Key, '(^|\|)(?:global::)?(?:\w+\.)+(?=\w+[`<])', '$1')
}

function Get-ExemptionCount([string] $Commit) {
    # Exit code 1 means no match.
    $lines = Invoke-Git @('grep', '-cE', '^\s*\[.*OptionBehaviourExempt\(', $Commit, '--', 'src/*.cs') -Allowed @(0, 1)
    $sum = 0
    foreach ($line in $lines) { $sum += [int] $line.Substring($line.LastIndexOf(':') + 1) }
    return $sum
}

try {
    $base = (Invoke-Git @('rev-parse', '--verify', "$BaseCommit^{commit}"))[0]
    $head = (Invoke-Git @('rev-parse', '--verify', "$HeadCommit^{commit}"))[0]
    $grown = [Collections.Generic.List[string]]::new()
    $changed = [Collections.Generic.List[string]]::new()
    $removedCount = 0

    $before = @{}
    foreach ($path in (Get-ListFiles $base)) {
        $lists = Get-Entries $base $path
        foreach ($name in $lists.Keys) { $before["$([IO.Path]::GetFileName($path))|$name"] = $lists[$name] }
    }
    if ($before.Count -eq 0) { throw "no known-problem list found at $base" }

    $after = @{}
    foreach ($path in (Get-ListFiles $head)) {
        $lists = Get-Entries $head $path
        foreach ($name in $lists.Keys) { $after["$([IO.Path]::GetFileName($path))|$name"] = $lists[$name] }
    }

    foreach ($id in ($after.Keys | Sort-Object)) {
        $label = $id.TrimEnd('|') -replace '\|', ' / '
        $new = $after[$id]
        $old = if ($before.ContainsKey($id)) { $before[$id] } else { [Collections.Generic.Dictionary[string, string]]::new() }
        $moved = @{}
        foreach ($key in $old.Keys) {
            if ($new.ContainsKey($key)) { continue }
            $removedCount++
            $move = Get-MoveKey $key
            if (-not $moved.ContainsKey($move)) { $moved[$move] = [Collections.Generic.Queue[string]]::new() }
            $moved[$move].Enqueue($old[$key])
        }
        foreach ($key in $new.Keys) {
            $isMove = $false
            $was = $null
            if ($old.ContainsKey($key)) { $was = $old[$key] }
            else {
                $move = Get-MoveKey $key
                if ($move -cne $key -and $moved.ContainsKey($move) -and $moved[$move].Count -gt 0) {
                    $was = $moved[$move].Dequeue()
                    $isMove = $true
                }
            }
            if ($null -eq $was) { $grown.Add("${label}: $key"); continue }
            if ($id.EndsWith('|', [StringComparison]::Ordinal)) {
                if ([int] $new[$key] -gt [int] $was) { $grown.Add("${label}: $key ($was -> $($new[$key]))") }
            }
            elseif ($new[$key] -cne $was) { $changed.Add("${label}: $key ($was -> $($new[$key]))") }
            if ($isMove) { $removedCount-- }
        }
    }

    $exemptBefore = Get-ExemptionCount $base
    $exemptAfter = Get-ExemptionCount $head
}
catch {
    Write-Host "::error title=Known-problem lists::$($_.Exception.Message)"
    exit 2
}

$md = [Collections.Generic.List[string]]::new()
$md.Add('## Known-problem lists'); $md.Add('')
$md.Add("New entries: **$($grown.Count)**. Removed entries: $removedCount. Changed outcomes: $($changed.Count). Option exemptions: $exemptBefore before, $exemptAfter after.")
foreach ($section in @(@{ Title = 'New entries (not allowed)'; Rows = $grown }, @{ Title = 'Changed outcomes'; Rows = $changed })) {
    if ($section.Rows.Count -eq 0) { continue }
    $md.Add(''); $md.Add("### $($section.Title)")
    foreach ($row in ($section.Rows | Select-Object -First 200)) { $md.Add("- ``$row``") }
    if ($section.Rows.Count -gt 200) { $md.Add("- and $($section.Rows.Count - 200) more") }
}
$report = $md -join "`n"
if ($SummaryFile) { Add-Content -LiteralPath $SummaryFile -Value $report -Encoding utf8 }
Write-Host $report
if ($exemptAfter -gt $exemptBefore) {
    Write-Host "::warning title=Option exemptions::$($exemptAfter - $exemptBefore) new [OptionBehaviourExempt] use(s); each one needs a reviewer to agree with its reason."
}
if ($grown.Count -gt 0) {
    Write-Host "::error title=Known-problem lists::$($grown.Count) new entr(ies). Fix the problem instead of listing it."
    exit 1
}
exit 0
