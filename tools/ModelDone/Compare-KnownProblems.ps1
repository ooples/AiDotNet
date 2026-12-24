<#
.SYNOPSIS
    Fails when a list of known problems has an entry that the base commit does not have.

.DESCRIPTION
    The lists are every tracked src/ or tests/ file named *Baseline.cs, *Baselines.cs or *Baseline.txt, and the known
    failing tests and shards in .github/ci-test-baseline.json. They may only
    shrink: a stale entry already fails the build, and this stops new ones. An entry whose namespace alone changed is
    the same entry when the old one is gone. An entry that kept its key but changed its recorded outcome is reported,
    not failed.

    An [OptionBehaviourExempt] hides an option the same way, so a new one fails too, unless the head commit accepts it in
    .github/accepted-option-exemptions.json. An acceptance names the exemption, repeats the attribute's reason and says
    why the owner agrees. The required code-owner review keeps contributors from approving their own.

    A list for a new check starts with the problems that exist already. It passes only when the base commit has no such
    list at all, the change removes no other list, and the change itself adds an entry to
    .github/accepted-problem-lists.json that names the list and says why the owner agrees. An acceptance the base commit
    already has counts for nothing, so an accepted list may only shrink from then on, also after it was deleted.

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

$failingTestsPath = '.github/ci-test-baseline.json'

function Get-ListFiles([string] $Commit) {
    $files = Invoke-Git @('ls-tree', '-r', '--name-only', $Commit, '--', 'src', 'tests')
    $lists = @($files | Where-Object { $_ -cmatch 'Baselines?\.(cs|txt)$' })
    return , ($lists + (Invoke-Git @('ls-tree', '--name-only', $Commit, '--', $failingTestsPath)))
}

# Entries of one file as "list -> key -> value"; the value is a count (text lists), a recorded outcome or ''.
function Get-Entries([string] $Commit, [string] $Path) {
    $lines = Invoke-Git @('show', "${Commit}:$Path")
    $lists = @{}
    if ($Path -ceq $failingTestsPath) {
        $parsed = $lines -join "`n" | ConvertFrom-Json
        foreach ($list in @{ Name = 'failures'; Key = 'identity' }, @{ Name = 'shards'; Key = 'name' }) {
            $entries = [Collections.Generic.Dictionary[string, string]]::new([StringComparer]::Ordinal)
            if (-not $parsed.PSObject.Properties[$list.Name]) { throw "${Path}: no '$($list.Name)'" }
            foreach ($entry in $parsed.($list.Name)) {
                $key = if ($entry.PSObject.Properties[$list.Key]) { $entry.($list.Key) } else { $null }
                if ($key -isnot [string] -or -not $key.Trim()) { throw "${Path}: every entry of '$($list.Name)' needs a '$($list.Key)'" }
                $entries[$key] = ''
            }
            $lists[$list.Name] = $entries
        }
        return $lists
    }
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
    if ($text -match '(?:=>|=)\s*[\{\[]\s*[@$]*"|=>\s*new\b[^;{]*\{|=\s*new\b[^;{]*\{\s*[@$]+"') {
        throw "${Path}: unsupported string initializer"
    }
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
    # A failing test is "class::class.method".
    if ($Key -cmatch '^(?<c>[\w.+]+)::\k<c>\.') { return [regex]::Replace($Key, '(^|::)(?:\w+\.)+(?=[\w+]+(?:::|\.[^.]*$))', '$1') }
    return [regex]::Replace($Key, '(^|\|)(?:global::)?(?:\w+\.)+(?=\w+[`<])', '$1')
}

$acceptedPath = '.github/accepted-option-exemptions.json'
# Outside Windows, PowerShell expands a passed variable's 'src/*.cs' to the files of the current directory; it leaves this form alone.
$exemptPaths = @('--', ':(glob)src/**/*.cs', ':!src/AiDotNet.Generators', ':!src/Attributes/OptionBehaviourExemptAttribute.cs')

function Get-ExemptionFiles([string] $Commit) {
    # Exit code 1 means no match.
    $lines = Invoke-Git (@('grep', '-l', 'OptionBehaviourExempt', $Commit) + $exemptPaths) -Allowed @(0, 1)
    return , @($lines | ForEach-Object { $_.Substring($_.IndexOf(':') + 1) })
}

# Every exemption of one file as an object with Key (Class.Property, and the model it is limited to) and Reason.
function Get-Exemptions([string] $Commit, [string] $Path) {
    $text = (Invoke-Git @('show', "${Commit}:$Path")) -join "`n"
    # Blank out comments, but not a // inside a string literal.
    $string = '@"(?:[^"]|"")*"|"(?:[^"\\\n]|\\.)*"'
    $text = [regex]::Replace($text, "(?<s>$string)|//[^\n]*|/\*[\s\S]*?\*/", '${s}')
    $code = [regex]::Replace($text, $string, { param($m) '"' + ('_' * ($m.Length - 2)) + '"' })
    $found = [Collections.Generic.List[object]]::new()
    foreach ($m in [regex]::Matches($code, '(?<=[\[,.:]\s*)OptionBehaviourExempt(?:Attribute)?\s*\((?<args>[^\]]*?)\)\s*(?=\]|,\s*[\w.]+\s*[(\],])')) {
        $rest = $code.Substring($m.Index + $m.Length)
        $property = [regex]::Match($rest, '\bpublic\s[^;{}=\[\]]*?(?<n>\w+)\s*(?:\{|=>)')
        if (-not $property.Success) {
            $property = [regex]::Match($rest, '\bpublic\s[^;{}=]*?(?<n>\w+)\s*(?:\{|=>)')
        }
        $class = [regex]::Matches($code.Substring(0, $m.Index), '\b(?:class|record|struct|interface)\s+(?<n>\w+)')
        if (-not $property.Success -or $class.Count -eq 0) { throw "${Path}: cannot tell which option an [OptionBehaviourExempt] belongs to" }
        $key = "$($class[$class.Count - 1].Groups['n'].Value).$($property.Groups['n'].Value)"
        $arguments = $m.Groups['args']
        $model = [regex]::Match($arguments.Value, 'ModelType\s*=\s*typeof\(\s*(?<t>[^)]+)\)')
        if ($model.Success) { $key += ' for ' + [regex]::Replace($model.Groups['t'].Value, '\s|global::|(?:\w+\.)+', '') }
        elseif ($arguments.Value -match 'ModelType') { throw "${Path}: cannot read the ModelType of the exemption of $key" }
        $raw = $text.Substring($arguments.Index, $arguments.Length)
        $reason = (@([regex]::Matches($raw, '"(?<r>(?:[^"\\]|\\.)*)"') | ForEach-Object { $_.Groups['r'].Value }) -join '')
        $found.Add([pscustomobject]@{ Key = $key; Reason = $reason })
    }
    # A use written in a form this parser does not read must not pass as "no new exemption".
    $uses = [regex]::Matches($code, 'OptionBehaviourExempt').Count
    if ($found.Count -ne $uses) { throw "${Path}: read $($found.Count) of $uses uses of OptionBehaviourExempt" }
    return , $found.ToArray()
}

function Get-Acceptances([string] $Commit) {
    if ((Invoke-Git @('ls-tree', '--name-only', $Commit, '--', $acceptedPath)).Count -eq 0) { return , @() }
    $parsed = (Invoke-Git @('show', "${Commit}:$acceptedPath")) -join "`n" | ConvertFrom-Json -NoEnumerate
    if ($parsed -isnot [array]) { throw "${acceptedPath}: must be a JSON array" }
    foreach ($entry in $parsed) {
        foreach ($field in 'exemption', 'reason', 'acceptedBecause') {
            $value = if ($entry.PSObject.Properties[$field]) { $entry.$field } else { $null }
            if ($value -isnot [string] -or -not $value.Trim()) { throw "${acceptedPath}: every entry needs a non-blank '$field'" }
        }
        if ($entry.acceptedBecause.Trim().Length -lt 20 -or $entry.acceptedBecause -match '^\s*<') {
            throw "${acceptedPath}: '$($entry.exemption)' needs a real explanation in 'acceptedBecause' (20 characters or more)"
        }
    }
    return , $parsed
}

$acceptedListsPath = '.github/accepted-problem-lists.json'

# The accepted new lists of one commit as "list -> why the owner agrees".
function Get-AcceptedLists([string] $Commit) {
    $lists = [Collections.Generic.Dictionary[string, string]]::new([StringComparer]::Ordinal)
    if ((Invoke-Git @('ls-tree', '--name-only', $Commit, '--', $acceptedListsPath)).Count -eq 0) { return , $lists }
    $parsed = (Invoke-Git @('show', "${Commit}:$acceptedListsPath")) -join "`n" | ConvertFrom-Json -NoEnumerate
    if ($parsed -isnot [array]) { throw "${acceptedListsPath}: must be a JSON array" }
    foreach ($entry in $parsed) {
        foreach ($field in 'list', 'acceptedBecause') {
            $value = if ($entry.PSObject.Properties[$field]) { $entry.$field } else { $null }
            if ($value -isnot [string] -or -not $value.Trim()) { throw "${acceptedListsPath}: every entry needs a non-blank '$field'" }
        }
        if ($entry.acceptedBecause.Trim().Length -lt 20 -or $entry.acceptedBecause -match '^\s*<') {
            throw "${acceptedListsPath}: '$($entry.list)' needs a real explanation in 'acceptedBecause' (20 characters or more)"
        }
        $lists[$entry.list] = $entry.acceptedBecause
    }
    return , $lists
}

# File name and list name without the directory, so a list copied to another directory is not a new one.
function Get-ListName([string] $Id) { return $Id.Substring($Id.LastIndexOf('/') + 1) }

try {
    $base = (Invoke-Git @('rev-parse', '--verify', "$BaseCommit^{commit}"))[0]
    $head = (Invoke-Git @('rev-parse', '--verify', "$HeadCommit^{commit}"))[0]
    $grown = [Collections.Generic.List[string]]::new()
    $changed = [Collections.Generic.List[string]]::new()
    $removedCount = 0

    $before = @{}
    foreach ($path in (Get-ListFiles $base)) {
        $lists = Get-Entries $base $path
        foreach ($name in $lists.Keys) { $before["$path|$name"] = $lists[$name] }
    }
    if ($before.Count -eq 0) { throw "no known-problem list found at $base" }

    $after = @{}
    foreach ($path in (Get-ListFiles $head)) {
        $lists = Get-Entries $head $path
        foreach ($name in $lists.Keys) { $after["$path|$name"] = $lists[$name] }
    }

    $acceptedBefore = Get-AcceptedLists $base
    $acceptedNow = Get-AcceptedLists $head
    $acceptedLists = [Collections.Generic.List[string]]::new()
    $knownNames = [Collections.Generic.HashSet[string]]::new([string[]] @($before.Keys | ForEach-Object { Get-ListName $_ }), [StringComparer]::OrdinalIgnoreCase)
    $removesList = @($before.Keys | Where-Object { -not $after.ContainsKey($_) }).Count -gt 0

    foreach ($id in ($after.Keys | Sort-Object)) {
        $label = $id.TrimEnd('|') -replace '\|', ' / '
        $new = $after[$id]
        if ($acceptedNow.ContainsKey($label) -and -not $acceptedBefore.ContainsKey($label) -and -not $removesList -and
            -not $knownNames.Contains((Get-ListName $id)) -and -not $id.StartsWith("$failingTestsPath|", [StringComparison]::Ordinal)) {
            $acceptedLists.Add("$label ($($new.Count) entries): $($acceptedNow[$label])")
            continue
        }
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

    # Without this file CI has nothing to compare with when no merged run is available, and then reports no regression.
    $failingTests = "$failingTestsPath|failures"
    if ($before.ContainsKey($failingTests) -and -not $after.ContainsKey($failingTests)) { $grown.Add("${failingTestsPath}: deleted. Empty its lists instead.") }

    # Only files that differ can add an exemption, or be where a moved one came from.
    $differ = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($path in (Invoke-Git @('diff', '--no-renames', '--name-only', $base, $head))) { [void] $differ.Add($path) }
    $spare = [Collections.Generic.Dictionary[string, int]]::new([StringComparer]::Ordinal)
    foreach ($path in (Get-ExemptionFiles $base)) {
        if (-not $differ.Contains($path)) { continue }
        foreach ($exemption in (Get-Exemptions $base $path)) {
            $have = 0
            [void] $spare.TryGetValue($exemption.Key, [ref] $have)
            $spare[$exemption.Key] = $have + 1
        }
    }
    $acceptances = Get-Acceptances $head
    $refused = [Collections.Generic.List[object]]::new()
    $accepted = [Collections.Generic.List[string]]::new()
    foreach ($path in (Get-ExemptionFiles $head)) {
        if (-not $differ.Contains($path)) { continue }
        foreach ($exemption in (Get-Exemptions $head $path)) {
            $have = 0
            [void] $spare.TryGetValue($exemption.Key, [ref] $have)
            if ($have -gt 0) { $spare[$exemption.Key] = $have - 1; continue }
            $match = @($acceptances | Where-Object { $_.exemption -ceq $exemption.Key -and $_.reason -ceq $exemption.Reason })
            if ($match.Count -gt 0) { $accepted.Add("$($exemption.Key): $($match[0].acceptedBecause)") }
            else { $refused.Add($exemption) }
        }
    }
    $removedExemptions = 0
    foreach ($left in $spare.Values) { $removedExemptions += $left }
}
catch {
    Write-Host "::error title=Known-problem lists::$($_.Exception.Message)"
    exit 2
}

$md = [Collections.Generic.List[string]]::new()
$md.Add('## Known-problem lists'); $md.Add('')
$md.Add("New entries: **$($grown.Count)**. Removed entries: $removedCount. Changed outcomes: $($changed.Count). New option exemptions: **$($refused.Count + $accepted.Count)** ($($accepted.Count) accepted). Removed exemptions: $removedExemptions.")
foreach ($section in @(@{ Title = 'New entries (not allowed)'; Rows = $grown }, @{ Title = 'New lists with an acceptance'; Rows = $acceptedLists }, @{ Title = 'Changed outcomes'; Rows = $changed },
        @{ Title = 'New exemptions without an acceptance (not allowed)'; Rows = @($refused | ForEach-Object { "$($_.Key): $($_.Reason)" }) },
        @{ Title = 'New exemptions with an acceptance'; Rows = $accepted })) {
    if ($section.Rows.Count -eq 0) { continue }
    $md.Add(''); $md.Add("### $($section.Title)")
    foreach ($row in ($section.Rows | Select-Object -First 200)) { $md.Add("- ``$row``") }
    if ($section.Rows.Count -gt 200) { $md.Add("- and $($section.Rows.Count - 200) more") }
}
$report = $md -join "`n"
if ($SummaryFile) { Add-Content -LiteralPath $SummaryFile -Value $report -Encoding utf8 }
Write-Host $report
if ($grown.Count -gt 0) {
    Write-Host "::error title=Known-problem lists::$($grown.Count) new entr(ies). Fix the problem instead of listing it. Only the list of a new check may start with entries: see $acceptedListsPath in this script's description."
}
if ($refused.Count -gt 0) {
    Write-Host "::error title=Option exemptions::$($refused.Count) new [OptionBehaviourExempt] use(s) without an acceptance. Make the option work or remove it. If it truly cannot show in a test, add the entry printed below to $acceptedPath and say in 'acceptedBecause' why that is right; the repository owner has to approve that file."
    $entries = @($refused | ForEach-Object { [ordered]@{ exemption = $_.Key; reason = $_.Reason; acceptedBecause = '<why the owner agrees>' } })
    Write-Host (ConvertTo-Json -InputObject $entries)
}
if ($grown.Count + $refused.Count -gt 0) { exit 1 }
exit 0
