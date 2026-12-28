<#
.SYNOPSIS
    Known-answer tests for TypeImpact, run against a small compiled fixture (SelfTest/).

.DESCRIPTION
    Each case names a changed file and the exact test classes and shards the plan must select. The
    fixture is built from source every time, so the cases read real portable PDBs and real IL.
    Exits non-zero on the first failing case.
#>
[CmdletBinding()]
param()
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$here = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $here '../../..')).Path
$work = Join-Path ([IO.Path]::GetTempPath()) "type-impact-selftest-$([Guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $work | Out-Null
$fixture = 'tools/TestImpact/TypeImpact/SelfTest'
try {
    & dotnet build (Join-Path $here 'TypeImpact.csproj') -c Release --nologo -v q
    if ($LASTEXITCODE -ne 0) { throw 'TypeImpact did not build' }
    $bin = Join-Path $work 'bin'
    # Head and merge-base builds of one fixture: FixtureGenVariant changes what the fixture generator emits for
    # Stamped and nothing else, so only StampedTests depends on the generated difference.
    & dotnet build (Join-Path $here 'SelfTest/Tests/FixtureTests.csproj') -c Release --nologo -v q -o $bin -p:FixtureGenVariant=2
    if ($LASTEXITCODE -ne 0) { throw 'the self-test fixture did not build' }
    $baseBin = Join-Path $work 'base-bin'
    & dotnet build (Join-Path $here 'SelfTest/Tests/FixtureTests.csproj') -c Release --nologo -v q -o $baseBin -p:FixtureGenVariant=1
    if ($LASTEXITCODE -ne 0) { throw 'the self-test fixture did not build at its base variant' }
    $partialBase = Join-Path $work 'partial-base-bin'
    New-Item -ItemType Directory -Path $partialBase | Out-Null
    Get-ChildItem -LiteralPath $baseBin -File | Where-Object { $_.BaseName -ne 'FixtureLib' } | Copy-Item -Destination $partialBase
    $generatorArguments = @('--generator-root', "$fixture/Gen/", '--generator-tests', 'Fixture.Tests.Generator.')

    $shards = Join-Path $work 'shards.json'
    ConvertTo-Json -Depth 4 -InputObject @(
        [ordered]@{ name = 'Fast'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category!=Slow' },
        [ordered]@{ name = 'Slow'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category=Slow' },
        [ordered]@{ name = 'Inventory sweep'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'FullyQualifiedName~InventoryTests'; nightlyOnly = $true },
        [ordered]@{ name = 'Other project'; project = 'Other.csproj'; framework = 'net10.0'; filter = '' }
    ) | Set-Content -LiteralPath $shards -Encoding utf8

    $cases = @(
        @{ Name = 'a leaf model selects its own tests, the inherited contract and the inventory, not its sibling or the catalog'
           Change = "M`t$fixture/Lib/Alpha.cs"
           Classes = @('AlphaContractTests', 'AlphaTests', 'HelperSweepTests', 'InventoryTests')
           Runs = @('Fast', 'Other project'); Resolved = $true },
        @{ Name = 'a base class reaches every model that derives from it and every test that names it'
           Change = "M`t$fixture/Lib/ModelBase.cs"
           Classes = @('AlphaContractTests', 'AlphaTests', 'BetaTests', 'CatalogTests', 'HelperSweepTests', 'InventoryTests')
           Runs = @('Fast', 'Slow', 'Other project'); Resolved = $true },
        @{ Name = 'a changed catalog selects the tests that call it'
           Change = "M`t$fixture/Lib/Catalog.cs"
           Classes = @('CatalogTests', 'HelperSweepTests', 'InventoryTests')
           Runs = @('Fast', 'Other project'); Resolved = $true },
        @{ Name = 'a body-less interface maps through the type-document record'
           Change = "M`t$fixture/Lib/ISurface.cs"
           Classes = @('HelperSweepTests', 'InventoryTests', 'SurfaceTests')
           Runs = @('Fast', 'Other project'); Resolved = $true },
        @{ Name = 'an edited sweep test runs its nightly-only shard'
           Change = "M`t$fixture/Tests/InventoryTests.cs"
           Classes = @('InventoryTests')
           Runs = @('Fast', 'Inventory sweep', 'Other project'); Resolved = $true },
        @{ Name = 'an abstract test base selects its concrete subclasses'
           Change = "M`t$fixture/Tests/ModelContractTests.cs"
           Classes = @('AlphaContractTests')
           Runs = @('Fast', 'Other project'); Resolved = $true },
        @{ Name = 'a test-side helper that enumerates types selects its callers, and only for production changes'
           Change = "M`t$fixture/Tests/TypeSweep.cs"
           Classes = @('HelperSweepTests')
           Runs = @('Fast', 'Other project'); Resolved = $true },
        @{ Name = 'a body edit in a type that exposes a const stays mapped'
           Change = "M`t$fixture/Lib/Limits.cs"
           Diff = "--- a/$fixture/Lib/Limits.cs`n+++ b/$fixture/Lib/Limits.cs`n@@ -8 +8 @@`n-    public static int Describe() => MaxDepth;`n+    public static int Describe() => MaxDepth + 0;"
           Classes = @('HelperSweepTests', 'InventoryTests')
           Runs = @('Fast', 'Other project'); Resolved = $true },
        @{ Name = 'an edited const reaches the files that name it, though the IL holds no reference'
           Change = "M`t$fixture/Lib/Limits.cs"
           Diff = "--- a/$fixture/Lib/Limits.cs`n+++ b/$fixture/Lib/Limits.cs`n@@ -6 +6 @@`n-    public const int MaxDepth = 3;`n+    public const int MaxDepth = 4;"
           Classes = @('HelperSweepTests', 'InventoryTests', 'LimitsTests')
           Runs = @('Fast', 'Other project'); Resolved = $true },
        @{ Name = 'a const line whose declaration cannot be read stays unresolved'
           Change = "M`t$fixture/Lib/Limits.cs"
           Diff = "--- a/$fixture/Lib/Limits.cs`n+++ b/$fixture/Lib/Limits.cs`n@@ -5 +5 @@`n-    // limits`n+    // const values below"
           Classes = @(); Runs = @('Other project'); Resolved = $false },
        @{ Name = 'a deleted C# source is unresolved: its former dependents are not in the new build'
           Change = "D`t$fixture/Lib/Gamma.cs"
           Classes = @(); Runs = @('Other project'); Resolved = $false },
        @{ Name = 'a build file cannot be mapped, so the plan is unresolved'
           Change = "M`tDirectory.Build.props"
           Classes = @(); Runs = @('Other project'); Resolved = $false },
        @{ Name = 'a generator input is never mapped'
           Change = "M`tsrc/AiDotNet.Generators/SomeGenerator.cs"
           Classes = @(); Runs = @('Other project'); Resolved = $false },
        @{ Name = 'with the base build, a generator change selects what its changed output reaches, and its own tests'
           Change = "M`t$fixture/Gen/FixtureGenerator.cs"
           Extra = @('--base-bin', $baseBin) + $generatorArguments
           Classes = @('GeneratorOwnTests', 'HelperSweepTests', 'InventoryTests', 'StampedTests')
           Runs = @('Fast', 'Other project'); Resolved = $true },
        @{ Name = 'a generator change with no base build of an assembly that has generated output is unresolved'
           Change = "M`t$fixture/Gen/FixtureGenerator.cs"
           Extra = @('--base-bin', $partialBase) + $generatorArguments
           # Unresolved is what matters: Select-AffectedTests then keeps the coverage selection, whatever is listed.
           Classes = @('GeneratorOwnTests', 'HelperSweepTests', 'InventoryTests'); Runs = @('Fast', 'Other project'); Resolved = $false },
        @{ Name = 'a generator change without a base build is unresolved'
           Change = "M`t$fixture/Gen/FixtureGenerator.cs"
           Extra = @('--unmappable', "$fixture/Gen/")
           Classes = @(); Runs = @('Other project'); Resolved = $false }
    )

    $failures = 0
    foreach ($case in $cases) {
        $changes = Join-Path $work 'changes.txt'
        Set-Content -LiteralPath $changes -Value $case.Change -Encoding utf8
        $out = Join-Path $work 'plan.json'
        $diffArguments = @()
        if ($case.ContainsKey('Diff')) {
            $diffFile = Join-Path $work 'changes.diff'
            Set-Content -LiteralPath $diffFile -Value $case.Diff -Encoding utf8
            $diffArguments = @('--diff', $diffFile)
        }
        $extraArguments = if ($case.ContainsKey('Extra')) { @($case.Extra) } else { @() }
        & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --repo $repo --bin $bin @diffArguments @extraArguments `
            --project 'Fixture.csproj=FixtureTests' --unmappable 'src/AiDotNet.Generators/' `
            --catalog-threshold 3 --catalog-max-entry-points 1 `
            --changes $changes --shards $shards --out $out | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "TypeImpact exited $LASTEXITCODE on '$($case.Name)'" }
        $plan = Get-Content -LiteralPath $out -Raw | ConvertFrom-Json
        $classes = @($plan.shards | Where-Object { $_.PSObject.Properties['testClasses'] } |
            ForEach-Object { $_.testClasses } | ForEach-Object { ($_ -split '\.')[-1] } | Sort-Object -Unique)
        $runs = @($plan.shards | Where-Object run | ForEach-Object name | Sort-Object)
        $problems = @()
        if ([bool] $plan.resolved -ne $case.Resolved) { $problems += "resolved=$($plan.resolved), expected $($case.Resolved)" }
        if (($classes -join ',') -cne (@($case.Classes | Sort-Object) -join ',')) { $problems += "classes [$($classes -join ', ')], expected [$($case.Classes -join ', ')]" }
        if (($runs -join ',') -cne (@($case.Runs | Sort-Object) -join ',')) { $problems += "shards [$($runs -join ', ')], expected [$($case.Runs -join ', ')]" }
        if ($problems.Count -gt 0) {
            $failures++
            Write-Host "FAIL: $($case.Name)"
            $problems | ForEach-Object { Write-Host "  $_" }
        }
        else {
            Write-Host "pass: $($case.Name)"
        }
    }

    # A narrowed filter must stay a valid conjunction of the shard's own filter and the classes.
    Set-Content -LiteralPath (Join-Path $work 'changes.txt') -Value "M`t$fixture/Lib/Beta.cs" -Encoding utf8
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --repo $repo --bin $bin --project 'Fixture.csproj=FixtureTests' `
        --catalog-threshold 3 --catalog-max-entry-points 1 --changes (Join-Path $work 'changes.txt') --shards $shards --out (Join-Path $work 'plan.json') | Out-Null
    $slow = (Get-Content -LiteralPath (Join-Path $work 'plan.json') -Raw | ConvertFrom-Json).shards | Where-Object name -eq 'Slow'
    if ($slow.filter -cne '(Category=Slow)&(FullyQualifiedName~Fixture.Tests.BetaTests.)') {
        $failures++
        Write-Host "FAIL: narrowed filter is '$($slow.filter)'"
    }
    else {
        Write-Host 'pass: a narrowed filter conjoins the shard filter with the selected classes'
    }

    # --inventory: every test class must be selected by some shard, unless the manifest excludes its category.
    $inventoryCases = @(
        @{ Name = 'a manifest that selects every class passes'
           Filters = @('Category!=Slow', 'Category=Slow'); Exit = 0; Unassigned = @() },
        @{ Name = 'a category some filter excludes with != is deliberate, not unassigned'
           Filters = @('Category!=Slow'); Exit = 0; Unassigned = @() },
        @{ Name = 'a class no filter selects fails the check and is named'
           Filters = @('FullyQualifiedName~AlphaTests|FullyQualifiedName~BetaTests'); Exit = 1
           Unassigned = @('AlphaContractTests', 'CatalogTests', 'GeneratorOwnTests', 'HelperSweepTests', 'InventoryTests', 'LimitsTests', 'StampedTests', 'SteadyTests', 'SurfaceTests') }
    )
    foreach ($case in $inventoryCases) {
        $inventoryShards = Join-Path $work 'inventory-shards.json'
        $index = 0
        ConvertTo-Json -Depth 4 -InputObject @($case.Filters | ForEach-Object {
                [ordered]@{ name = "S$((++$index))"; project = 'Fixture.csproj'; framework = 'net10.0'; filter = $_ } }) |
            Set-Content -LiteralPath $inventoryShards -Encoding utf8
        $out = Join-Path $work 'inventory.json'
        & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --inventory --repo $repo --bin $bin `
            --project 'Fixture.csproj=FixtureTests' --shards $inventoryShards --out $out | Out-Null
        $exit = $LASTEXITCODE
        $lost = @((Get-Content -LiteralPath $out -Raw | ConvertFrom-Json).projects[0].unassigned |
            ForEach-Object { ([string] $_.class -split '\.')[-1] } | Sort-Object)
        $problems = @()
        if ($exit -ne $case.Exit) { $problems += "exit $exit, expected $($case.Exit)" }
        if (($lost -join ',') -cne (@($case.Unassigned | Sort-Object) -join ',')) { $problems += "unassigned [$($lost -join ', ')], expected [$($case.Unassigned -join ', ')]" }
        if ($problems.Count -gt 0) {
            $failures++
            Write-Host "FAIL: inventory: $($case.Name)"
            $problems | ForEach-Object { Write-Host "  $_" }
        }
        else {
            Write-Host "pass: inventory: $($case.Name)"
        }
    }

    # --inventory: duplicate detection is ON by default; --allow-duplicates explicitly opts out.
    $dupCases = 0
    $dupShards = Join-Path $work 'dup-shards.json'
    ConvertTo-Json -Depth 4 -InputObject @(
        [ordered]@{ name = 'S1'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category!=Slow' },
        [ordered]@{ name = 'S2'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'FullyQualifiedName~AlphaTests.' },
        [ordered]@{ name = 'S3'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category=Slow' }
    ) | Set-Content -LiteralPath $dupShards -Encoding utf8
    $dupOut = Join-Path $work 'dup-inventory.json'
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --inventory --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $dupShards --out $dupOut | Out-Null
    $dupExit = $LASTEXITCODE
    $dupReport = Get-Content -LiteralPath $dupOut -Raw | ConvertFrom-Json
    $dupClasses = @($dupReport.projects[0].duplicates | ForEach-Object { ([string] $_.class -split '\.')[-1] } | Sort-Object)
    $dupCases++
    if ($dupExit -ne 1 -or ($dupClasses -join ',') -cne 'AlphaTests') {
        $failures++
        Write-Host "FAIL: inventory: default duplicate detection (exit=$dupExit, duplicates=[$($dupClasses -join ', ')])"
    }
    else {
        Write-Host 'pass: inventory: duplicate detection is ON by default and catches overlapping shards'
    }

    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --inventory --allow-duplicates --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $dupShards --out $dupOut | Out-Null
    $allowDupExit = $LASTEXITCODE
    $dupCases++
    if ($allowDupExit -ne 0) {
        $failures++
        Write-Host "FAIL: inventory: --allow-duplicates opt-out (exit=$allowDupExit)"
    }
    else {
        Write-Host 'pass: inventory: --allow-duplicates explicitly opts out of duplicate failure'
    }

    # Unfiltered shard overlapping another non-nightly shard must be caught as duplicate.
    $unfilteredDupShards = Join-Path $work 'unfiltered-dup-shards.json'
    ConvertTo-Json -Depth 4 -InputObject @(
        [ordered]@{ name = 'All'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = '' },
        [ordered]@{ name = 'Extra'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'FullyQualifiedName~AlphaTests.' }
    ) | Set-Content -LiteralPath $unfilteredDupShards -Encoding utf8
    $unfilteredDupOut = Join-Path $work 'unfiltered-dup-inventory.json'
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --inventory --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $unfilteredDupShards --out $unfilteredDupOut | Out-Null
    $unfilteredDupExit = $LASTEXITCODE
    $dupCases++
    if ($unfilteredDupExit -ne 1) {
        $failures++
        Write-Host "FAIL: inventory: unfiltered shard overlap not caught (exit=$unfilteredDupExit)"
    }
    else {
        Write-Host 'pass: inventory: unfiltered shard overlapping another shard is caught as duplicate'
    }

    # Disjoint methods of the same class in different shards must NOT be flagged as duplicates.
    $disjointShards = Join-Path $work 'disjoint-shards.json'
    ConvertTo-Json -Depth 4 -InputObject @(
        [ordered]@{ name = 'Alpha-M1'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category!=Slow&FullyQualifiedName=Fixture.Tests.AlphaTests.Predicts' },
        [ordered]@{ name = 'Alpha-M2'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category!=Slow&FullyQualifiedName=Fixture.Tests.AlphaTests.PredictsAgain' },
        [ordered]@{ name = 'Rest'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category!=Slow&FullyQualifiedName!~Fixture.Tests.AlphaTests.' },
        [ordered]@{ name = 'Slow'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category=Slow' }
    ) | Set-Content -LiteralPath $disjointShards -Encoding utf8
    $disjointOut = Join-Path $work 'disjoint-inventory.json'
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --inventory --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $disjointShards --out $disjointOut | Out-Null
    $disjointExit = $LASTEXITCODE
    $dupCases++
    if ($disjointExit -ne 0) {
        $failures++
        Write-Host "FAIL: inventory: disjoint methods falsely flagged as duplicate (exit=$disjointExit)"
    }
    else {
        Write-Host 'pass: inventory: disjoint methods of the same class are not flagged as duplicates'
    }

    # --assign-unassigned: mixed partial methods + unindexed project preservation + bare JSON array + Generate+Revalidate.
    $partialShards = Join-Path $work 'partial-shards.json'
    ConvertTo-Json -Depth 4 -InputObject @(
        [ordered]@{ name = 'Manual-Alpha-M1'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category!=Slow&FullyQualifiedName=Fixture.Tests.AlphaTests.Predicts' },
        [ordered]@{ name = 'Manual-Slow'; project = 'Fixture.csproj'; framework = 'net10.0'; filter = 'Category=Slow' },
        [ordered]@{ name = 'Other-Manual'; project = 'Other.csproj'; framework = 'net10.0'; filter = '' },
        [ordered]@{ name = 'AutoAssigned - 99'; project = 'Other.csproj'; framework = 'net10.0'; filter = 'FullyQualifiedName~Other' }
    ) | Set-Content -LiteralPath $partialShards -Encoding utf8
    $genOut1 = Join-Path $work 'gen-plan-1.json'
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --assign-unassigned --auto-shard-count 2 --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $partialShards --out $genOut1 | Out-Null
    $genExit1 = $LASTEXITCODE
    $genShards1 = @(Get-Content -LiteralPath $genOut1 -Raw | ConvertFrom-Json)
    $allFilters = ($genShards1 | ForEach-Object { $_.filter }) -join ' '
    $hasMethod2Exact = $allFilters.Contains('FullyQualifiedName=Fixture.Tests.AlphaTests.PredictsAgain')
    $hasWholeAlpha = $allFilters.Contains('FullyQualifiedName~Fixture.Tests.AlphaTests.')
    $preservedOther = @($genShards1 | Where-Object { $_.project -eq 'Other.csproj' }).Count

    $verifyOut = Join-Path $work 'verify-inventory.json'
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --inventory --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $genOut1 --out $verifyOut | Out-Null
    $verifyExit = $LASTEXITCODE
    $verifyReport = Get-Content -LiteralPath $verifyOut -Raw | ConvertFrom-Json
    $dupCases++
    if ($genExit1 -ne 0 -or -not $hasMethod2Exact -or $hasWholeAlpha -or $preservedOther -ne 2 -or $verifyExit -ne 0 -or $verifyReport.unassignedClasses -ne 0 -or $verifyReport.duplicateClasses -ne 0) {
        $failures++
        Write-Host "FAIL: assign-unassigned: genExit=$genExit1 method2Exact=$hasMethod2Exact wholeAlpha=$hasWholeAlpha preservedOther=$preservedOther verifyExit=$verifyExit unassigned=$($verifyReport.unassignedClasses) duplicates=$($verifyReport.duplicateClasses)"
    }
    else {
        Write-Host 'pass: assign-unassigned: mixed partial methods, unindexed project preservation, bare array output, and Generate+Revalidate'
    }

    # Consumer YAML parsing compatibility (.yml output uses top-level `shard:` key).
    $genYaml = Join-Path $work 'gen-shards.yml'
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --assign-unassigned --auto-shard-count 2 --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $partialShards --out $genYaml | Out-Null
    $yamlExit = $LASTEXITCODE
    $yamlText = Get-Content -LiteralPath $genYaml -Raw
    $yamlStartsWithShard = $yamlText.StartsWith("shard:")
    $yqCmd = Get-Command yq -ErrorAction SilentlyContinue
    $yamlRevalidateOk = $true
    if ($yqCmd) {
        $parsedFromYaml = @(yq -o=json -I=0 '.shard' $genYaml | ConvertFrom-Json)
        $yamlJson = Join-Path $work 'yaml-roundtrip.json'
        ConvertTo-Json -Depth 6 -InputObject @($parsedFromYaml) | Set-Content -LiteralPath $yamlJson -Encoding utf8
        & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --inventory --repo $repo --bin $bin `
            --project 'Fixture.csproj=FixtureTests' --shards $yamlJson --out $verifyOut | Out-Null
        if ($LASTEXITCODE -ne 0 -or $parsedFromYaml.Count -ne $genShards1.Count) {
            $yamlRevalidateOk = $false
        }
    }
    $dupCases++
    if ($yamlExit -ne 0 -or -not $yamlStartsWithShard -or -not $yamlRevalidateOk) {
        $failures++
        Write-Host "FAIL: assign-unassigned: consumer YAML compatibility (exit=$yamlExit startsWithShard=$yamlStartsWithShard revalidate=$yamlRevalidateOk)"
    }
    else {
        Write-Host 'pass: assign-unassigned: generated YAML matches consumer .shard schema and passes re-validation'
    }

    # Determinism & idempotency: regenerating from the already-assigned manifest produces identical shard output.
    $genOut2 = Join-Path $work 'gen-plan-2.json'
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --assign-unassigned --auto-shard-count 2 --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $genOut1 --out $genOut2 | Out-Null
    $genExit2 = $LASTEXITCODE
    $text1 = Get-Content -LiteralPath $genOut1 -Raw
    $text2 = Get-Content -LiteralPath $genOut2 -Raw
    $dupCases++
    if ($genExit2 -ne 0 -or $text1 -cne $text2) {
        $failures++
        Write-Host "FAIL: assign-unassigned: regeneration was not deterministic/idempotent (exit=$genExit2)"
    }
    else {
        Write-Host 'pass: assign-unassigned: deterministic and idempotent across repeated runs'
    }

    # Validate BEFORE atomic write: if manual shards contain a duplicate, --assign-unassigned must fail
    # WITHOUT modifying or creating the target output file.
    $invalidOut = Join-Path $work 'should-not-change.json'
    $sentinel = '{"sentinel":true}'
    Set-Content -LiteralPath $invalidOut -Value $sentinel -Encoding utf8 -NoNewline
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --assign-unassigned --auto-shard-count 2 --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $dupShards --out $invalidOut | Out-Null
    $invalidExit = $LASTEXITCODE
    $afterSentinel = Get-Content -LiteralPath $invalidOut -Raw
    $dupCases++
    if ($invalidExit -ne 1 -or $afterSentinel -cne $sentinel) {
        $failures++
        Write-Host "FAIL: assign-unassigned: validate-before-write failed (exit=$invalidExit, preserved=$($afterSentinel -ceq $sentinel))"
    }
    else {
        Write-Host 'pass: assign-unassigned: validates before atomic write and never writes an invalid manifest'
    }

    # Preserve existing header comments and manual shard entries verbatim when updating YAML.
    $manualYaml = Join-Path $work 'manual-shards.yml'
    $manualYamlContent = @"
# Header comment: must be preserved verbatim
# Second header line
shard:
  # Manual section comment
  - name: 'Manual-Alpha-M1'
    project: 'Fixture.csproj'
    framework: 'net10.0'
    filter: 'Category!=Slow&FullyQualifiedName=Fixture.Tests.AlphaTests.Predicts'
  - name: 'Manual-Slow'
    project: 'Fixture.csproj'
    framework: 'net10.0'
    filter: 'Category=Slow'
"@
    Set-Content -LiteralPath $manualYaml -Value $manualYamlContent -Encoding utf8
    & dotnet (Join-Path $here 'bin/Release/net10.0/TypeImpact.dll') --assign-unassigned --auto-shard-count 2 --repo $repo --bin $bin `
        --project 'Fixture.csproj=FixtureTests' --shards $partialShards --source-yaml $manualYaml --out $manualYaml | Out-Null
    $preserveExit = $LASTEXITCODE
    $updatedYaml = Get-Content -LiteralPath $manualYaml -Raw
    $hasHeader = $updatedYaml.Contains('# Header comment: must be preserved verbatim')
    $hasSection = $updatedYaml.Contains('# Manual section comment')
    $hasBegin = $updatedYaml.Contains('# BEGIN AUTO-ASSIGNED SHARDS (managed by Sync-ShardCoverage.ps1)')
    $hasEnd = $updatedYaml.Contains('# END AUTO-ASSIGNED SHARDS')
    $dupCases++
    if ($preserveExit -ne 0 -or -not $hasHeader -or -not $hasSection -or -not $hasBegin -or -not $hasEnd) {
        $failures++
        Write-Host "FAIL: assign-unassigned: YAML comment/manual preservation (exit=$preserveExit header=$hasHeader section=$hasSection begin=$hasBegin end=$hasEnd)"
    }
    else {
        Write-Host 'pass: assign-unassigned: preserves header comments and manual shard entries verbatim in YAML'
    }

    if ($failures -gt 0) {
        Write-Host "TypeImpact self-test FAILED ($failures case(s))"
        exit 1
    }

    Write-Host "TypeImpact self-test passed ($($cases.Count + 1 + $inventoryCases.Count + $dupCases) cases)."
    exit 0
}
finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}
