using System;
using System.Collections.Immutable;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Xunit;

namespace AiDotNet.Tests.Generators;

/// <summary>
/// The generator assembly ships in the NuGet package under analyzers/dotnet/cs, so every consumer's build loads it.
/// Rules that hold this repository's own code to its conventions -- the public-type example rule (ADN0066) and the
/// hardcoded-double rules (AIDN060-AIDN062) -- must report only in the AiDotNet compilation.
/// </summary>
public class InternalRuleScopeTests
{
    private const string Source = @"
namespace Example {
    /// <summary>A documented public type with no example.</summary>
    public class Model<T> {
        private double _rate;
        public double Rate => _rate;
    }
}";

    private static CSharpCompilation Compile(string assemblyName)
    {
        var references = AppDomain.CurrentDomain.GetAssemblies()
            .Where(a => !a.IsDynamic && !string.IsNullOrEmpty(a.Location))
            .Select(a => a.Location)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Select(CachedMetadataReference.FromFile);
        return CSharpCompilation.Create(assemblyName,
            new[] { CSharpSyntaxTree.ParseText(Source, new CSharpParseOptions(LanguageVersion.Latest, DocumentationMode.Diagnose)) },
            references, new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
    }

    private static async Task<string[]> ExampleRuleIds(string assemblyName)
    {
        var diagnostics = await Compile(assemblyName).WithAnalyzers(ImmutableArray.Create<DiagnosticAnalyzer>(
            new AiDotNet.Generators.PublicTypeExampleAnalyzer())).GetAnalyzerDiagnosticsAsync();
        return diagnostics.Select(d => d.Id).ToArray();
    }

    private static string[] DoubleFieldRuleIds(string assemblyName)
    {
        var driver = CSharpGeneratorDriver.Create(new AiDotNet.Generators.HardcodedDoubleFieldGenerator())
            .RunGenerators(Compile(assemblyName));
        return driver.GetRunResult().Diagnostics.Select(d => d.Id).ToArray();
    }

    [Fact]
    public async Task ExampleRule_ReportsInAiDotNetOnly()
    {
        Assert.Equal(new[] { "ADN0066" }, await ExampleRuleIds("AiDotNet"));
        Assert.Empty(await ExampleRuleIds("ConsumerApp"));
    }

    [Fact]
    public void DoubleFieldRule_ReportsInAiDotNetOnly()
    {
        Assert.Contains("AIDN060", DoubleFieldRuleIds("AiDotNet"));
        Assert.Empty(DoubleFieldRuleIds("ConsumerApp"));
    }
}
