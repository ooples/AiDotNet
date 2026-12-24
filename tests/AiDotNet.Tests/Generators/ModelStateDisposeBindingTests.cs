using System;
using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Xunit;

namespace AiDotNet.Tests.Generators;

public sealed class ModelStateDisposeBindingTests
{
    private const string Infrastructure = """
        namespace AiDotNet.Attributes
        {
            public sealed class FittedParameterAttribute : System.Attribute { }
            public sealed class ScratchAttribute : System.Attribute { }
            public sealed class NotSavedWithModelAttribute : System.Attribute { public NotSavedWithModelAttribute(string reason = null) { } }
        }
        namespace AiDotNet.Models
        {
            public sealed class ModelStateRegistry<T>
            {
                public void DeclareBoolean(string name, System.Func<bool> get, System.Action<bool> set) { }
                public void DeclareNullable<V>(string name, System.Func<V?> get, System.Action<V?> set) where V : struct { }
                public void ResetWhenAbsent(string name, System.Action reset) { }
            }
        }
        public abstract class StateBase
        {
            protected virtual void RegisterGeneratedState(AiDotNet.Models.ModelStateRegistry<float> state) { }
            protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<float> state) { }
        }
        """;

    [Theory]
    [InlineData("System.Action<bool> action = value => value = true;", true)]
    [InlineData("System.Action<bool> action = (value) => value = true;", true)]
    [InlineData("void Local(bool value) { value = true; } Local(false);", true)]
    [InlineData("{ bool value = false; value = true; } value = true;", false)]
    [InlineData("{ object item = false; if (item is bool value) value = true; } value = true;", false)]
    [InlineData("this.value = true;", false)]
    public void OnlyAssignmentsBoundToTheMemberExcludeItsState(string body, bool persisted)
    {
        var result = Run(CreateCompilation($$"""
            public partial class Probe : StateBase
            {
                private bool value;
                public void Dispose() { {{body}} }
            }
            """));
        Assert.Empty(result.Diagnostics);
        Assert.Equal(persisted, Generated(result).IndexOf("Probe.value", StringComparison.Ordinal) >= 0);
    }

    [Theory]
    [InlineData("private int? value;", true)]
    [InlineData("private System.DayOfWeek? value;", true)]
    [InlineData("public double? value { get; private set; }", true)]
    [InlineData("private bool? _held; public bool? value { get => _held; set => _held = value; }", false)]
    [InlineData("[AiDotNet.Attributes.Scratch] private int? value;", false)]
    [InlineData("[AiDotNet.Attributes.NotSavedWithModel(\"training data\")] private int? value;", false)]
    [InlineData("private int? value; protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<float> state) => state.DeclareBoolean(\"own\", () => value == 1, v => value = v ? 1 : 0);", false)]
    [InlineData("[AiDotNet.Attributes.NotSavedWithModel(\"rebuilt\")] private System.DateTime? value;", false)]
    public void NullableMembersAreSavedUnlessTheyAreMarkedOrSavedByHand(string member, bool declared)
    {
        var result = Run(CreateCompilation($"public partial class Probe : StateBase {{ {member} }}"));
        Assert.Empty(result.Diagnostics);
        Assert.Equal(declared, Generated(result).IndexOf("(\"Probe.value\"", StringComparison.Ordinal) >= 0);
    }

    [Theory]
    [InlineData("private System.DateTime? value;")]
    [InlineData("private (int, int)? value;")]
    [InlineData("[AiDotNet.Attributes.NotSavedWithModel] private int? value;")]
    [InlineData("private System.DateTime? value; public void Deserialize(byte[] data) { value = null; }")]
    public void ANullableMemberThatWouldBeLostIsABuildError(string member)
    {
        var diagnostic = Assert.Single(Run(CreateCompilation($"public partial class Probe : StateBase {{ {member} }}")).Diagnostics);
        Assert.Equal("ADN0069", diagnostic.Id);
        Assert.Equal(DiagnosticSeverity.Error, diagnostic.Severity);
        Assert.Contains("Probe.value", diagnostic.GetMessage(), StringComparison.Ordinal);
    }

    [Fact]
    public void ANullableMemberOfATypeThatIsNotPartialIsABuildError()
        => Assert.Contains("partial", Assert.Single(Run(CreateCompilation(
            "public class Probe : StateBase { private int? value; }")).Diagnostics).GetMessage(), StringComparison.Ordinal);

    [Fact]
    public void OtherTypesAndNestedDisposeMethodsDoNotExcludeOwnerState()
    {
        var result = Run(CreateCompilation("""
            public class Other { public bool value; }
            public partial class Probe : StateBase
            {
                private bool value;
                public void Dispose() { new Other().value = true; }
                private class Nested
                {
                    private bool value;
                    public void Dispose() { value = true; }
                }
            }
            """));
        Assert.Empty(result.Diagnostics);
        Assert.Contains("Probe.value", Generated(result), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("FittedParameter", "value = true;", true)]
    [InlineData("Scratch", "value = true;", false)]
    [InlineData("FittedParameter", "System.Action<bool> action = value => value = true;", false)]
    public void DisposeDiagnosticUsesBoundPropertyAssignmentsAcrossPartialFiles(
        string attribute, string body, bool diagnosticExpected)
    {
        var result = Run(CreateCompilation($$"""
            public partial class Probe : StateBase
            {
                [AiDotNet.Attributes.{{attribute}}] private bool value { get; set; }
            }
            """, $$"""
            public partial class Probe
            {
                public void DisposeAsync() { {{body}} }
            }
            """));
        if (diagnosticExpected)
        {
            var diagnostic = Assert.Single(result.Diagnostics);
            Assert.Equal("ADN0067", diagnostic.Id);
            Assert.Equal(DiagnosticSeverity.Error, diagnostic.Severity);
            Assert.Contains("Probe.value", diagnostic.GetMessage(), StringComparison.Ordinal);
        }
        else
        {
            Assert.Empty(result.Diagnostics);
        }
    }

    [Fact]
    public void EditingOnlyTheDisposePartialUpdatesStateClassification()
    {
        var compilation = CreateCompilation("""
            public partial class Probe : StateBase { private bool value; }
            """, "public partial class Probe { public void Dispose() { } }");
        GeneratorDriver driver = CSharpGeneratorDriver.Create(new AiDotNet.Generators.ModelStateGenerator());
        driver = driver.RunGenerators(compilation);
        Assert.Contains("Probe.value", Generated(driver.GetRunResult()), StringComparison.Ordinal);

        var changed = compilation.ReplaceSyntaxTree(compilation.SyntaxTrees.Last(), CSharpSyntaxTree.ParseText(
            "public partial class Probe { public void Dispose() { value = true; } }"));
        driver = driver.RunGenerators(changed);
        Assert.Empty(driver.GetRunResult().Diagnostics);
        Assert.DoesNotContain("Probe.value", Generated(driver.GetRunResult()), StringComparison.Ordinal);
    }

    [Fact]
    public void LegacyLayerEntryOfAnExternalTimeSeriesModelCompilesOutsideFriendAssemblies()
    {
        // The generator ships to NuGet consumers. A consumer's partial TimeSeriesModelBase subclass holding a
        // layer reaches the read-only legacy branch, and the call it emits must be reachable from an assembly
        // AiDotNet does not list in InternalsVisibleTo.
        var aiDotNet = typeof(AiDotNet.TimeSeries.TimeSeriesModelBase<double>).Assembly.Location;
        var paths = (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string platformAssemblies
                ? platformAssemblies.Split(System.IO.Path.PathSeparator)
                : AppDomain.CurrentDomain.GetAssemblies()
                    .Where(assembly => !assembly.IsDynamic && !string.IsNullOrEmpty(assembly.Location))
                    .Select(assembly => assembly.Location).ToArray())
            .Append(aiDotNet)
            .Distinct(StringComparer.OrdinalIgnoreCase);
        var compilation = CSharpCompilation.Create("ExternalConsumerModels",
            new[]
            {
                CSharpSyntaxTree.ParseText("""
                    namespace Consumer
                    {
                        public partial class ConsumerSeries : AiDotNet.TimeSeries.TimeSeriesModelBase<double>
                        {
                            private AiDotNet.NeuralNetworks.Layers.DenseLayer<double> _head = null!;
                            private int? _steps;
                            private System.DateTime? _fittedAt;
                            private System.Collections.Generic.Dictionary<(int, int), AiDotNet.Tensors.LinearAlgebra.Matrix<double>> _pairs = new();
                        }
                    }
                    """)
            },
            paths.Select(path => CachedMetadataReference.FromFile(path)),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));

        GeneratorDriver driver = CSharpGeneratorDriver.Create(new AiDotNet.Generators.ModelStateGenerator());
        driver = driver.RunGeneratorsAndUpdateCompilation(compilation, out var output, out _);
        var generated = driver.GetRunResult().GeneratedTrees;
        // The declarations of nullable values and pair matrices are internal, so this assembly gets none and no error.
        Assert.DoesNotContain(driver.GetRunResult().Diagnostics, diagnostic => diagnostic.Id == "ADN0069");
        Assert.Contains("ReadOnlyFromLegacyPayloads(\"ConsumerSeries._head\")",
            string.Join("\n", generated.Select(tree => tree.ToString())), StringComparison.Ordinal);

        // Only errors located in generated source count: the consumer type above is deliberately incomplete.
        var generatedErrors = output.GetDiagnostics()
            .Where(d => d.Severity == DiagnosticSeverity.Error
                && d.Location.SourceTree is { } tree && generated.Any(g => g.FilePath == tree.FilePath))
            .Select(d => d.ToString())
            .ToArray();
        Assert.Empty(generatedErrors);
    }

    private static CSharpCompilation CreateCompilation(params string[] sources)
    {
        var paths = AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string platformAssemblies
            ? platformAssemblies.Split(System.IO.Path.PathSeparator)
            : AppDomain.CurrentDomain.GetAssemblies()
                .Where(assembly => !assembly.IsDynamic && !string.IsNullOrEmpty(assembly.Location))
                .Select(assembly => assembly.Location).ToArray();
        var references = paths
            .Select(path => CachedMetadataReference.FromFile(path));
        var compilation = CSharpCompilation.Create("DisposeBinding",
            new[] { Infrastructure }.Concat(sources).Select(source => CSharpSyntaxTree.ParseText(source)),
            references, new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        Assert.Empty(compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        return compilation;
    }

    private static GeneratorDriverRunResult Run(CSharpCompilation compilation)
    {
        GeneratorDriver driver = CSharpGeneratorDriver.Create(new AiDotNet.Generators.ModelStateGenerator());
        driver = driver.RunGeneratorsAndUpdateCompilation(compilation, out var output, out _);
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        return driver.GetRunResult();
    }

    private static string Generated(GeneratorDriverRunResult result)
        => string.Join("\n", result.GeneratedTrees.Select(tree => tree.ToString()));
}
