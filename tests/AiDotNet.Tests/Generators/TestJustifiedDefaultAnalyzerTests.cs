using System.Collections.Immutable;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Generators;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Xunit;

namespace AiDotNet.Tests.Generators;

/// <summary>
/// ADNDEFAULT001 (a default explained by a test) and ADNDEFAULT002 (its shrink-only list), and in particular the comments that
/// name a test without explaining a default.
/// </summary>
public sealed class TestJustifiedDefaultAnalyzerTests
{
    private static async Task<ImmutableArray<Diagnostic>> RunAsync(string members, string? baseline = null, bool gate = true)
    {
        // The rule asks only what a named value is, so the snippet needs no other types it names.
        var tree = CSharpSyntaxTree.ParseText("namespace N;\npublic class Model<T>\n{\n" + members + "\n}\npublic enum OptimizerKind { Adam, Sgd }\npublic class Configuration { public double Rate; public const double Usual = 0.1; }",
            new CSharpParseOptions(LanguageVersion.Latest, DocumentationMode.Parse, preprocessorSymbols: new[] { "NET10_0_OR_GREATER" }));
        Assert.DoesNotContain(tree.GetDiagnostics(), d => d.Severity == DiagnosticSeverity.Error);
        var compilation = CSharpCompilation.Create("Subject", new[] { tree },
            new[] { CachedMetadataReference.FromFile(typeof(object).Assembly.Location) },
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        var files = baseline is null
            ? ImmutableArray<AdditionalText>.Empty
            : ImmutableArray.Create<AdditionalText>(
                new ElementWiseAnalyzerTests.InMemoryText("TestJustifiedDefaultBaseline.txt", baseline));
        var diagnostics = await compilation
            .WithAnalyzers(ImmutableArray.Create<DiagnosticAnalyzer>(new TestJustifiedDefaultAnalyzer()),
                new AnalyzerOptions(files, new ElementWiseAnalyzerTests.GateOptionsProvider(gate)))
            .GetAnalyzerDiagnosticsAsync();
        Assert.DoesNotContain(diagnostics, d => d.Id == "AD0001");
        return diagnostics;
    }

    [Theory]
    [InlineData("// Halved so that MoreData_ShouldNotDegrade passes.\npublic double LearningRate { get; set; } = 0.0005;", "LearningRate")]
    [InlineData("/// <summary>Kept small for the 120 s gate.</summary>\npublic int Epochs { get; set; } = 3;", "Epochs")]
    [InlineData("public int Epochs { get; set; } = (1); // unit test budget", "Epochs")]
    [InlineData("private const double Rate = 1e-4; // the generated tests diverge above this", "Rate")]
    [InlineData("public Model()\n{\n    // AMSGrad keeps MoreData stable.\n    _optimizer = new AMSGradOptimizer<T>(this);\n}\nprivate object _optimizer;", "ctor")]
    [InlineData("public Model()\n{\n    _o = new AdamOptimizerOptions<T>\n    {\n        // Training_ShouldReduceLoss needs this.\n        InitialLearningRate = 1e-5,\n    };\n}\nprivate object _o;", "ctor")]
    [InlineData("public Model()\n{\n    _o = new AdamOptimizerOptions<T> { Beta1 = 0.5, // fits the test budget\n    };\n}\nprivate object _o;", "ctor")]
    [InlineData("/// <summary>SGD, because the memorization test stalls with Adam.</summary>\nprotected object GetOrCreateBaseOptimizer() => new SgdOptimizer<T>();", "GetOrCreateBaseOptimizer")]
    [InlineData("public void Fit(\n    // the CI time limit\n    int epochs = 2) { }", "Fit")]
    [InlineData("public void Fit(int epochs = 1) // unit test budget\n{ }", "Fit")]
    [InlineData("// Keep this small for SavedModel_AnswersLikeTheOriginal\npublic int Epochs { get; set; } = 3;", "Epochs")]
    [InlineData("// TrainingDefaults_HaveASource wants this.\npublic int Epochs { get; set; } = 3;", "Epochs")]
    [InlineData("private FooOptions _o = new(); // unit test budget", "_o")]
    [InlineData("private FooOptions? _o = new() { Budget = 5 }; // unit test budget", "_o")]
    [InlineData("public void Fit()\n{\n    // unit test budget\n    FooOptions o = new() { Budget = 5 };\n}", "Fit")]
    [InlineData("// Off, so that the unit tests stay fast.\npublic bool TestTimeAugmentation { get; set; } = false;", "TestTimeAugmentation")]
    [InlineData("// The MoreData test diverges with Adam.\nprotected OptimizerKind Kind => OptimizerKind.Sgd;", "Kind")]
    [InlineData("// Halved so that MoreData_ShouldNotDegrade passes.\nprotected double Rate => -0.0005;", "Rate")]
    [InlineData("// MoreData_ShouldNotDegrade diverges with the paper's options.\npublic Model()\n{\n    _o = new FooOptions { Rate = 1e-5 };\n}\nprivate object _o;", "ctor")]
    [InlineData("public Model()\n{\n    // Disabled for the unit tests.\n    UseAttention = false;\n}\npublic bool UseAttention { get; set; } = true;", "ctor")]
    [InlineData("public Model()\n{\n    // The MoreData test diverges with Adam.\n    Kind = OptimizerKind.Sgd;\n}\npublic OptimizerKind Kind { get; set; }", "ctor")]
    [InlineData("public Model()\n{\n    // unit test budget\n    _rate = Configuration.Usual;\n}\nprivate double _rate;", "ctor")]
    [InlineData("public void Fit()\n{\n    const int epochs = 1; // unit test budget\n    TrainFor(epochs);\n}", "Fit")]
    public async Task ADefaultExplainedByATest_IsAnError(string members, string member)
    {
        var diagnostic = Assert.Single(await RunAsync(members));
        Assert.Equal("ADNDEFAULT001", diagnostic.Id);
        Assert.Equal(DiagnosticSeverity.Error, diagnostic.Severity);
        Assert.Contains("N.Model`1." + member + " ", diagnostic.GetMessage());
    }

    [Theory]
    [InlineData("// Kingma and Ba 2015, algorithm 1.\npublic double Beta1 { get; set; } = 0.9;")]
    [InlineData("public void Reset()\n{\n    // Without this, Predict_ShouldBeDeterministic found stale state.\n    _state = null;\n}\nprivate object? _state;")]
    [InlineData("// Clone_ShouldProduceIdenticalOutput caught the shared array.\npublic int[] Copy(int[] a) => (int[])a.Clone();")]
    [InlineData("private class LayerPropertyAttribute\n{\n/// <summary>The shape for the generated tests.</summary>\npublic string TestInputShape { get; set; } = \"\";\n}")]
    [InlineData("/// <summary>256 made the training probes slow.</summary>\n[PaperDefault(64, Source = \"Section 3\")]\npublic int Width { get; set; } = 64;")]
    [InlineData("/// <summary>Lower it for a fast smoke test.</summary>\npublic int Depth { get; set; } = 6;")]
    [InlineData("// Three times the usual 10-second limit.\npublic const double MaxDuration = 30.0;")]
    [InlineData("private List<int> _seen = new(); // unit test budget")]
    [InlineData("public void Fit(object? data = null) // unit test budget\n{ }")]
    [InlineData("public Model(FooOptions options)\n{\n    // Read once: Predict_ShouldBeDeterministic found it changed later.\n    _rate = options.Rate;\n    // Predict_ShouldBeDeterministic found stale state.\n    _state = null;\n}\nprivate double _rate;\nprivate object? _state;")]
    [InlineData("public void Fit()\n{\n    int seen = 0; // unit test budget\n}")]
    [InlineData("public Model()\n{\n    // Preserve the configured rate in generated tests.\n    _rate = Settings.Rate;\n}\nprivate double _rate;\nprivate Configuration Settings { get; } = new();")]
    [InlineData("// Seconds before the request times out.\npublic int TimeoutSeconds { get; set; } = 30;")]
    public async Task OtherComments_AreNotReported(string members) => Assert.Empty(await RunAsync(members));

    [Fact]
    public async Task AListedDefault_PassesUntilASecondOneJoinsIt()
    {
        const string one = "public Model()\n{\n    // MoreData\n    _a = new AdamOptions();\n}\nprivate object _a, _b;";
        const string two = "public Model()\n{\n    // MoreData\n    _a = new AdamOptions();\n    // MoreData\n    _b = new AdamOptions();\n}\nprivate object _a, _b;";
        const string baseline = "# header\n1\tN.Model`1.ctor\n";
        Assert.Empty(await RunAsync(one, baseline));
        Assert.Equal(2, (await RunAsync(two, baseline)).Count(d => d.Id == "ADNDEFAULT001"));
    }

    [Fact]
    public async Task ARepairedDefault_MustLeaveTheList()
    {
        var diagnostic = Assert.Single(await RunAsync("public int Epochs { get; set; } = 200;", "1\tN.Model`1.Epochs\n"));
        Assert.Equal("ADNDEFAULT002", diagnostic.Id);
    }

    [Fact]
    public async Task ProjectsOutsideTheGate_AreNotRead()
        => Assert.Empty(await RunAsync("// MoreData\npublic double Rate { get; set; } = 1.0;", gate: false));
}
