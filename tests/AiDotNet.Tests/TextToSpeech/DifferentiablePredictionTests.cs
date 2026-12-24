using System.Text.RegularExpressions;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// <c>Predict</c> opens the no-grad scope for every network and <c>PredictWithGradients</c> leaves it out. A
/// <c>PredictCore</c> that opens a scope of its own makes <c>PredictWithGradients</c> record nothing.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class DifferentiablePredictionTests
{
    // Their own pull request (#3264) removes the scope; drop these names once it is merged.
    private static readonly HashSet<string> RepairedElsewhere = new(StringComparer.Ordinal)
    {
        "VGGNetwork.cs", "ResNetNetwork.cs", "MobileNetV2Network.cs",
    };

    private static readonly Regex Header =
        new(@"^(?<indent>\s+)protected override Tensor<T> PredictCore\(", RegexOptions.CultureInvariant);

    // A declaration covers the rest of the method. A using statement around one part, such as a frozen encoder, is allowed.
    private static readonly Regex OwnScope =
        new(@"^\s*using (var|NoGradScope<T>) \w+ = new ([\w.]+\.)?NoGradScope<T>\(\);", RegexOptions.CultureInvariant);

    [Fact(Timeout = 120000)]
    public async Task NoPredictCoreOpensItsOwnNoGradScope()
    {
        await Task.Yield();
        string root = SourceRoot();
        int methods = 0;
        var offenders = new List<string>();
        foreach (string file in Directory.EnumerateFiles(root, "*.cs", SearchOption.AllDirectories))
        {
            if (RepairedElsewhere.Contains(Path.GetFileName(file))) continue;
            string[] lines = File.ReadAllLines(file);
            for (int i = 0; i + 1 < lines.Length; i++)
            {
                var header = Header.Match(lines[i]);
                if (!header.Success) continue;
                methods++;
                string indent = header.Groups["indent"].Value;
                // An expression-bodied method has no room for a declaration.
                if (!lines[i + 1].StartsWith(indent + "{", StringComparison.Ordinal)) continue;
                for (int j = i + 2; j < lines.Length && !lines[j].StartsWith(indent + "}", StringComparison.Ordinal); j++)
                    if (OwnScope.IsMatch(lines[j])) offenders.Add(file.Substring(root.Length + 1) + ":" + (j + 1));
            }
        }

        Assert.True(methods > 100, $"Only {methods} PredictCore overrides were found, so the search no longer matches the source.");
        Assert.True(offenders.Count == 0,
            "PredictCore must not open a NoGradScope; Predict already does: " + string.Join(", ", offenders));
    }

    [Fact(Timeout = 240000)]
    public async Task Vocoder_PredictWithGradients_ReachesItsInput()
    {
        await Task.Yield();
        using var model = HiFiGanFusedExecutionTests.Create();
        AssertReachesInput(model, Wave(1, 8, 16));
    }

    [Fact(Timeout = 240000)]
    public async Task MultimodalNetwork_PredictWithGradients_ReachesItsInput()
    {
        await Task.Yield();
        using var model = new UnifiedMultimodalNetwork<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputSize: 32, outputSize: 10),
            new UnifiedMultimodalNetworkOptions { EmbeddingDimension = 32, NumTransformerLayers = 1 },
            seed: 42);
        AssertReachesInput(model, Wave(32));
    }

    private static void AssertReachesInput(NeuralNetworkBase<float> model, Tensor<float> input)
    {
        float[] expected = model.Predict(input).ToArray();
        using var tape = new GradientTape<float>();
        var output = model.PredictWithGradients(input);
        float[] actual = output.ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < actual.Length; i++)
            Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 1e-5f * (1 + Math.Abs(expected[i])));

        var engine = AiDotNetEngine.Current;
        var loss = engine.ReduceSum(engine.TensorSquare(output), null);
        float[] gradient = tape.ComputeGradients(loss, new[] { input })[input].ToArray();
        Assert.All(gradient, v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
        Assert.Contains(gradient, v => v != 0);
    }

    private static Tensor<float> Wave(params int[] shape) =>
        new(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => .2f * (float)Math.Sin(i * .17)).ToArray(), shape);

    private static string SourceRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string src = Path.Combine(dir.FullName, "src");
            if (File.Exists(Path.Combine(src, "AiDotNet.csproj"))) return src;
        }

        throw new DirectoryNotFoundException("The repository's src folder was not found above " + AppContext.BaseDirectory + ".");
    }
}
