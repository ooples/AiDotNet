using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// The shared Chronos-T5 core against the official chronos code and Hugging Face's T5 (tools/reference-data/
/// chronos_reference.py): the MeanScaleUniformBins tokenizer, the batch cross-entropy with masked context and ignored
/// labels, the loss after one SGD step, and the token path of top-k = 1 sampling.
/// </summary>
public class ChronosReferenceTests
{
    private static JsonElement Fixture()
    {
        const string name = "chronos_reference.json";
        string relative = Path.Combine("UnitTests", "TimeSeries", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e) =>
        e.EnumerateArray().Select(v => v.ValueKind == JsonValueKind.Null ? double.NaN : v.GetDouble()).ToArray();

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static bool[] Bools(JsonElement e) => e.EnumerateArray().Select(v => v.GetBoolean()).ToArray();

    private static ChronosT5Settings Settings(int topK = 50, int samples = 20) => new()
    {
        ContextLength = 12, PredictionLength = 4, NumTokens = 64, LowLimit = -15, HighLimit = 15, ModelDim = 16,
        FeedForwardDim = 32, KeyValueDim = 8, NumHeads = 2, NumLayers = 2, RelativeAttentionBuckets = 8,
        RelativeAttentionMaxDistance = 16, NumSamples = samples, Temperature = 1, TopK = topK, TopP = 1,
    };

    private static (ChronosT5<double> core, List<LayerBase<double>> layers) Core(JsonElement state, ChronosT5Settings settings)
    {
        var layers = new List<LayerBase<double>>();
        var core = new ChronosT5<double>(AiDotNetEngine.Current, layers, settings, dropoutRate: 0);
        core.LoadTorchWeights((name, shape) =>
        {
            var v = Values(state.GetProperty(name));
            Assert.Equal(shape.Aggregate(1, (a, b) => a * b), v.Length);
            return v;
        });
        return (core, layers);
    }

    [Fact]
    public void Tokenizer_MatchesMeanScaleUniformBins()
    {
        var f = Fixture();
        var released = new ChronosTokenizer(4096, -15, 15, 512);
        var expected = Values(f.GetProperty("released_centers"));
        Assert.Equal(expected.Length, released.Centers.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal((float)expected[i], released.Centers[i]);

        var tokenizer = new ChronosTokenizer(64, -15, 15, 12);
        var centers = Values(f.GetProperty("centers"));
        for (int i = 0; i < centers.Length; i++) Assert.Equal((float)centers[i], tokenizer.Centers[i]);
        var boundaries = Values(f.GetProperty("boundaries"));
        for (int i = 0; i < boundaries.Length; i++) Assert.Equal((float)boundaries[i], tokenizer.Boundaries[i + 1]);

        var series = Values(f.GetProperty("series"));
        var (ids, mask, scale) = tokenizer.Context(series.Take(16).ToArray());
        Assert.Equal(Ints(f.GetProperty("context_ids")), ids);
        Assert.Equal(Bools(f.GetProperty("context_mask")), mask);
        Assert.Equal((float)f.GetProperty("scale").GetDouble(), scale);
        var (labelIds, labelMask) = tokenizer.Label(series.Skip(16).Take(4).ToArray(), scale);
        Assert.Equal(Ints(f.GetProperty("label_ids")), labelIds);
        Assert.Equal(Bools(f.GetProperty("label_mask")), labelMask);

        // The reference left-pads the short context to 12 with masked PAD tokens; unpadded, the rest is the same.
        var (shortIds, shortMask, shortScale) = tokenizer.Context(Values(f.GetProperty("short")));
        Assert.Equal(Ints(f.GetProperty("short_ids")).Skip(6), shortIds);
        Assert.Equal(Bools(f.GetProperty("short_mask")).Skip(6), shortMask);
        Assert.Equal((float)f.GetProperty("short_scale").GetDouble(), shortScale);
        Assert.Equal(Ints(f.GetProperty("short_label_ids")), tokenizer.Label(Values(f.GetProperty("short_future")), shortScale).Ids);

        var values = Values(f.GetProperty("values"));
        for (int token = 0; token < values.Length; token++) Assert.Equal((float)values[token], (float)tokenizer.Value(token, scale));
    }

    [Fact(Timeout = 120000)]
    public async Task BatchLoss_AndOneSgdStep_MatchTheReference()
    {
        await Task.Yield();
        var f = Fixture();
        var (core, layers) = Core(f.GetProperty("state"), Settings());
        var series = Values(f.GetProperty("series"));
        var windows = new List<(double[] Context, double[] Future)>
        {
            (series.Take(16).ToArray(), series.Skip(16).Take(4).ToArray()),
            (Values(f.GetProperty("short")), Values(f.GetProperty("short_future"))),
        };
        var random = new Random(0);
        IReadOnlyList<Tensor<double>> parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        Tensor<double> loss;
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            loss = core.BatchLoss(windows, training: false, random);
            grads = tape.ComputeGradients(loss, sources: parameters);
        }
        Assert.True(Math.Abs(f.GetProperty("loss").GetDouble() - loss[0]) < 1e-12, $"{f.GetProperty("loss").GetDouble()} vs {loss[0]}");

        foreach (var p in parameters)
        {
            if (!grads.TryGetValue(p, out var g)) continue;
            for (int i = 0; i < p.Length; i++) p[i] -= 0.1 * g[i];
            AiDotNetEngine.Current.InvalidatePersistentTensor(p);
        }
        var after = core.BatchLoss(windows, training: false, random);
        Assert.True(Math.Abs(f.GetProperty("loss_after_sgd").GetDouble() - after[0]) < 1e-12,
            $"{f.GetProperty("loss_after_sgd").GetDouble()} vs {after[0]}");
    }

    [Fact(Timeout = 120000)]
    public async Task ABatchTrainedInSeveralPasses_TakesTheWholeBatchsStep()
    {
        await Task.Yield();
        // Windows of different lengths, with missing values in the context and in the future, so the passes hold
        // different numbers of label tokens.
        var windows = Enumerable.Range(0, 5).Select(b => (
            Context: Enumerable.Range(0, 12 - b).Select(i => i == b ? double.NaN : Math.Sin(0.7 * i + b) * 3).ToArray(),
            Future: Enumerable.Range(0, 4).Select(i => i < b - 1 ? double.NaN : Math.Cos(0.7 * i + b) * 3).ToArray())).ToList();
        (double Loss, double Evaluated, double[] Gradient, double[] Parameters) Step(long passBytes, int expectedPerPass)
        {
            var settings = new ChronosT5Settings
            {
                ContextLength = 12, PredictionLength = 4, NumTokens = 64, ModelDim = 16, FeedForwardDim = 32, KeyValueDim = 8,
                NumHeads = 2, NumLayers = 2, TrainingSteps = 4, BatchSize = 5,
            };
            Assert.Equal(expectedPerPass, Math.Min(5, ChronosT5<double>.WindowsPerPass(settings, passBytes)));
            var layers = new List<LayerBase<double>>();
            var core = new ChronosT5<double>(AiDotNetEngine.Current, layers, settings, dropoutRate: 0) { PassMemoryBytes = passBytes };
            core.InitializeLikeReference(new Random(5));
            var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
            double evaluated = core.EvaluateLoss(windows, new Random(6));
            var gradient = Array.Empty<double>();
            double loss = core.TrainStep(parameters, windows, core.CreateOptimizer(), new Random(6), gradients =>
            {
                gradient = parameters.Where(p => gradients.ContainsKey(p)).SelectMany(p => gradients[p].ToArray()).ToArray();
                // A sum recorded on a pass's tape keeps every earlier pass's gradients in memory.
                if (expectedPerPass == 1) Assert.All(gradients.Values, g => Assert.Null(g.GradFn));
            });
            return (loss, evaluated, gradient, parameters.SelectMany(p => p.ToArray()).ToArray());
        }

        var whole = Step(1L << 30, 5);
        var split = Step(1, 1);
        Assert.Equal(whole.Loss, whole.Evaluated, 10);
        Assert.Equal(whole.Loss, split.Loss, 10);
        Assert.Equal(whole.Evaluated, split.Evaluated, 10);
        Assert.NotEmpty(whole.Gradient);
        Assert.Equal(whole.Gradient.Length, split.Gradient.Length);
        Assert.All(whole.Gradient.Zip(split.Gradient, (x, y) => Math.Abs(x - y)), d => Assert.True(d < 1e-10, $"{d}"));
        Assert.All(whole.Parameters.Zip(split.Parameters, (x, y) => Math.Abs(x - y)), d => Assert.True(d < 1e-7, $"{d}"));
    }

    [Fact]
    public void ADefaultSizedBatch_IsSplit_AndSmallModelsAreNot()
    {
        var defaults = new ChronosT5Settings();
        Assert.Equal(1, ChronosT5<float>.WindowsPerPass(defaults, 1L << 30));
        Assert.Equal(1, ChronosT5<double>.WindowsPerPass(defaults, 1L << 30));
        Assert.InRange(ChronosT5<float>.WindowsPerPass(defaults, 8L << 30), 8, 20);
        var small = new ChronosT5Settings { ContextLength = 32, PredictionLength = 4, ModelDim = 16, FeedForwardDim = 32, KeyValueDim = 8, NumHeads = 2, NumLayers = 1 };
        Assert.True(ChronosT5<double>.WindowsPerPass(small, 1L << 30) > 256);
    }

    [Fact(Timeout = 120000)]
    public async Task TopOneSampling_FollowsTheReferencePath()
    {
        await Task.Yield();
        var f = Fixture();
        var (core, _) = Core(f.GetProperty("generator_state"), Settings(topK: 1, samples: 2));
        var context = Values(f.GetProperty("series")).Take(16).ToArray();
        var scale = core.Tokenizer.Context(context).Scale;
        var expected = Ints(f.GetProperty("generated")).Select(t => core.Tokenizer.Value(t, scale)).ToArray();
        var paths = core.SamplePaths(context, 4, new Random(3));
        Assert.Equal(2, paths.Length);
        foreach (var path in paths) Assert.Equal(expected, path);
    }

    [Fact]
    public void MedianAndQuantile_FollowTorch()
    {
        Assert.Equal(2.0, ChronosT5<double>.Median(new[] { 4.0, 1.0, 2.0, 3.0 }));
        Assert.Equal(3.0, ChronosT5<double>.Median(new[] { 5.0, 1.0, 3.0 }));
        Assert.Equal(1.75, ChronosT5<double>.Quantile(new[] { 1.0, 2.0, 3.0, 4.0 }, 0.25), 12);
    }
}
