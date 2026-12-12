using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Diagnostics;

/// <summary>
/// The loss-attribution report end to end through <see cref="AiModelBuilder{T, TInput, TOutput}"/>: enabled by
/// <see cref="ProfilingConfig"/>, measured at the end of training on the held-out data the build holds, and surfaced
/// as <see cref="ProfileReport.LossAttribution"/> on the in-memory and the streaming paths.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class LossAttributionFacadeTests
{
    private const int InDim = 4;
    private const int Classes = 3;
    private const int N = 60;

    private static ProfilingConfig Profiling() => new()
    {
        Enabled = true,
        EnableLossAttribution = true,
        EnableWeightBitEntropy = true,
        EnableBitPlaneSensitivity = true,
        LossAttributionMaxLayers = 2,
        LossAttributionMaxEvalSamples = 16,
    };

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Optimizer(int epochs) =>
        new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.02,
            MaxIterations = epochs,
            BatchSize = 8,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
        });

    private static FeedForwardNeuralNetwork<float> Classifier()
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: InDim, outputSize: Classes, layers: layers);
        return new FeedForwardNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
    }

    private static (Tensor<float>[] Xs, Tensor<float>[] Ys) Samples(int seed)
    {
        var rng = new Random(seed);
        var xs = new Tensor<float>[N];
        var ys = new Tensor<float>[N];
        for (int i = 0; i < N; i++)
        {
            var x = new Tensor<float>(new[] { InDim });
            for (int d = 0; d < InDim; d++) x[d] = (float)(rng.NextDouble() * 2 - 1);
            int label = x[0] + x[1] > 0.4f ? 2 : x[0] - x[2] > 0f ? 1 : 0;
            var y = new Tensor<float>(new[] { Classes });
            y[label] = 1f;
            xs[i] = x;
            ys[i] = y;
        }

        return (xs, ys);
    }

    private static Tensor<float> Stack(Tensor<float>[] rows)
    {
        int width = rows[0].Length;
        var result = new Tensor<float>(new[] { rows.Length, width });
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < width; j++) result[i * width + j] = rows[i][j];
        return result;
    }

    private static void AssertPopulated(LossAttributionReport? report, int parameterCount)
    {
        Assert.NotNull(report);
        var r = report ?? throw new InvalidOperationException("No report.");
        Assert.True(r.EvaluatedSamples > 0);
        var tokens = Assert.IsType<TokenNllSummary>(r.TokenNll);
        Assert.True(tokens.ScoredTokens > 0);
        Assert.Equal(Classes, tokens.VocabularySize);
        Assert.False(double.IsNaN(tokens.MeanNllNats));
        Assert.Equal(tokens.ScoredTokens * (Math.Log(Classes, 2) - tokens.MeanNllNats / Math.Log(2)), tokens.StoredInformationBits, 6);

        var entropies = Assert.IsAssignableFrom<IReadOnlyList<WeightBitEntropy>>(r.WeightBitEntropies);
        Assert.Equal(parameterCount, entropies.Sum(e => e.ParameterCount));
        Assert.All(entropies, e => Assert.InRange(e.PlugInEntropyBits, 0.0, 16.0));

        var ablations = Assert.IsAssignableFrom<IReadOnlyList<LayerAblationEntry>>(r.LayerAblations);
        Assert.Equal(2, ablations.Count);
        var planes = Assert.IsAssignableFrom<IReadOnlyList<LayerBitPlaneSensitivity>>(r.BitPlaneSensitivities);
        Assert.Equal(2, planes.Count);
        Assert.All(planes, p => Assert.Equal(16, p.Bits.Count));
        Assert.NotNull(r.TokenFrequencyBuckets);
    }

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_InMemory_AttachesTheMeasuredReport()
    {
        await Task.Yield();
        var (xs, ys) = Samples(seed: 1);
        using var model = Classifier();
        var optimizer = Optimizer(epochs: 3);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureProfiling(Profiling())
            .BuildAsync(Stack(xs), Stack(ys));

        var profile = Assert.IsType<ProfileReport>(result.ProfilingReport);
        var before = model.GetParameters().ToArray();
        AssertPopulated(profile.LossAttribution, before.Length);
        // Held-out TEST split (the validation split drives model selection): 15% of 60 rows.
        Assert.Equal("test", profile.LossAttribution?.EvaluationSplit);
        Assert.Equal(9, profile.LossAttribution?.EvaluatedSamples);
        Assert.Equal(9, profile.LossAttribution?.TokenNll?.ScoredTokens);
        Assert.Null(profile.LossAttribution?.Error);
    }

    [Fact(Timeout = 300000)]
    public async Task BuildAsync_InMemory_TheReportLeavesTheReturnedModelBitIdentical()
    {
        await Task.Yield();
        var (xs, ys) = Samples(seed: 4);
        var probe = Stack(Samples(seed: 5).Xs.Take(6).ToArray());
        float[] initial;
        using (var template = Classifier()) initial = template.GetParameters().ToArray();

        async Task<(float[] Parameters, float[] Predictions)> Train(bool profile)
        {
            using var model = Classifier();
            model.SetParameters(new Vector<float>(initial));
            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(Optimizer(epochs: 2));
            if (profile) builder = builder.ConfigureProfiling(Profiling());
            var result = await builder.BuildAsync(Stack(xs), Stack(ys));
            if (profile) Assert.NotNull(result.ProfilingReport?.LossAttribution?.TokenNll);
            return (model.GetParameters().ToArray(), result.Predict(probe).ToArray());
        }

        // Same initial weights, same data and split: the build with the report
        // must return the same model, bit for bit, as the build without it.
        var plain = await Train(profile: false);
        var measured = await Train(profile: true);

        Assert.Equal(plain.Parameters.Select(Bits), measured.Parameters.Select(Bits));
        Assert.Equal(plain.Predictions.Select(Bits), measured.Predictions.Select(Bits));
    }

    private static int Bits(float v) => BitConverter.ToInt32(BitConverter.GetBytes(v), 0);

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_Streaming_AttachesTheMeasuredReport()
    {
        await Task.Yield();
        var (xs, ys) = Samples(seed: 2);
        var (vx, vy) = Samples(seed: 99);
        using var model = Classifier();
        model.StreamingTraining = StreamingTrainingMode.ForceOn;
        var optimizer = Optimizer(epochs: 1);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureProfiling(Profiling())
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(N, (i, _) => Task.FromResult((xs[i], ys[i])), 8),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                {
                    Seed = 7,
                    MaxSteps = 4,
                    ValidationLoader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                        N, (i, _) => Task.FromResult((vx[i], vy[i])), 8),
                })
            .BuildAsync();

        var profile = Assert.IsType<ProfileReport>(result.ProfilingReport);
        AssertPopulated(profile.LossAttribution, model.GetParameters().Length);
        Assert.Equal(16, profile.LossAttribution?.EvaluatedSamples);
        Assert.Equal("streaming-validation", profile.LossAttribution?.EvaluationSplit);
    }

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_StreamingWithoutValidationLoader_ReportsWhyTheTokenSectionsAreMissing()
    {
        await Task.Yield();
        var (xs, ys) = Samples(seed: 6);
        using var model = Classifier();
        model.StreamingTraining = StreamingTrainingMode.ForceOn;

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Optimizer(epochs: 1))
            .ConfigureProfiling(Profiling())
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(N, (i, _) => Task.FromResult((xs[i], ys[i])), 8),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 7, MaxSteps = 2 })
            .BuildAsync();

        var report = Assert.IsType<LossAttributionReport>(result.ProfilingReport?.LossAttribution);
        Assert.Null(report.TokenNll);
        Assert.Null(report.EvaluationSplit);
        Assert.Contains(report.Notes, n => n.Contains("ValidationLoader"));
        Assert.NotNull(report.WeightBitEntropies);
    }

    [Fact]
    public async Task BuildAsync_FlagsWithoutProfilingEnabled_FailBeforeTraining()
    {
        var (xs, ys) = Samples(seed: 3);
        using var model = Classifier();
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Optimizer(epochs: 1))
            .ConfigureProfiling(new ProfilingConfig { Enabled = false, EnableLossAttribution = true });

        await Assert.ThrowsAsync<InvalidOperationException>(() => builder.BuildAsync(Stack(xs), Stack(ys)));
    }
}
