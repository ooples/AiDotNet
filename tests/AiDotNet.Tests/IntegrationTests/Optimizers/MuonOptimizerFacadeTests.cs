using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>
/// End-to-end <see cref="AiModelBuilder{T, TInput, TOutput}"/> tests for <see cref="MuonOptimizer{T, TInput, TOutput}"/>
/// configured through <c>ConfigureOptimizer</c>: the in-memory build pipeline, the streaming path (which must run Muon's
/// own step rather than an 8-bit substitute, and match the unstreamed run), a credit-rule (non-backprop) model, and the
/// AdamW routing of the output head.
/// </summary>
public class MuonOptimizerFacadeTests
{
    private const int InputDim = 6;
    private const int HiddenDim = 8;
    private const int OutputDim = 3;
    private const int BatchSize = 4;
    private const int Samples = 24;

    private static FeedForwardNeuralNetwork<float> CreateMlp(int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var layers = new List<ILayer<float>>
        {
            CreateSeededDense(InputDim, HiddenDim, new TanhActivation<float>(), rng),
            CreateSeededDense(HiddenDim, HiddenDim, new TanhActivation<float>(), rng),
            CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), rng),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: OutputDim,
            layers: layers);
        return new FeedForwardNeuralNetwork<float>(
            arch, lossFunction: new MeanSquaredErrorLoss<float>(), options: new FeedForwardNeuralNetworkOptions());
    }

    private static DenseLayer<float> CreateSeededDense(int inputSize, int outputSize, IActivationFunction<float> activation, Random rng)
    {
        var layer = new DenseLayer<float>(outputSize, activation, AiDotNet.Initialization.InitializationStrategies<float>.Eager);
        _ = layer.Forward(new Tensor<float>(new[] { 1, inputSize }));
        var p = layer.GetParameters();
        var span = p.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.4);
        layer.SetParameters(p);
        return layer;
    }

    private static MuonOptimizer<float, Tensor<float>, Tensor<float>> CreateMuon(int epochs) =>
        new(null, new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.02,
            WeightDecay = 0.01,
            MaxIterations = epochs,
            BatchSize = BatchSize,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            EnableGradientClipping = false,
        });

    private static (Tensor<float>[] X, Tensor<float>[] Y, Tensor<float> StackedX, Tensor<float> StackedY) CreateDataset(int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var xs = new Tensor<float>[Samples];
        var ys = new Tensor<float>[Samples];
        var sx = new Tensor<float>(new[] { Samples, InputDim });
        var sy = new Tensor<float>(new[] { Samples, OutputDim });
        for (int i = 0; i < Samples; i++)
        {
            xs[i] = new Tensor<float>(new[] { InputDim });
            ys[i] = new Tensor<float>(new[] { OutputDim });
            for (int d = 0; d < InputDim; d++)
            {
                float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                xs[i][d] = v;
                sx[new[] { i, d }] = v;
            }
            for (int o = 0; o < OutputDim; o++)
            {
                float t = (float)Math.Sin(xs[i][o] + 0.5 * xs[i][o + 1]) * 0.8f;
                ys[i][o] = t;
                sy[new[] { i, o }] = t;
            }
        }
        return (xs, ys, sx, sy);
    }

    private static bool IsFinite(float v) => !float.IsNaN(v) && !float.IsInfinity(v);

    private static double Mse(Tensor<float> pred, Tensor<float> target)
    {
        double s = 0;
        for (int i = 0; i < pred.Length; i++)
        {
            double d = pred.GetFlat(i) - target.GetFlat(i);
            s += d * d;
        }
        return s / pred.Length;
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_InMemory_MuonReducesTrainingLoss()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 7);
        using var model = CreateMlp(seed: 3);
        double before = Mse(model.Predict(sx), sy);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(CreateMuon(epochs: 30))
            .BuildAsync(sx, sy);

        var pred = result.Predict(sx);
        for (int i = 0; i < pred.Length; i++) Assert.True(IsFinite(pred.GetFlat(i)));
        double after = Mse(pred, sy);
        Assert.True(after < before, $"Muon did not reduce the training MSE: before {before:G6}, after {after:G6}.");
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithWarmupStableDecaySchedule_ReachesTheOptimizer()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 17);
        using var model = CreateMlp(seed: 4);
        var muon = CreateMuon(epochs: 12);
        var schedule = new AiDotNet.LearningRateSchedulers.WarmupStableDecayScheduler(
            baseLearningRate: 0.02, warmupSteps: 2, decayStartStep: 6, decaySteps: 10);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(muon)
            .ConfigureLearningRateScheduler(schedule)
            .BuildAsync(sx, sy);

        Assert.Same(schedule, muon.LearningRateScheduler);
        var pred = result.Predict(sx);
        for (int i = 0; i < pred.Length; i++) Assert.True(IsFinite(pred.GetFlat(i)));
        // Past the decay start the schedule lowers the rate the optimizer steps with.
        Assert.True(muon.GetCurrentLearningRate() < 0.02,
            $"Expected the decayed rate below the base 0.02, got {muon.GetCurrentLearningRate()}.");
    }

    [Fact]
    public void StreamingResolver_RunsMuonsOwnStepRatherThanAnEightBitSubstitute()
    {
        var muon = CreateMuon(epochs: 1);
        var streaming = StreamingOptimizerResolver<float>.Create(muon, useStreamingDefaults: false,
            fallbackLearningRate: 1e-3, fallbackWeightDecay: 0.0, fullPrecision: false);
        Assert.IsNotType<StreamingAdam8Bit<float>>(streaming);
        Assert.StartsWith("ADAPTER|", StreamingOptimizerResolver<float>.BuildKey(muon, false, 0.0, fullPrecision: false));
    }

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_Streaming_MatchesUnstreamedReference()
    {
        var (xs, ys, _, _) = CreateDataset(seed: 11);

        using var refModel = CreateMlp(seed: 5);
        refModel.StreamingTraining = StreamingTrainingMode.ForceOff;
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(refModel)
            .ConfigureOptimizer(CreateMuon(epochs: 1))
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Samples, (i, _) => Task.FromResult((xs[i], ys[i])), BatchSize),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 101 })
            .BuildAsync();

        using var streamModel = CreateMlp(seed: 5);
        streamModel.EnableGradientCheckpointing(segmentSize: 1);
        streamModel.StreamingTraining = StreamingTrainingMode.ForceOn;
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(streamModel)
            .ConfigureOptimizer(CreateMuon(epochs: 1))
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Samples, (i, _) => Task.FromResult((xs[i], ys[i])), BatchSize),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 101 })
            .BuildAsync();

        Assert.NotNull(result);
        var initial = CreateMlp(seed: 5).GetParameters().ToArray();
        var refParams = refModel.GetParameters().ToArray();
        var streamParams = streamModel.GetParameters().ToArray();
        Assert.Equal(refParams.Length, streamParams.Length);

        double maxDiff = 0, moved = 0;
        for (int i = 0; i < refParams.Length; i++)
        {
            Assert.True(IsFinite(streamParams[i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(refParams[i] - streamParams[i]));
            moved = Math.Max(moved, Math.Abs(refParams[i] - initial[i]));
        }

        Assert.True(moved > 1e-4, "The reference run did not train.");
        Assert.True(maxDiff <= 1e-5, $"Streaming Muon diverged from the unstreamed run: maxDiff = {maxDiff:E3}.");
    }

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_CreditRuleModel_TrainsWithMuon()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 13);
        using var model = CreateMlp(seed: 9);
        var before = model.GetParameters().ToArray();

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(CreateMuon(epochs: 5))
            .ConfigureCreditRule(AiDotNet.NeuralNetworks.CreditAssignment.CreditRules.FeedbackAlignment<float>(seed: 42))
            .ConfigureLossFunction(new MeanSquaredErrorLoss<float>())
            .ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(sx, sy))
            .BuildAsync();

        var after = model.GetParameters().ToArray();
        Assert.Contains(Enumerable.Range(0, before.Length), i => Math.Abs(before[i] - after[i]) > 1e-6);
        Assert.All(after, v => Assert.True(IsFinite(v)));
        var pred = result.Predict(sx);
        for (int i = 0; i < pred.Length; i++) Assert.True(IsFinite(pred.GetFlat(i)));
    }

    [Fact]
    public void OutputHeadAndEmbeddings_AreRoutedToTheAdamWStep()
    {
        using var model = CreateMlp(seed: 1);
        var muon = new MuonOptimizer<float, Tensor<float>, Tensor<float>>(model);
        var adamOnly = muon.GetEmbeddingAndOutputHeadParameters();
        Assert.NotNull(adamOnly);
        if (adamOnly is null) return;

        var head = (LayerBase<float>)model.Layers[model.Layers.Count - 1];
        var hidden = (LayerBase<float>)model.Layers[0];
        Assert.All(head.GetTrainableParametersWithoutMaterialization(), t => Assert.True(adamOnly.Contains(t)));
        Assert.All(hidden.GetTrainableParametersWithoutMaterialization(), t => Assert.False(adamOnly.Contains(t)));
    }
}
