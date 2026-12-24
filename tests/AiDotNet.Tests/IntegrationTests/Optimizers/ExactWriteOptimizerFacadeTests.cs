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
using AiDotNet.Tensors.Engines;
using AiDotNet.Tests.Helpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>
/// End-to-end <see cref="AiModelBuilder{T, TInput, TOutput}"/> tests for <see cref="ExactWriteOptimizer{T, TInput, TOutput}"/>
/// configured through <c>ConfigureOptimizer</c>: the in-memory pipeline (every dense weight takes the exact write, the
/// statistics transport runs), the streaming path (its own step, matching the unstreamed run), a credit-rule model (no
/// tape statistics: AdamW step), and option validation.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class ExactWriteOptimizerFacadeTests
{
    private readonly ITestOutputHelper _output;

    public ExactWriteOptimizerFacadeTests(ITestOutputHelper output) => _output = output;

    private const int InputDim = 6;
    private const int HiddenDim = 8;
    private const int OutputDim = 3;
    private const int BatchSize = 8;
    private const int Samples = 48;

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

    private static ExactWriteOptimizer<float, Tensor<float>, Tensor<float>> CreateExactWrite(int epochs, int transportEvery = 2) =>
        new(null, new ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            MaxIterations = epochs,
            BatchSize = BatchSize,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            EnableGradientClipping = false,
            PriorSteps = 20,
            Eta = 0.3,
            TrustRegion = 0.05,
            StatSubsample = 1.0,
            FactorRefreshEvery = 2,
            TransportEvery = transportEvery,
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

    // The compiled forward and backward serve every gradient-based optimizer without a fused kernel, not only the exact
    // write: each still trains through its own Step.
    [Theory(Timeout = 180000)]
    [InlineData("muon")]
    [InlineData("adafactor")]
    public async Task BuildAsync_UnfusedOptimizer_TrainsThroughTheCompiledGradients(string name)
    {
        var (_, _, sx, sy) = CreateDataset(seed: 7);
        using var model = CreateMlp(seed: 3);
        double before = Mse(model.Predict(sx), sy);
        IOptimizer<float, Tensor<float>, Tensor<float>> optimizer = name == "muon"
            ? new MuonOptimizer<float, Tensor<float>, Tensor<float>>(null, new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 30, BatchSize = BatchSize, InitialLearningRate = 0.02,
                UseAdaptiveLearningRate = false, UseEarlyStopping = false,
            })
            : new AdafactorOptimizer<float, Tensor<float>, Tensor<float>>(null, new AdafactorOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 30, BatchSize = BatchSize, InitialLearningRate = 0.01,
                UseAdaptiveLearningRate = false, UseEarlyStopping = false,
            });

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .BuildAsync(sx, sy);

        var pred = result.Predict(sx);
        for (int i = 0; i < pred.Length; i++) Assert.True(IsFinite(pred.GetFlat(i)));
        double after = Mse(pred, sy);
        Assert.True(after < before, $"{name} did not reduce the training MSE: before {before:G6}, after {after:G6}.");
        Assert.True(model.CompiledGradientsStepCount > 0, $"{name} never trained through the compiled gradients.");
    }

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_WeightWiderThanTheOutputFactor_TakesTheAdamWStep()
    {
        // A 600-output layer is past the 512 outputs the output factor covers: its write would be whitened on the input
        // side only, so it takes the AdamW step and is never captured; the narrow layer it feeds is still exact-written.
        const int Wide = 600;
        var (_, _, sx, sy) = CreateDataset(seed: 31);
        var rng = RandomHelper.CreateSeededRandom(5);
        var wide = CreateSeededDense(InputDim, Wide, new TanhActivation<float>(), rng);
        var narrow = CreateSeededDense(Wide, OutputDim, new IdentityActivation<float>(), rng);
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: OutputDim,
            layers: new List<ILayer<float>> { wide, narrow });
        using var model = new FeedForwardNeuralNetwork<float>(
            arch, lossFunction: new MeanSquaredErrorLoss<float>(), options: new FeedForwardNeuralNetworkOptions());
        // The weight matrix alone: GetParameters also holds the bias, which moves even if the matrix does not.
        var wideBefore = wide.GetWeights().ToArray();
        double before = Mse(model.Predict(sx), sy);
        var optimizer = CreateExactWrite(epochs: 20);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .BuildAsync(sx, sy);

        Assert.Equal(1, optimizer.LastStepExactWriteCount);
        var wideAfter = wide.GetWeights().ToArray();
        double moved = 0;
        for (int i = 0; i < wideAfter.Length; i++)
        {
            Assert.True(IsFinite(wideAfter[i]));
            moved = Math.Max(moved, Math.Abs(wideAfter[i] - wideBefore[i]));
        }
        Assert.True(moved > 0, "The wide weight was not updated by the AdamW step.");
        double after = Mse(model.Predict(sx), sy);
        Assert.True(after < before, $"Training did not reduce the MSE: before {before:G6}, after {after:G6}.");
    }

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_WeightWiderThanTheOutputFactor_MovesOnTheFirstStep()
    {
        // The first step has no layer statistics, so it leaves exact-write weights unchanged; a weight too wide for the
        // exact write is not waiting for statistics and must take its AdamW step on that same first batch.
        const int Wide = 600;
        var (_, _, allX, allY) = CreateDataset(seed: 37);
        var sx = new Tensor<float>(new[] { BatchSize, InputDim });
        var sy = new Tensor<float>(new[] { BatchSize, OutputDim });
        for (int i = 0; i < BatchSize; i++)
        {
            for (int d = 0; d < InputDim; d++) sx[new[] { i, d }] = allX[new[] { i, d }];
            for (int o = 0; o < OutputDim; o++) sy[new[] { i, o }] = allY[new[] { i, o }];
        }
        var rng = RandomHelper.CreateSeededRandom(6);
        var wide = CreateSeededDense(InputDim, Wide, new TanhActivation<float>(), rng);
        var narrow = CreateSeededDense(Wide, OutputDim, new IdentityActivation<float>(), rng);
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: OutputDim,
            layers: new List<ILayer<float>> { wide, narrow });
        using var model = new FeedForwardNeuralNetwork<float>(
            arch, lossFunction: new MeanSquaredErrorLoss<float>(), options: new FeedForwardNeuralNetworkOptions());
        var wideBefore = wide.GetWeights().ToArray();
        var narrowBefore = narrow.GetWeights().ToArray();
        var optimizer = CreateExactWrite(epochs: 1);

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .BuildAsync(sx, sy);

        Assert.Equal(0, optimizer.LastStepExactWriteCount);
        var wideAfter = wide.GetWeights().ToArray();
        double moved = 0;
        for (int i = 0; i < wideAfter.Length; i++) moved = Math.Max(moved, Math.Abs(wideAfter[i] - wideBefore[i]));
        Assert.True(moved > 0, "The wide weight matrix did not take its AdamW step on the first batch.");
        Assert.Equal(narrowBefore, narrow.GetWeights().ToArray());
    }

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_InMemory_WritesEveryDenseWeight_TransportsAndReducesLoss()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 7);
        using var model = CreateMlp(seed: 3);
        double before = Mse(model.Predict(sx), sy);
        var optimizer = CreateExactWrite(epochs: 30);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .BuildAsync(sx, sy);

        var pred = result.Predict(sx);
        for (int i = 0; i < pred.Length; i++) Assert.True(IsFinite(pred.GetFlat(i)));
        double after = Mse(pred, sy);
        Assert.True(after < before, $"Exact write did not reduce the training MSE: before {before:G6}, after {after:G6}.");
        Assert.Equal(3, optimizer.LastStepExactWriteCount);
        Assert.True(optimizer.TransportCount > 0, "The dense-to-dense statistics transport never ran.");
        // The optimizer has no fused kernel: the compiled plan ran the forward and backward, the optimizer the update.
        Assert.True(model.CompiledGradientsStepCount > 0,
            $"No step ran the compiled forward and backward ({model.LastFusedGateMissReason}).");
    }

    [Fact]
    public void StreamingResolver_RunsTheExactWriteStepItself()
    {
        var ew = CreateExactWrite(epochs: 1);
        var streaming = StreamingOptimizerResolver<float>.Create(ew, useStreamingDefaults: false,
            fallbackLearningRate: 1e-3, fallbackWeightDecay: 0.0, fullPrecision: false);
        Assert.IsNotType<StreamingAdam8Bit<float>>(streaming);
        Assert.StartsWith("ADAPTER|", StreamingOptimizerResolver<float>.BuildKey(ew, false, 0.0, fullPrecision: false));
    }

    [Fact(Timeout = 240000)]
    public async Task BuildAsync_Streaming_MatchesUnstreamedReference()
    {
        var (xs, ys, _, _) = CreateDataset(seed: 11);

        using var refModel = CreateMlp(seed: 5);
        refModel.StreamingTraining = StreamingTrainingMode.ForceOff;
        var refOptimizer = CreateExactWrite(epochs: 1);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(refModel)
            .ConfigureOptimizer(refOptimizer)
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Samples, (i, _) => Task.FromResult((xs[i], ys[i])), BatchSize),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 101 })
            .BuildAsync();

        using var streamModel = CreateMlp(seed: 5);
        streamModel.EnableGradientCheckpointing(segmentSize: 1);
        streamModel.StreamingTraining = StreamingTrainingMode.ForceOn;
        var streamOptimizer = CreateExactWrite(epochs: 1);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(streamModel)
            .ConfigureOptimizer(streamOptimizer)
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Samples, (i, _) => Task.FromResult((xs[i], ys[i])), BatchSize),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 101 })
            .BuildAsync();

        Assert.NotNull(result);
        Assert.Equal(3, refOptimizer.LastStepExactWriteCount);
        Assert.Equal(3, streamOptimizer.LastStepExactWriteCount);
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
        Assert.True(maxDiff <= 1e-4, $"Streaming exact write diverged from the unstreamed run: maxDiff = {maxDiff:E3}; transports ref {refOptimizer.TransportCount} stream {streamOptimizer.TransportCount}.");
    }

    [Fact(Timeout = 180000)]
    public async Task BuildAsync_CreditRuleModel_TrainsThroughTheAdamWStep()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 13);
        using var model = CreateMlp(seed: 9);
        var before = model.GetParameters().ToArray();
        var optimizer = CreateExactWrite(epochs: 5);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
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

    [Fact(Timeout = 300000)]
    [Trait("Category", "GPU")]
    public async Task BuildAsync_OnTheGpuEngine_MatchesTheCpuRun()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 21);

        async Task<(float[] Params, ExactWriteOptimizer<float, Tensor<float>, Tensor<float>> Opt)> Train(bool onGpu)
        {
            using var model = CreateMlp(seed: 6);
            var opt = CreateExactWrite(epochs: 10);
            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(opt)
                .ConfigureGpuAcceleration(new AiDotNet.Engines.GpuAccelerationConfig
                {
                    DeviceType = onGpu ? AiDotNet.Engines.GpuDeviceType.CUDA : AiDotNet.Engines.GpuDeviceType.CPU,
                    UsageLevel = onGpu ? AiDotNet.Engines.GpuUsageLevel.AlwaysGpu : AiDotNet.Engines.GpuUsageLevel.AlwaysCpu,
                })
                .BuildAsync(sx, sy);
            return (model.GetParameters().ToArray(), opt);
        }

        var previous = AiDotNetEngine.Current;
        // The test assembly sets the AIDOTNET_DISABLE_GPU opt-out at load; the GPU run lifts it (the LastStepOnGpu
        // assertion below checks the exact write really ran on the device).
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        (float[] Params, ExactWriteOptimizer<float, Tensor<float>, Tensor<float>> Opt) cpu, gpuRun;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            cpu = await Train(onGpu: false);
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            using var gpu = new RequiredGpuTestContract(_output);
            AiDotNetEngine.Current = gpu.Engine;
            gpuRun = await Train(onGpu: true);
            gpu.AssertExecuted();
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
            AiDotNetEngine.Current = previous;
        }

        Assert.False(cpu.Opt.LastStepOnGpu);
        Assert.True(gpuRun.Opt.LastStepOnGpu, "The GPU run's exact write did not execute on the GPU engine.");
        Assert.Equal(3, gpuRun.Opt.LastStepExactWriteCount);
        Assert.Equal(cpu.Opt.TransportCount, gpuRun.Opt.TransportCount);
        double maxDiff = 0, scale = 0;
        for (int i = 0; i < cpu.Params.Length; i++)
        {
            Assert.True(IsFinite(gpuRun.Params[i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(cpu.Params[i] - gpuRun.Params[i]));
            scale = Math.Max(scale, Math.Abs(cpu.Params[i]));
        }
        _output.WriteLine($"max |cpu - gpu| = {maxDiff:E3} (max |w| = {scale:G4})");
        Assert.True(maxDiff <= 2e-3 * scale, $"GPU exact write diverged from the CPU run: maxDiff = {maxDiff:E3}.");
    }

    [Fact(Timeout = 300000)]
    [Trait("Category", "GPU")]
    public async Task BuildAsync_OnTheGpuEngine_ReplaysTheRecordedStepGraphLikeTheEagerStep()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 23);

        async Task<(float[] Params, ExactWriteOptimizer<float, Tensor<float>, Tensor<float>> Opt)> Train(bool graphs)
        {
            using var model = CreateMlp(seed: 8);
            var opt = CreateExactWrite(epochs: 30);
            opt.StepGraphsEnabled = graphs;
            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(opt)
                .ConfigureGpuAcceleration(new AiDotNet.Engines.GpuAccelerationConfig
                {
                    DeviceType = AiDotNet.Engines.GpuDeviceType.CUDA,
                    UsageLevel = AiDotNet.Engines.GpuUsageLevel.AlwaysGpu,
                })
                .BuildAsync(sx, sy);
            return (model.GetParameters().ToArray(), opt);
        }

        var previous = AiDotNetEngine.Current;
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        (float[] Params, ExactWriteOptimizer<float, Tensor<float>, Tensor<float>> Opt) eager, graphed;
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            using var gpu = new RequiredGpuTestContract(_output);
            AiDotNetEngine.Current = gpu.Engine;
            eager = await Train(graphs: false);
            graphed = await Train(graphs: true);
            gpu.AssertExecuted();
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
            AiDotNetEngine.Current = previous;
        }

        _output.WriteLine($"graphs recorded = {graphed.Opt.StepGraphCount}, replays = {graphed.Opt.StepGraphReplays}");
        Assert.Equal(0, eager.Opt.StepGraphReplays);
        Assert.True(graphed.Opt.StepGraphCount > 0, "No exact-write step was recorded as a device graph.");
        Assert.True(graphed.Opt.StepGraphReplays > 0, "No recorded exact-write step graph was replayed.");
        Assert.Equal(eager.Opt.TransportCount, graphed.Opt.TransportCount);
        double maxDiff = 0, scale = 0;
        for (int i = 0; i < eager.Params.Length; i++)
        {
            Assert.True(IsFinite(graphed.Params[i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(eager.Params[i] - graphed.Params[i]));
            scale = Math.Max(scale, Math.Abs(eager.Params[i]));
        }
        _output.WriteLine($"max |eager - graphed| = {maxDiff:E3} (max |w| = {scale:G4})");
        Assert.True(maxDiff <= 1e-4 * scale, $"Replayed step graphs diverged from the eager steps: maxDiff = {maxDiff:E3}.");
    }

    [Theory]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.PriorSteps))]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.Eta))]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.TrustRegion))]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.StatSubsample))]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.FactorRefreshEvery))]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.TransportEvery))]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.Beta1))]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.Beta2))]
    [InlineData(nameof(ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>.Epsilon))]
    public void Validate_RejectsOutOfRangeSettings(string property)
    {
        var o = new ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>();
        switch (property)
        {
            case nameof(o.PriorSteps): o.PriorSteps = 0; break;
            case nameof(o.Eta): o.Eta = double.NaN; break;
            case nameof(o.TrustRegion): o.TrustRegion = -1; break;
            case nameof(o.StatSubsample): o.StatSubsample = 1.5; break;
            case nameof(o.FactorRefreshEvery): o.FactorRefreshEvery = 0; break;
            case nameof(o.Beta1): o.Beta1 = 1.0; break;
            case nameof(o.Beta2): o.Beta2 = -0.1; break;
            case nameof(o.Epsilon): o.Epsilon = 0.0; break;
            default: o.TransportEvery = -1; break;
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => o.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new ExactWriteOptimizer<float, Tensor<float>, Tensor<float>>(null, o));
    }

    // Two dense layers (the second fed by the first), stepped by hand through the tape so the test controls each step.
    private sealed class TwoLayerRun
    {
        public readonly DenseLayer<float> First;
        public readonly DenseLayer<float> Second;
        public readonly ExactWriteOptimizer<float, Tensor<float>, Tensor<float>> Optimizer;
        private readonly bool _matricesOnly;

        public TwoLayerRun(int seed, ExactWriteOptimizer<float, Tensor<float>, Tensor<float>> optimizer, bool matricesOnly = false)
        {
            _matricesOnly = matricesOnly;
            var rng = RandomHelper.CreateSeededRandom(seed);
            First = CreateSeededDense(InputDim, HiddenDim, new TanhActivation<float>(), rng);
            Second = CreateSeededDense(HiddenDim, OutputDim, new IdentityActivation<float>(), rng);
            Optimizer = optimizer;
        }

        public List<Tensor<float>> Parameters =>
            First.GetTrainableParameters().Concat(Second.GetTrainableParameters())
                .Where(p => !_matricesOnly || p.Rank == 2).ToList();

        public void Step(Tensor<float> x, Tensor<float> y)
        {
            var engine = AiDotNetEngine.Current;
            var parameters = Parameters;
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>();
            var diff = engine.TensorSubtract(Second.Forward(First.Forward(x)), y);
            var loss = engine.ReduceSum(engine.TensorMultiply(diff, diff), null, false);
            var grads = tape.ComputeGradients(loss, parameters);
            Optimizer.Step(new AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<float>(parameters, grads, loss.AsSpan()[0]));
        }

        public float[] Weights() => Parameters.SelectMany(p => p.ToArray()).ToArray();

        public void CopyWeightsFrom(TwoLayerRun other)
        {
            var mine = Parameters;
            var theirs = other.Parameters;
            for (int i = 0; i < mine.Count; i++) theirs[i].AsSpan().CopyTo(mine[i].AsWritableSpan());
        }
    }

    [Fact]
    public void Checkpoint_RestoresTheExactWriteStateAndContinuesTheSameTrajectory()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 21);
        var original = new TwoLayerRun(seed: 5, CreateExactWrite(epochs: 1, transportEvery: 2));
        for (int i = 0; i < 5; i++) original.Step(sx, sy);
        Assert.Equal(2, original.Optimizer.LastStepExactWriteCount);
        byte[] checkpoint = original.Optimizer.Serialize();

        var resumed = new TwoLayerRun(seed: 99, CreateExactWrite(epochs: 1, transportEvery: 2));
        resumed.CopyWeightsFrom(original);
        resumed.Optimizer.Deserialize(checkpoint);
        // The training loop's capture is open before the first backward after the restore, as the original's is.
        resumed.Optimizer.PrepareLayerStatistics(resumed.Parameters);

        for (int i = 0; i < 4; i++)
        {
            original.Step(sx, sy);
            resumed.Step(sx, sy);
        }

        Assert.Equal(2, resumed.Optimizer.LastStepExactWriteCount);
        var expected = original.Weights();
        var actual = resumed.Weights();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f * (1f + Math.Abs(expected[i])),
                $"weight {i}: original {expected[i]:R}, resumed {actual[i]:R}");

        // Without the layer state the resumed run restarts its statistics and leaves the original's trajectory.
        var fresh = new TwoLayerRun(seed: 99, CreateExactWrite(epochs: 1, transportEvery: 2));
        var reference = new TwoLayerRun(seed: 5, CreateExactWrite(epochs: 1, transportEvery: 2));
        for (int i = 0; i < 5; i++) reference.Step(sx, sy);
        fresh.CopyWeightsFrom(reference);
        fresh.Optimizer.PrepareLayerStatistics(fresh.Parameters);
        for (int i = 0; i < 4; i++)
        {
            reference.Step(sx, sy);
            fresh.Step(sx, sy);
        }
        Assert.True(reference.Weights().Zip(fresh.Weights(), (a, b) => Math.Abs(a - b)).Max() > 1e-4f,
            "A fresh optimizer matched the continued run, so the test cannot tell restored state from none.");
    }

    [Fact]
    public void FusedMapping_IsDeclinedRatherThanRunningTheInheritedAdamW()
    {
        var ew = CreateExactWrite(epochs: 1);
        var spec = (AiDotNet.Optimizers.Fused.IFusedOptimizerSpec)ew;
        Assert.False(spec.TryGetFusedOptimizerConfig(out _));
    }

    [Fact]
    public void GradientClipping_AppliesWhenEveryParameterTakesTheExactWrite()
    {
        var (_, _, sx, sy) = CreateDataset(seed: 31);

        float Moved(bool clip)
        {
            var options = new ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 1, BatchSize = BatchSize, UseAdaptiveLearningRate = false, UseEarlyStopping = false,
                EnableGradientClipping = clip, MaxGradientNorm = 1e-6, PriorSteps = 20, Eta = 0.3, TrustRegion = 0.05,
                StatSubsample = 1.0, FactorRefreshEvery = 2, TransportEvery = 0,
            };
            if (clip) options.GradientClippingMethod = GradientClippingMethod.ByNorm;
            // Only the weight matrices are stepped, so after warm-up the AdamW partition is empty.
            var run = new TwoLayerRun(seed: 8, new ExactWriteOptimizer<float, Tensor<float>, Tensor<float>>(null, options),
                matricesOnly: true);
            run.Step(sx, sy);
            var before = run.Weights();
            run.Step(sx, sy);
            var after = run.Weights();
            Assert.Equal(2, run.Optimizer.LastStepExactWriteCount);
            return before.Zip(after, (a, b) => Math.Abs(a - b)).Max();
        }

        float unclipped = Moved(clip: false);
        float clipped = Moved(clip: true);
        Assert.True(unclipped > 1e-4f, $"The unclipped exact write did not move the weights ({unclipped:G4}).");
        Assert.True(clipped < unclipped * 1e-2f, $"The configured clip did not reach the exact write: {clipped:G4} vs {unclipped:G4}.");
    }
}

/// <summary>
/// Stochastic variance-reduced gradient (SVRG; Johnson &amp; Zhang, 2013) through
/// <see cref="GradientBasedOptimizerOptions{T, TInput, TOutput}.VarianceReduction"/>.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class VarianceReductionTests
{
    private const int InDim = 4;
    private const int Classes = 3;
    private const int N = 48;

    // ---- Exactness: one SGD step equals w - lr * (g + g_full - g_anchor), computed by hand ----

    private static FeedForwardNeuralNetwork<double> LinearRegressor()
    {
        var layers = new List<ILayer<double>>
        {
            new InputLayer<double>(2),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        };
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 2, outputSize: 1, layers: layers);
        return new FeedForwardNeuralNetwork<double>(arch, lossFunction: new MeanSquaredErrorLoss<double>());
    }

    private static double Predict(FeedForwardNeuralNetwork<double> model, double[] x)
        => model.Predict(new Tensor<double>(new[] { 1, 2 }, new Vector<double>(x)))[0];

    // The model is linear in its parameters: pred(x) = theta . phi(x). phi_k(x) = pred(x; e_k) - pred(x; 0) for any layout.
    private static double[] Features(FeedForwardNeuralNetwork<double> model, double[] x, int count)
    {
        var saved = model.GetParameters();
        model.SetParameters(new Vector<double>(new double[count]));
        double zero = Predict(model, x);
        var phi = new double[count];
        for (int k = 0; k < count; k++)
        {
            var e = new double[count];
            e[k] = 1.0;
            model.SetParameters(new Vector<double>(e));
            phi[k] = Predict(model, x) - zero;
        }
        model.SetParameters(saved);
        return phi;
    }

    // Gradient of mean((theta . phi(x_i) - y_i)^2) over the rows.
    private static double[] MseGradient(double[] theta, double[][] phis, double[] ys)
    {
        var g = new double[theta.Length];
        for (int i = 0; i < phis.Length; i++)
        {
            double residual = phis[i].Zip(theta, (a, b) => a * b).Sum() - ys[i];
            for (int k = 0; k < g.Length; k++) g[k] += 2.0 * residual * phis[i][k] / phis.Length;
        }
        return g;
    }

    private static Tensor<double> Rows(double[][] rows)
        => new(new[] { rows.Length, rows[0].Length }, new Vector<double>(rows.SelectMany(r => r).ToArray()));

    [Fact(Timeout = 120000)]
    public async Task Sgd_step_equals_hand_computed_variance_reduced_update()
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            const double lr = 0.05;
            using var model = LinearRegressor();
            var xs = new[]
            {
                new[] { 1.0, 2.0 }, new[] { -1.0, 0.5 }, new[] { 0.3, -0.7 },
                new[] { 2.0, 1.0 }, new[] { -0.4, -1.2 },
            };
            var ys = new[] { 1.0, -0.5, 0.25, 2.0, -1.0 };
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = lr,
                    UseAdaptiveLearningRate = false,
                    EnableGradientClipping = false,
                    VarianceReduction = new VarianceReductionOptions { StartEpoch = 0, RefreshEveryEpochs = 1 },
                });
            model.SetBaseTrainOptimizer(optimizer);
            using var noClip = model.ScopeMaxGradNormOverride(0.0);

            // Refresh at the anchor over two batches (3 + 2 rows), weighted by batch size.
            Assert.True(optimizer.BeginVarianceReductionEpoch(0));
            using (var refresh = model.BeginVarianceReductionRefresh(optimizer))
            {
                refresh.Accumulate(Rows(xs.Take(3).ToArray()), Rows(ys.Take(3).Select(y => new[] { y }).ToArray()), 3);
                refresh.Accumulate(Rows(xs.Skip(3).ToArray()), Rows(ys.Skip(3).Select(y => new[] { y }).ToArray()), 2);
                refresh.Complete();
            }

            int count = model.GetParameters().Length;
            var anchor = model.GetParameters().ToArray();
            var phis = xs.Select(x => Features(model, x, count)).ToArray();
            double[] gFull = MseGradient(anchor, phis, ys);

            // Move away from the anchor, then take one step on the first two rows.
            var w = anchor.Select((a, k) => a + 0.1 * (k + 1)).ToArray();
            model.SetParameters(new Vector<double>(w));
            var batchPhis = phis.Take(2).ToArray();
            var batchYs = ys.Take(2).ToArray();
            double[] g = MseGradient(w, batchPhis, batchYs);
            double[] gAnchor = MseGradient(anchor, batchPhis, batchYs);
            var expected = w.Select((wk, k) => wk - lr * (g[k] + gFull[k] - gAnchor[k])).ToArray();

            model.Train(Rows(xs.Take(2).ToArray()), Rows(batchYs.Select(y => new[] { y }).ToArray()));

            var actual = model.GetParameters().ToArray();
            for (int k = 0; k < count; k++) Assert.Equal(expected[k], actual[k], 10);

            // The plain step differs: the correction did engage.
            var plain = w.Select((wk, k) => wk - lr * g[k]).ToArray();
            Assert.True(plain.Zip(actual, (a, b) => Math.Abs(a - b)).Max() > 1e-6);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Options_validate_ranges_and_carry_through_the_options_copy()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new VarianceReductionOptions { StartEpoch = -1 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new VarianceReductionOptions { RefreshEveryEpochs = 0 }.Validate());
        new VarianceReductionOptions().Validate();

        var source = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            VarianceReduction = new VarianceReductionOptions { StartEpoch = 250, RefreshEveryEpochs = 5 },
        };
        var copy = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>(source);
        var copied = Assert.IsType<VarianceReductionOptions>(copy.VarianceReduction);
        // The copy owns its own settings: changing it must not change the source optimizer's schedule.
        Assert.NotSame(source.VarianceReduction, copied);
        Assert.Equal(250, copied.StartEpoch);
        Assert.Equal(5, copied.RefreshEveryEpochs);
        copied.StartEpoch = 7;
        Assert.Equal(250, source.VarianceReduction.StartEpoch);
        Assert.Null(new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>().VarianceReduction);
    }

    [Fact]
    public void A_step_without_an_announced_epoch_fails_loudly()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            using var model = LinearRegressor();
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    VarianceReduction = new VarianceReductionOptions(),
                });
            model.SetBaseTrainOptimizer(optimizer);
            var x = Rows(new[] { new[] { 1.0, 2.0 } });
            var y = Rows(new[] { new[] { 1.0 } });
            Assert.Throws<NotSupportedException>(() => model.Train(x, y));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    // ---- AiModelBuilder integration: streaming and in-memory ----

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
        var values = new float[rows.Length * width];
        for (int i = 0; i < rows.Length; i++) rows[i].Data.Span.CopyTo(values.AsSpan(i * width, width));
        return new Tensor<float>(new[] { rows.Length, width }, new Vector<float>(values));
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Adam(int epochs, bool varianceReduction) =>
        new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.02,
            MaxIterations = epochs,
            BatchSize = 8,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            UseTrainingLossAsFitness = true,
            VarianceReduction = varianceReduction
                ? new VarianceReductionOptions { StartEpoch = 2, RefreshEveryEpochs = 1 }
                : null,
        });

    private static float[] InitialParameters()
    {
        using var reference = Classifier();
        var p = reference.GetParameters().ToArray();
        Assert.True(p.Length > 0);
        return p;
    }

    private static async Task<float[]> TrainStreaming(float[] initial, int epochs, bool varianceReduction)
    {
        var (xs, ys) = Samples(seed: 3);
        using var model = Classifier();
        model.SetParameters(new Vector<float>(initial));
        var optimizer = Adam(epochs, varianceReduction);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(N, (i, _) => Task.FromResult((xs[i], ys[i])), 8),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 7 })
            .BuildAsync();
        Assert.Equal(varianceReduction && epochs > 2, optimizer.HasVarianceReductionAnchor);
        return model.GetParameters().ToArray();
    }

    private static async Task<float[]> TrainInMemory(float[] initial, int epochs, bool varianceReduction)
    {
        var (xs, ys) = Samples(seed: 3);
        using var model = Classifier();
        model.SetParameters(new Vector<float>(initial));
        var optimizer = Adam(epochs, varianceReduction);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .BuildAsync(Stack(xs), Stack(ys));
        Assert.Equal(varianceReduction && epochs > 2, optimizer.HasVarianceReductionAnchor);
        Assert.NotNull(result.Model);
        // The optimizer trains its working network in place through the last epoch (the result carries the best epoch).
        var trained = optimizer.Model ?? throw new InvalidOperationException("The optimizer has no model.");
        return trained.GetParameters().ToArray();
    }

    private static void AssertEngagesAfterStartEpochOnly(float[] beforeOff, float[] beforeOn, float[] afterOff, float[] afterOn)
    {
        Assert.Equal(beforeOff, beforeOn);
        Assert.True(beforeOff.Zip(afterOff, (a, b) => Math.Abs(a - b)).Max() > 1e-6f,
            "The later epochs did not train (the run stopped at the start epoch).");
        Assert.All(afterOn, v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
        Assert.True(afterOff.Zip(afterOn, (a, b) => Math.Abs(a - b)).Max() > 1e-6f,
            "Variance reduction did not change training after its start epoch.");
    }

    private static async Task AssertStreaming()
    {
        var initial = InitialParameters();
        AssertEngagesAfterStartEpochOnly(
            await TrainStreaming(initial, epochs: 2, varianceReduction: false),
            await TrainStreaming(initial, epochs: 2, varianceReduction: true),
            await TrainStreaming(initial, epochs: 4, varianceReduction: false),
            await TrainStreaming(initial, epochs: 4, varianceReduction: true));
    }

    [Fact(Timeout = 300000)]
    public async Task Streaming_builder_engages_variance_reduction_from_its_start_epoch()
    {
        await Task.Yield();
        await AssertStreaming();
    }

    [Fact(Timeout = 300000)]
    public async Task InMemory_builder_engages_variance_reduction_from_its_start_epoch()
    {
        await Task.Yield();
        var initial = InitialParameters();
        AssertEngagesAfterStartEpochOnly(
            await TrainInMemory(initial, epochs: 2, varianceReduction: false),
            await TrainInMemory(initial, epochs: 2, varianceReduction: true),
            await TrainInMemory(initial, epochs: 4, varianceReduction: false),
            await TrainInMemory(initial, epochs: 4, varianceReduction: true));
    }

    [SkippableFact(Timeout = 600000)]
    [Trait("Category", "GPU")]
    public async Task Gpu_streaming_builder_engages_variance_reduction_from_its_start_epoch()
    {
        await Task.Yield();
        DirectGpuTensorEngine? gpu = null;
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        var previous = AiDotNetEngine.Current;
        try
        {
            // The test assembly sets the AIDOTNET_DISABLE_GPU opt-out at load; lift it for this run.
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
            try
            {
                var candidate = new DirectGpuTensorEngine();
                if (candidate.SupportsGpu && candidate.IsGpuAvailable) gpu = candidate;
                else candidate.Dispose();
            }
            catch
            {
                // no GPU backend on this host
            }

            Skip.If(gpu is null, "No GPU engine available on this host.");
            AiDotNetEngine.Current = gpu ?? throw new InvalidOperationException("unreachable: skipped above");
            await AssertStreaming();
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
            gpu?.Dispose();
        }
    }
}
