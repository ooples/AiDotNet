using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// An accumulated step runs each micro-batch's forward and backward on a compiled plan when compilation is on, and
/// trains like the eager tape path within float tolerance.
/// </summary>
public class CompiledGradientAccumulationTests
{
    private readonly ITestOutputHelper _output;

    public CompiledGradientAccumulationTests(ITestOutputHelper output) => _output = output;

    private sealed class EagerNetwork<TNum> : FeedForwardNeuralNetwork<TNum>
    {
        public EagerNetwork(NeuralNetworkArchitecture<TNum> architecture, IGradientBasedOptimizer<TNum, Tensor<TNum>, Tensor<TNum>> optimizer)
            : base(architecture, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<TNum>(), options: new FeedForwardNeuralNetworkOptions { Seed = 17 })
        {
        }

        protected override bool SupportsFusedCompiledTraining => false;
    }

    private static FeedForwardNeuralNetwork<TNum> Model<TNum>(bool compile, bool dropout = false)
    {
        var optimizer = new AdamOptimizer<TNum, Tensor<TNum>, Tensor<TNum>>(null, new AdamOptimizerOptions<TNum, Tensor<TNum>, Tensor<TNum>>
        {
            InitialLearningRate = 0.01,
            MaxIterations = 1000,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            EnableGradientClipping = false,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<TNum, Tensor<TNum>, Tensor<TNum>>(),
        });
        var layers = new List<ILayer<TNum>>
        {
            new InputLayer<TNum>(4),
            new DenseLayer<TNum>(8, activationFunction: new ReLUActivation<TNum>()),
            new DenseLayer<TNum>(1, activationFunction: new IdentityActivation<TNum>()),
        };
        if (dropout) layers.Insert(2, new DropoutLayer<TNum>(0.3));
        var arch = new NeuralNetworkArchitecture<TNum>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 1, layers: layers);
        return compile
            ? new FeedForwardNeuralNetwork<TNum>(arch, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<TNum>(),
                options: new FeedForwardNeuralNetworkOptions { Seed = 17 })
            : new EagerNetwork<TNum>(arch, optimizer);
    }

    private static List<(Tensor<TNum> Input, Tensor<TNum> Target)> Group<TNum>(int step, int[] rows)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<TNum>();
        var rng = new Random(1000 + step);
        var group = new List<(Tensor<TNum> Input, Tensor<TNum> Target)>();
        foreach (int r in rows)
        {
            var x = new Tensor<TNum>(new[] { r, 4 });
            var y = new Tensor<TNum>(new[] { r, 1 });
            for (int i = 0; i < r; i++)
            {
                double sum = 0;
                for (int j = 0; j < 4; j++)
                {
                    double v = rng.NextDouble() * 2 - 1;
                    x[i, j] = ops.FromDouble(v);
                    sum += (j + 1) * v;
                }
                y[i, 0] = ops.FromDouble(Math.Sin(sum));
            }
            group.Add((x, y));
        }
        return group;
    }

    private static (Vector<TNum> Weights, long Compiled, string? Route, string? Miss) Train<TNum>(bool compile, int[][] schedule,
        bool dropout = false)
    {
        var (weights, compiled, route, miss, _) = TrainWith<TNum>(compile, schedule, mixedPrecision: null, dropout);
        return (weights, compiled, route, miss);
    }

    // The eager arm opts out of compiled training on the model, not through the thread's TensorCodecOptions.
    private static (Vector<TNum> Weights, long Compiled, string? Route, string? Miss, double? LossScale) TrainWith<TNum>(
        bool compile, int[][] schedule, AiDotNet.MixedPrecision.MixedPrecisionConfig? mixedPrecision, bool dropout = false)
    {
        var model = Model<TNum>(compile, dropout);
        if (mixedPrecision is not null) model.EnableMixedPrecision(mixedPrecision);
        for (int s = 0; s < schedule.Length; s++) model.TrainWithTapeAccumulated(Group<TNum>(s, schedule[s]));
        return (model.GetParameters(), model.CompiledAccumulationMicroBatches, model.LastTrainingRoute,
            model.LastCompiledAccumulationMiss, model.ActiveMixedPrecisionContext?.LossScaler.Scale);
    }

    private void AssertParity<TNum>(int[][] schedule, int expectedCompiledMicroBatches, bool dropout = false)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<TNum>();
        var (eager, eagerCount, _, _) = Train<TNum>(compile: false, schedule, dropout);
        var (compiled, compiledCount, route, miss) = Train<TNum>(compile: true, schedule, dropout);
        double maxRel = 0;
        for (int i = 0; i < eager.Length; i++)
        {
            double a = ops.ToDouble(eager[i]), b = ops.ToDouble(compiled[i]);
            maxRel = Math.Max(maxRel, Math.Abs(a - b) / Math.Max(1e-3, Math.Abs(a)));
        }
        _output.WriteLine($"{typeof(TNum).Name}: route '{route}', miss '{miss}', compiled micro-batches {compiledCount}, max rel |d| {maxRel:E3}");
        Assert.Equal(0, eagerCount);
        Assert.Equal(expectedCompiledMicroBatches, compiledCount);
        Assert.Equal("compiled accumulation (per-micro-batch plan)", route);
        Assert.True(maxRel <= 1e-5, $"compiled accumulation drifts from eager: max rel |d| {maxRel:E3}");
    }

    [Fact]
    public void CompiledAccumulation_FourMicroBatches_MatchesEager_AndTheCounterFires()
        => AssertParity<float>(Repeat(new[] { 3, 3, 3, 3 }, 5), 20);

    [Fact]
    public void CompiledAccumulation_PartialLastMicroBatch_MatchesEager()
        => AssertParity<float>(Repeat(new[] { 3, 3, 3, 2 }, 5), 20);

    [Fact]
    public void CompiledAccumulation_MicroBatchCountChangesFromTwoToFour_MatchesEager()
        => AssertParity<float>(new[] { new[] { 3, 3 }, new[] { 3, 3 }, new[] { 3, 3, 3, 3 }, new[] { 3, 3, 3, 3 } }, 12);

    // Each micro-batch draws its own dropout mask, as the eager tape does: the plan's traced mask is refilled from the
    // layer's advancing counter before every later replay instead of being reused for every micro-batch.
    [Fact]
    public void CompiledAccumulation_WithDropout_DrawsAMaskPerMicroBatchLikeEager()
        => AssertParity<float>(Repeat(new[] { 3, 3, 3, 3 }, 5), 20, dropout: true);

    [Fact]
    public void CompiledAccumulation_Double_MatchesEager()
        => AssertParity<double>(Repeat(new[] { 3, 3, 3, 3 }, 3), 12);

    [Theory]
    [InlineData(DistributedStrategy.DDP, true)]
    [InlineData(DistributedStrategy.DDP, false)]
    [InlineData(DistributedStrategy.ZeRO2, true)]
    public async Task DistributedAccumulation_UnevenAndIdleRanks_MatchOneEagerUpdatePerGroup(
        DistributedStrategy strategy, bool compileSecondRank)
    {
        static List<(Tensor<float> Input, Tensor<float> Target)> LocalGroup(int step, int rank)
            => Group<float>(2 * step + rank, rank == 0 ? new[] { 2, 1 }
                : step == 1 ? Array.Empty<int>() : new[] { 3, 2 });

        var reference = Model<float>(compile: false);
        var initial = reference.GetParameters();
        var expectedWeights = new List<Vector<float>>();
        var expectedLosses = new List<float>();
        for (int step = 0; step < 3; step++)
        {
            reference.TrainWithTapeAccumulated(LocalGroup(step, 0).Concat(LocalGroup(step, 1)).ToList());
            expectedWeights.Add(reference.GetParameters());
            expectedLosses.Add(reference.GetLastLoss());
        }

        string session = Guid.NewGuid().ToString("N");
        await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
        {
            var backend = new InMemoryCommunicationBackend<float>(rank, 2, session);
            backend.Initialize();
            try
            {
                using var coordinator = new DistributedTapeCoordinator<float>(backend, strategy);
                bool compile = rank == 0 || compileSecondRank;
                var model = Model<float>(compile);
                model.SetParameters(initial.Clone());
                model.DistributedCoordinator = coordinator;
                var weights = new List<Vector<float>>();
                var losses = new List<float>();
                for (int step = 0; step < expectedWeights.Count; step++)
                {
                    model.TrainWithTapeAccumulated(LocalGroup(step, rank));
                    weights.Add(model.GetParameters());
                    losses.Add(model.GetLastLoss());
                }

                Assert.Equal(compile ? (rank == 0 ? 6L : 4L) : 0L, model.CompiledAccumulationMicroBatches);
                for (int step = 0; step < weights.Count; step++)
                {
                    Assert.InRange(Math.Abs(losses[step] - expectedLosses[step]), 0f, 1e-5f);
                    Assert.InRange(MaxRel(expectedWeights[step], weights[step]), 0.0, 1e-4);
                }
            }
            finally
            {
                backend.Shutdown();
            }
        })));
    }

    private static AiDotNet.MixedPrecision.MixedPrecisionConfig MixedPrecisionConfig(MixedPrecisionType type, double initialScale)
        => new() { PrecisionType = type, InitialLossScale = initialScale, EnableDynamicScaling = true };

    // Runs the compiled and the eager arm on the GPU engine; the bool is false when no GPU is available.
    private bool OnGpu(Action body)
    {
        using var gpu = new DirectGpuTensorEngine();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        if (!gpu.IsGpuAvailable) return false;
        // Scoped to this test's execution context: a process-wide swap would put every test running in parallel
        // on the GPU engine for its duration (a dropout mask redrawn there differs from the host engine's).
        using (AiDotNetEngine.UseInCurrentContext(gpu))
            body();
        return true;
    }

    private static double MaxRel(Vector<float> a, Vector<float> b)
    {
        double maxRel = 0;
        for (int i = 0; i < a.Length; i++)
            maxRel = Math.Max(maxRel, Math.Abs(a[i] - b[i]) / Math.Max(1e-3, Math.Abs(a[i])));
        return maxRel;
    }

    [SkippableFact]
    public void CompiledAccumulation_OnTheGpuEngine_MatchesEager()
    {
        bool ran = OnGpu(() => AssertParity<float>(Repeat(new[] { 3, 3, 3, 2 }, 5), 20));
        Skip.If(!ran, "No DirectGpuTensorEngine available.");
    }

    [SkippableTheory]
    [InlineData(MixedPrecisionType.FP16)]
    [InlineData(MixedPrecisionType.BF16)]
    public void CompiledAccumulation_MixedPrecision_MatchesEagerMixedPrecision_AndScalesLikeIt(MixedPrecisionType type)
    {
        var schedule = Repeat(new[] { 3, 3, 3, 2 }, 5);
        bool ran = OnGpu(() =>
        {
            var eager = TrainWith<float>(compile: false, schedule, MixedPrecisionConfig(type, 65536.0));
            var compiled = TrainWith<float>(compile: true, schedule, MixedPrecisionConfig(type, 65536.0));
            double maxRel = MaxRel(eager.Weights, compiled.Weights);
            _output.WriteLine($"{type}: route '{compiled.Route}', miss '{compiled.Miss}', compiled micro-batches {compiled.Compiled}, " +
                              $"loss scale eager {eager.LossScale} compiled {compiled.LossScale}, max rel |d| {maxRel:E3}");
            Assert.Equal(0, eager.Compiled);
            Assert.Equal(20, compiled.Compiled);
            Assert.Equal("compiled accumulation (per-micro-batch plan)", compiled.Route);
            Assert.Equal(eager.LossScale, compiled.LossScale);
            Assert.True(maxRel <= 1e-4, $"compiled mixed-precision accumulation drifts from eager: max rel |d| {maxRel:E3}");
        });
        Skip.If(!ran, "No DirectGpuTensorEngine available.");
    }

    [SkippableFact]
    public void CompiledAccumulation_MixedPrecisionOverflow_SkipsTheUpdateAndBacksOffLikeEager()
    {
        // A loss scale near float's maximum overflows the scaled gradient: both arms must skip every update and back off.
        var schedule = Repeat(new[] { 3, 3, 3, 3 }, 2);
        bool ran = OnGpu(() =>
        {
            var initial = Model<float>(compile: true).GetParameters();
            var eager = TrainWith<float>(compile: false, schedule, MixedPrecisionConfig(MixedPrecisionType.FP16, 3e38));
            var compiled = TrainWith<float>(compile: true, schedule, MixedPrecisionConfig(MixedPrecisionType.FP16, 3e38));
            _output.WriteLine($"overflow: compiled micro-batches {compiled.Compiled}, loss scale eager {eager.LossScale} compiled {compiled.LossScale}, " +
                              $"max rel |d| vs initial eager {MaxRel(initial, eager.Weights):E3} compiled {MaxRel(initial, compiled.Weights):E3}");
            Assert.Equal(8, compiled.Compiled);
            Assert.Equal(eager.LossScale, compiled.LossScale);
            Assert.True(compiled.LossScale < 3e38, "the loss scaler did not back off after the overflow");
            Assert.Equal(0.0, MaxRel(initial, eager.Weights));
            Assert.Equal(0.0, MaxRel(initial, compiled.Weights));
        });
        Skip.If(!ran, "No DirectGpuTensorEngine available.");
    }

    [Fact]
    public void CompiledAccumulation_Bf16OnTheCpuEngine_MatchesEagerBf16_AndScalesLikeIt()
    {
        // The CPU engine's matmul autocast multiplies in BF16, so a BF16 accumulation compiles there as on a GPU.
        var schedule = Repeat(new[] { 3, 3, 3, 2 }, 5);
        using var cpu = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        var eager = TrainWith<float>(compile: false, schedule, MixedPrecisionConfig(MixedPrecisionType.BF16, 65536.0));
        var compiled = TrainWith<float>(compile: true, schedule, MixedPrecisionConfig(MixedPrecisionType.BF16, 65536.0));
        double maxRel = MaxRel(eager.Weights, compiled.Weights);
        _output.WriteLine($"CPU BF16: route '{compiled.Route}', miss '{compiled.Miss}', compiled micro-batches {compiled.Compiled}, " +
                          $"loss scale eager {eager.LossScale} compiled {compiled.LossScale}, max rel |d| {maxRel:E3}");
        Assert.Equal(0, eager.Compiled);
        Assert.Equal(20, compiled.Compiled);
        Assert.Equal("compiled accumulation (per-micro-batch plan)", compiled.Route);
        Assert.Equal(eager.LossScale, compiled.LossScale);
        Assert.True(maxRel <= 1e-4, $"compiled BF16 accumulation drifts from eager BF16: max rel |d| {maxRel:E3}");
    }

    [Fact]
    public void CompiledAccumulation_MixedPrecisionOnAHostEngine_RunsEagerWithAReason()
    {
        var (_, compiled, _, miss, _) = TrainWith<float>(compile: true, Repeat(new[] { 3, 3 }, 2),
            MixedPrecisionConfig(MixedPrecisionType.FP16, 65536.0));
        Assert.Equal(0, compiled);
        Assert.Contains("matmul autocast", miss);
    }

    /// <summary>
    /// A fresh sparse loss learns its class count only on its first forward, so the preflight cannot check any label;
    /// a later micro-batch replaying the first one's plan must still refuse an out-of-range class index instead of
    /// turning it into an all-zero one-hot row that contributes no loss.
    /// </summary>
    [Fact]
    public void CompiledAccumulation_RefusesAnOutOfRangeLabelInALaterMicroBatch_OfAFreshSparseLoss()
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(4),
            new DenseLayer<float>(2, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 4, outputSize: 2, layers: layers);
        var model = new FeedForwardNeuralNetwork<float>(arch,
            lossFunction: new SparseCategoricalCrossEntropyLoss<float>(),
            options: new FeedForwardNeuralNetworkOptions { Seed = 17 });
        var before = model.GetParameters().ToArray();

        (Tensor<float>, Tensor<float>) Batch(float label)
        {
            var x = new Tensor<float>(new[] { 1, 4 }, new Vector<float>(new[] { 0.1f, -0.2f, 0.3f, 0.4f }));
            return (x, new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { label })));
        }

        Assert.ThrowsAny<ArgumentException>(() => model.TrainWithTapeAccumulated(new List<(Tensor<float>, Tensor<float>)>
        {
            Batch(0f),
            Batch(2f),
        }));
        _output.WriteLine($"route '{model.LastTrainingRoute}', miss '{model.LastCompiledAccumulationMiss}'");
        Assert.Equal(before, model.GetParameters().ToArray());
    }

    private static int[][] Repeat(int[] rows, int steps)
    {
        var s = new int[steps][];
        for (int i = 0; i < steps; i++) s[i] = rows;
        return s;
    }
    /// <summary>
    /// A single-batch step records which route ran it: the fused compiled plan when it engaged, the eager tape when it
    /// declined. Both used to read "fused attempt", so an audit could not tell a compiled run from an eager one.
    /// </summary>
    [Fact]
    public void SingleBatchStep_RecordsWhetherTheCompiledPlanOrTheEagerTapeRanIt()
    {
        string? Route(bool compile)
        {
            var model = Model<float>(compile);
            var (x, y) = Group<float>(0, new[] { 8 })[0];
            for (int step = 0; step < 3; step++) model.Train(x, y);
            _output.WriteLine($"compile={compile}: route '{model.LastTrainingRoute}', gate '{model.LastFusedGateMissReason}', session '{model.FusedSession.LastMissReason}'");
            return model.LastTrainingRoute;
        }

        Assert.Equal("compiled fused plan", Route(compile: true));
        Assert.Equal("eager tape", Route(compile: false));
    }
}
