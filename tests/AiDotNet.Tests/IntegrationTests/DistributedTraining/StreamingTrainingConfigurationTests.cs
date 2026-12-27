using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.LossFunctions;
using AiDotNet.MixedPrecision;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// Issue #2554: the streaming supervised path must act on the training configuration it is given. Each test here
/// fails if the configuration it names were dropped: a one-rank distributed backend against no backend, mixed
/// precision observed inside the forward pass, a backend supplied only through the sharding configuration,
/// regularization, the options that need the whole training set at once, and (in the second half of this class)
/// the options the streaming path applies: LoRA, knowledge distillation and the post-training stages.
/// </summary>
[Collection("SequentialDistributedStreamingEnablers")]
public sealed partial class StreamingTrainingConfigurationTests
{
    private const int InDim = 8;
    private const int HiddenDim = 16;
    private const int OutDim = 4;

    /// <summary>
    /// A dense layer that records, on every training forward pass, whether each of its weights is a value FP16 can
    /// hold exactly (true only while mixed precision has a low-precision working copy in place), and whether its
    /// product multiplied BF16-rounded operands (true only inside a BF16 matmul autocast scope).
    /// </summary>
    private sealed class PrecisionProbeDenseLayer : DenseLayer<float>
    {
        public PrecisionProbeDenseLayer(int outputSize)
            : base(outputSize: outputSize, activationFunction: new ReLUActivation<float>())
        {
        }

        public bool Recording { get; set; }

        public int ForwardCalls { get; private set; }

        public int ForwardCallsWithEveryWeightInHalfPrecision { get; private set; }

        public int ForwardCallsWithEveryWeightInBFloat16 { get; private set; }

        public int ForwardCallsWithBFloat16Products { get; private set; }

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            if (Recording)
            {
                var output = ForwardRecorded(input);
                if (IsBFloat16Product(input, GetWeights(), GetBiases(), output))
                {
                    ForwardCallsWithBFloat16Products++;
                }

                return output;
            }

            return base.ForwardTraced(input);
        }

        private Tensor<float> ForwardRecorded(Tensor<float> input)
        {
            if (Recording)
            {
                ForwardCalls++;
                if (GetTrainableParameters().All(IsHeldExactlyByHalf))
                {
                    ForwardCallsWithEveryWeightInHalfPrecision++;
                }

                if (GetTrainableParameters().All(IsHeldExactlyByBFloat16))
                {
                    ForwardCallsWithEveryWeightInBFloat16++;
                }
            }

            return base.ForwardTraced(input);
        }
    }

    private static float RoundToBFloat16(float value)
    {
        uint bits = BitConverter.ToUInt32(BitConverter.GetBytes(value), 0);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.ToSingle(BitConverter.GetBytes(bits & 0xFFFF0000u), 0);
    }

    /// <summary>
    /// Whether <paramref name="output"/> is ReLU(x W + b) with x and W rounded to BF16 and the sum in FP32 (to FP32
    /// accumulation order), and not the product of the unrounded operands.
    /// </summary>
    private static bool IsBFloat16Product(Tensor<float> input, Tensor<float> weights, Tensor<float> biases, Tensor<float> output)
    {
        float[] x = input.ToArray(), w = weights.ToArray(), b = biases.ToArray(), y = output.ToArray();
        int inDim = weights.Shape[0], outDim = weights.Shape[1], rows = x.Length / inDim;
        double toBf16 = 0, fp32ToBf16 = 0, scale = 0;
        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < outDim; j++)
            {
                double rounded = b[j], exact = b[j];
                for (int k = 0; k < inDim; k++)
                {
                    rounded += (double)RoundToBFloat16(x[r * inDim + k]) * RoundToBFloat16(w[k * outDim + j]);
                    exact += (double)x[r * inDim + k] * w[k * outDim + j];
                }

                rounded = Math.Max(0.0, rounded);
                exact = Math.Max(0.0, exact);
                scale = Math.Max(scale, Math.Abs(rounded));
                toBf16 = Math.Max(toBf16, Math.Abs(y[r * outDim + j] - rounded));
                fp32ToBf16 = Math.Max(fp32ToBf16, Math.Abs(exact - rounded));
            }
        }

        return toBf16 <= 1e-5 * (1.0 + scale) && fp32ToBf16 > 100 * toBf16;
    }

    private static bool IsHeldExactlyByHalf(Tensor<float> tensor)
    {
        ReadOnlySpan<float> values = tensor.Data.Span;
        for (int i = 0; i < values.Length; i++)
        {
            if (!IsHalfValue(values[i]))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>BF16 is the top 16 bits of the FP32 pattern, so a BF16 value has the low 16 bits clear.</summary>
    private static bool IsHeldExactlyByBFloat16(Tensor<float> tensor)
    {
        ReadOnlySpan<float> values = tensor.Data.Span;
        for (int i = 0; i < values.Length; i++)
        {
            if ((BitConverter.ToInt32(BitConverter.GetBytes(values[i]), 0) & 0xFFFF) != 0)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Whether an FP32 value is one FP16 can hold exactly, worked out from the bit layout so the check does not
    /// lean on the conversion the library itself uses: a normal FP16 value has an exponent in [-14, 15] and only
    /// the top 10 of FP32's 23 mantissa bits set, and a subnormal one is a whole multiple of 2^-24.
    /// </summary>
    private static bool IsHalfValue(float value)
    {
        if (value == 0f || float.IsNaN(value) || float.IsInfinity(value))
        {
            return true;
        }

        double magnitude = Math.Abs((double)value);
        if (magnitude > 65504.0)
        {
            return false;
        }

        if (magnitude >= 6.103515625e-5)
        {
            int bits = BitConverter.ToInt32(BitConverter.GetBytes(value), 0);
            return (bits & 0x1FFF) == 0;
        }

        double steps = magnitude * 16777216.0;
        return steps == Math.Floor(steps);
    }

    private static (Tensor<float>[] Inputs, Tensor<float>[] Targets) CreateDataset(int sampleCount, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var inputs = new Tensor<float>[sampleCount];
        var targets = new Tensor<float>[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            var x = new float[InDim];
            for (int d = 0; d < InDim; d++)
            {
                x[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }

            var y = new float[OutDim];
            for (int o = 0; o < OutDim; o++)
            {
                float acc = 0.1f * (o + 1);
                for (int d = 0; d < InDim; d++)
                {
                    acc += (((d + o) % 2 == 0) ? 0.65f : -0.45f) * x[d];
                }

                y[o] = acc;
            }

            inputs[i] = new Tensor<float>(new[] { InDim }, new Vector<float>(x));
            targets[i] = new Tensor<float>(new[] { OutDim }, new Vector<float>(y));
        }

        return (inputs, targets);
    }

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> CreateLoader(
        Tensor<float>[] inputs,
        Tensor<float>[] targets,
        int batchSize)
    {
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: inputs.Length,
            sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
            batchSize: batchSize,
            prefetchCount: 1,
            numWorkers: 1);
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> CreateAdam(bool clip = true)
    {
        return new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                MaxIterations = 50,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                Tolerance = 0.0,
                EnableGradientClipping = clip,
                MaxGradientNorm = 0.5,
                FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
            });
    }

    private static FeedForwardNeuralNetwork<float> CreateMlp(
        IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> optimizer,
        ILayer<float>? hiddenLayer = null,
        ILossFunction<float>? lossFunction = null,
        bool eagerAccumulation = false,
        int? randomSeed = null)
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            hiddenLayer ?? new DenseLayer<float>(outputSize: HiddenDim, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: OutDim, activationFunction: new IdentityActivation<float>()),
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: InDim,
            outputSize: OutDim,
            layers: layers);
        if (randomSeed is int seed)
        {
            architecture.RandomSeed = seed;
        }

        var network = eagerAccumulation
            ? new EagerFeedForwardNetwork(architecture, optimizer, lossFunction ?? new MeanSquaredErrorLoss<float>())
            : new FeedForwardNeuralNetwork<float>(
                architecture,
                optimizer: optimizer,
                lossFunction: lossFunction ?? new MeanSquaredErrorLoss<float>());
        _ = network.Predict(new Tensor<float>(new[] { 1, InDim }));
        return network;
    }

    /// <summary>An MLP that trains on the eager tape only (no compiled plan), for comparisons against eager paths.</summary>
    private sealed class EagerFeedForwardNetwork : FeedForwardNeuralNetwork<float>
    {
        public EagerFeedForwardNetwork(
            NeuralNetworkArchitecture<float> architecture,
            IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> optimizer,
            ILossFunction<float> lossFunction)
            : base(architecture, optimizer: optimizer, lossFunction: lossFunction)
        {
        }

        protected override bool SupportsFusedCompiledTraining => false;
    }

    /// <summary>Initial weights that FP16 cannot hold exactly, so a low-precision copy is distinguishable.</summary>
    private static Vector<float> CreateInitialWeights(int length, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var values = new float[length];
        for (int i = 0; i < length; i++)
        {
            values[i] = (float)(rng.NextDouble() * 0.8 - 0.4) + 1.0e-6f;
        }

        return new Vector<float>(values);
    }

    private static double MaxAbsDiff(Vector<float> a, Vector<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            Assert.False(float.IsNaN(a[i]) || float.IsInfinity(a[i]), $"Non-finite value at index {i}: {a[i]}");
            Assert.False(float.IsNaN(b[i]) || float.IsInfinity(b[i]), $"Non-finite value at index {i}: {b[i]}");
            max = Math.Max(max, Math.Abs((double)a[i] - b[i]));
        }

        return max;
    }

    private static double Norm(Vector<float> v)
    {
        double sum = 0.0;
        for (int i = 0; i < v.Length; i++)
        {
            sum += (double)v[i] * v[i];
        }

        return Math.Sqrt(sum);
    }

    private static GpuAccelerationConfig CpuOnlyConfig() => new GpuAccelerationConfig
    {
        DeviceType = GpuDeviceType.CPU,
        UsageLevel = GpuUsageLevel.AlwaysCpu,
    };

    private static StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> StepOptions(long maxSteps, int seed = 17) =>
        new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
        {
            Seed = seed,
            MaxSteps = maxSteps,
        };

    private static void Shutdown(IEnumerable<ICommunicationBackend<float>> backends)
    {
        foreach (var backend in backends)
        {
            if (backend.IsInitialized)
            {
                backend.Shutdown();
            }
        }
    }

    [Theory(Timeout = 90000)]
    [InlineData(DistributedStrategy.DDP, 1, false)]
    [InlineData(DistributedStrategy.ZeRO1, 1, false)]
    [InlineData(DistributedStrategy.ZeRO2, 1, false)]
    [InlineData(DistributedStrategy.FSDP, 1, false)]
    [InlineData(DistributedStrategy.DDP, 2, false)]
    [InlineData(DistributedStrategy.DDP, 1, true)]
    public async Task NeuralNetwork_OneRankBackend_TrainsExactlyLikeNoBackend(
        DistributedStrategy strategy, int accumulationSteps, bool mixedPrecision)
    {
        var (inputs, targets) = CreateDataset(sampleCount: 20, seed: 301);
        const long steps = 7;

        async Task<Vector<float>> TrainAsync(ICommunicationBackend<float>? backend)
        {
            var optimizer = CreateAdam();
            var model = CreateMlp(optimizer);
            model.SetParameters(CreateInitialWeights(model.GetParameters().Length, seed: 302));
            var options = StepOptions(steps);
            options.GradientAccumulationSteps = accumulationSteps;

            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 6), options)
                .ConfigureGpuAcceleration(CpuOnlyConfig());
            if (mixedPrecision)
            {
                builder = builder.ConfigureMixedPrecision(new MixedPrecisionConfig { PrecisionType = MixedPrecisionType.FP16 });
            }

            if (backend is not null)
            {
                builder = builder.ConfigureDistributedTraining(backend, strategy);
            }

            await builder.BuildAsync();
            return model.GetParameters();
        }

        Vector<float> expected = await TrainAsync(backend: null);

        // Equality below would also hold if neither run had trained.
        Vector<float> initial = CreateInitialWeights(expected.Length, seed: 302);
        double moved = MaxAbsDiff(initial, expected);
        Assert.True(moved > 1e-3, $"The run without a backend barely trained (largest weight change {moved:R}).");

        var oneRank = new InMemoryCommunicationBackend<float>(rank: 0, worldSize: 1, "one_rank_" + Guid.NewGuid().ToString("N"));
        Vector<float> actual;
        try
        {
            actual = await TrainAsync(oneRank);
        }
        finally
        {
            Shutdown(new[] { oneRank });
        }

        double diff = MaxAbsDiff(expected, actual);
        Assert.True(diff == 0.0, $"A one-rank {strategy} backend changed the training result by {diff:R}.");
    }

    [Fact(Timeout = 90000)]
    public async Task DistributedTraining_BackendGivenOnlyThroughTheShardingConfiguration_SynchronizesTheRanks()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 24, seed: 311);
        const long steps = 6;

        var referenceOptimizer = CreateAdam();
        var reference = CreateMlp(referenceOptimizer);
        Vector<float> initial = CreateInitialWeights(reference.GetParameters().Length, seed: 312);
        reference.SetParameters(initial.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(reference)
            .ConfigureOptimizer(referenceOptimizer)
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 8), StepOptions(steps))
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .BuildAsync();

        string session = "cfg_only_" + Guid.NewGuid().ToString("N");
        var backends = new ICommunicationBackend<float>[]
        {
            new InMemoryCommunicationBackend<float>(0, 2, session),
            new InMemoryCommunicationBackend<float>(1, 2, session),
        };
        try
        {
            var models = new FeedForwardNeuralNetwork<float>[2];
            await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var optimizer = CreateAdam();
                var model = CreateMlp(optimizer);
                model.SetParameters(initial.Clone());
                models[rank] = model;

                var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(optimizer)
                    .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(steps))
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(
                        backend: null,
                        strategy: DistributedStrategy.DDP,
                        configuration: new ShardingConfiguration<float>(backends[rank]))
                    .BuildAsync();
                var returned = Assert.IsType<DDPModel<float, Tensor<float>, Tensor<float>>>(result.OptimizationResult!.BestSolution);
                var snapshot = returned.GetParameters();
                Assert.Equal(model.GetParameters().ToArray(), snapshot.ToArray());
                snapshot[0] += 1;
                Assert.Equal(model.GetParameters().ToArray(), returned.GetParameters().ToArray());
            })));

            // Each rank reads half of every global batch. Ranks that ignored the configuration would each train on
            // their own batches of 4 and match neither each other's data nor the batch-of-8 reference.
            Assert.True(MaxAbsDiff(models[0].GetParameters(), models[1].GetParameters()) == 0.0, "The ranks diverged.");
            double diff = MaxAbsDiff(reference.GetParameters(), models[0].GetParameters());
            Assert.True(diff < 1e-5, $"Two ranks differ from one process at the same global batch by {diff:R}.");
        }
        finally
        {
            Shutdown(backends);
        }
    }

    [Theory(Timeout = 90000)]
    [InlineData(MixedPrecisionType.FP16)]
    [InlineData(MixedPrecisionType.BF16)]
    public async Task MixedPrecision_OnStreaming_RunsTheForwardInLowPrecisionAndKeepsFullPrecisionMasters(
        MixedPrecisionType precision)
    {
        var (inputs, targets) = CreateDataset(sampleCount: 24, seed: 321);
        const long steps = 6;
        const double initialScale = 512.0;
        Vector<float>? startingWeights = null;

        async Task<(FeedForwardNeuralNetwork<float> Model, PrecisionProbeDenseLayer Probe, AiModelResult<float, Tensor<float>, Tensor<float>> Result)>
            TrainAsync(bool mixedPrecision)
        {
            // Plain SGD: its step is proportional to the gradient, so a loss scale that was never divided back
            // out would move the weights hundreds of times too far. Adam's step would hide that.
            var optimizer = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(
                null,
                new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = 0.05,
                    MaxIterations = 50,
                    UseAdaptiveLearningRate = false,
                    UseEarlyStopping = false,
                    Tolerance = 0.0,
                    EnableGradientClipping = false,
                    FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
                });
            var probe = new PrecisionProbeDenseLayer(HiddenDim);
            var model = CreateMlp(optimizer, probe);
            startingWeights = CreateInitialWeights(model.GetParameters().Length, seed: 322);
            model.SetParameters(startingWeights.Clone());
            Assert.False(probe.GetTrainableParameters().All(IsHeldExactlyByHalf),
                "The starting weights must not already be FP16 values, or the probe could not tell the two apart.");
            Assert.False(probe.GetTrainableParameters().All(IsHeldExactlyByBFloat16),
                "The starting weights must not already be BF16 values, or the probe could not tell the two apart.");

            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(steps))
                .ConfigureGpuAcceleration(CpuOnlyConfig());
            if (mixedPrecision)
            {
                builder = builder.ConfigureMixedPrecision(new MixedPrecisionConfig
                {
                    PrecisionType = precision,
                    InitialLossScale = initialScale,
                    EnableDynamicScaling = true,
                    ScaleGrowthInterval = 2,
                    ScaleGrowthFactor = 2.0,
                });
            }

            probe.Recording = true;
            var result = await builder.BuildAsync();
            probe.Recording = false;
            return (model, probe, result);
        }

        var (fullModel, fullProbe, fullResult) = await TrainAsync(mixedPrecision: false);
        var (mixedModel, mixedProbe, mixedResult) = await TrainAsync(mixedPrecision: true);

        // Reported state.
        Assert.False(fullResult.MixedPrecisionEngaged);
        Assert.True(mixedResult.MixedPrecisionEngaged, mixedResult.MixedPrecisionStatus);
        Assert.StartsWith("engaged:", mixedResult.MixedPrecisionStatus, StringComparison.Ordinal);
        Assert.True(mixedModel.IsMixedPrecisionEnabled);

        // Every forward pass ran in the configured precision. FP16, which has no CPU product kernel, runs the eager step
        // on FP16 working weights (checked by bit pattern on every step). BF16 runs as the CPU engine's matmul autocast
        // on the fused compiled plan, as the FP32 run does: the weights stay the FP32 masters, and every forward the
        // probe sees (the plan's trace and its replay-agreement check; the replays keep the traced precision)
        // multiplies BF16-rounded operands, checked against an explicit BF16 product.
        if (precision == MixedPrecisionType.FP16)
        {
            Assert.Equal("eager tape", mixedModel.LastTrainingRoute);
            Assert.True(mixedProbe.ForwardCalls >= steps, $"The probe saw {mixedProbe.ForwardCalls} forward passes for {steps} steps.");
            Assert.Equal(mixedProbe.ForwardCalls, mixedProbe.ForwardCallsWithEveryWeightInHalfPrecision);
            Assert.Equal(0, mixedProbe.ForwardCallsWithBFloat16Products);
        }
        else
        {
            Assert.Equal("compiled fused plan", mixedModel.LastTrainingRoute);
            Assert.True(mixedProbe.ForwardCalls >= 1, "The probe saw no forward pass.");
            Assert.Equal(mixedProbe.ForwardCalls, mixedProbe.ForwardCallsWithBFloat16Products);
            Assert.Equal(0, mixedProbe.ForwardCallsWithEveryWeightInBFloat16);
        }

        // Without the configuration no forward pass ever sees low-precision weights or products.
        Assert.Equal(0, fullProbe.ForwardCallsWithEveryWeightInHalfPrecision);
        Assert.Equal(0, fullProbe.ForwardCallsWithEveryWeightInBFloat16);
        Assert.Equal(0, fullProbe.ForwardCallsWithBFloat16Products);

        // The loss scaler was updated on every optimizer step and grew on schedule, and nothing overflowed. That the
        // loss is actually multiplied by the scale is shown by MixedPrecision_OnStreaming_BackpropagatesTheScaledLoss.
        LossScaler<float> scaler = (mixedModel.ActiveMixedPrecisionContext
            ?? throw new InvalidOperationException("Mixed precision is enabled but the model has no context.")).LossScaler;
        Assert.Equal((int)steps, scaler.TotalUpdates);
        Assert.Equal(0, scaler.SkippedUpdates);
        Assert.True(scaler.Scale > initialScale, $"The loss scale never grew from {initialScale} (now {scaler.Scale}).");

        // The master weights the optimizer updates stay FP32: after training they are not FP16 values.
        Assert.False(mixedProbe.GetTrainableParameters().All(IsHeldExactlyByHalf),
            "The trained weights are all FP16 values, so the FP32 masters were not restored before the update.");

        // Gradients were unscaled again and the reported loss is the unscaled one: the run tracks the FP32 run
        // closely, and differs from it only by the rounding of the working weights or the products' operands.
        Vector<float> initialWeights = startingWeights
            ?? throw new InvalidOperationException("The training helper did not record the starting weights.");
        double moved = MaxAbsDiff(initialWeights, fullModel.GetParameters());
        double drift = MaxAbsDiff(fullModel.GetParameters(), mixedModel.GetParameters());
        Assert.True(moved > 1e-2, $"The FP32 run barely trained (largest weight change {moved:R}).");
        Assert.True(drift > 0.0, "Mixed precision produced the FP32 weights bit for bit, so it changed nothing.");
        Assert.True(drift < moved / 10.0,
            $"Mixed precision moved the weights {drift:R} away from the FP32 run, which itself moved them {moved:R}.");
        double fullLoss = fullModel.GetLastLoss();
        double mixedLoss = mixedModel.GetLastLoss();
        Assert.True(mixedLoss < fullLoss * 2.0 + 1e-6 && mixedLoss > fullLoss * 0.5 - 1e-6,
            $"The reported loss {mixedLoss:R} is not on the scale of the FP32 loss {fullLoss:R}; a scaled loss leaked out.");
    }

    private static StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>> CreateSgd(
        double learningRate, bool clipToNormOne = false) =>
        new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = learningRate,
                MaxIterations = 1,
                // One step over every row with no momentum, on whichever path the optimizer runs.
                BatchSize = 64,
                InitialMomentum = 0.0,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                Tolerance = 0.0,
                EnableGradientClipping = clipToNormOne,
                MaxGradientNorm = 1.0,
                FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
            });

    /// <summary>
    /// The mean of prediction times target: a loss whose gradient with respect to a prediction is the target over
    /// the element count, whatever the prediction is. That lets a test choose the size of the gradient exactly.
    /// </summary>
    private sealed class MeanProductLoss : LossFunctionBase<float>
    {
        public override float CalculateLoss(Vector<float> predicted, Vector<float> actual)
        {
            ValidateVectorLengths(predicted, actual);
            double sum = 0.0;
            for (int i = 0; i < predicted.Length; i++)
            {
                sum += (double)predicted[i] * actual[i];
            }

            return (float)(sum / predicted.Length);
        }

        public override Tensor<float> ComputeTapeLoss(Tensor<float> predicted, Tensor<float> target)
        {
            var product = Engine.TensorMultiply(predicted, target);
            return Engine.ReduceMean(product, Enumerable.Range(0, product.Shape.Length).ToArray(), keepDims: false);
        }
    }

    [Fact(Timeout = 90000)]
    public async Task MixedPrecision_OnStreaming_BackpropagatesTheScaledLoss()
    {
        // With the loss mean(prediction * target) and every target 1e36, the gradient reaching the output layer is
        // 1e36 over the element count: finite in FP32, but not once the loss is multiplied by a loss scale of 2^20.
        // So a step that really backpropagates the scaled loss overflows and is skipped, while the same step at
        // scale 1 goes through. A step that only kept the scaler's counters would train in both runs. The optimizer
        // clips the gradient to norm 1, so an ordinary learning rate moves the weights by an ordinary amount.
        var (inputs, smallTargets) = CreateDataset(sampleCount: 8, seed: 361);
        var targets = smallTargets
            .Select(target => new Tensor<float>(new[] { OutDim }, new Vector<float>(Enumerable.Repeat(1.0e36f, target.Length).ToArray())))
            .ToArray();
        const double largeScale = 1048576.0;

        async Task<(Vector<float> Start, Vector<float> End, LossScaler<float> Scaler)> TrainOneStepAsync(double lossScale)
        {
            var optimizer = CreateSgd(learningRate: 0.05, clipToNormOne: true);
            var model = CreateMlp(optimizer, lossFunction: new MeanProductLoss());
            Vector<float> start = CreateInitialWeights(model.GetParameters().Length, seed: 362);
            model.SetParameters(start.Clone());
            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 8), StepOptions(1))
                .ConfigureGpuAcceleration(CpuOnlyConfig())
                .ConfigureMixedPrecision(new MixedPrecisionConfig
                {
                    PrecisionType = MixedPrecisionType.FP16,
                    InitialLossScale = lossScale,
                    MinLossScale = 1.0,
                    EnableDynamicScaling = true,
                    ScaleGrowthInterval = 1000,
                })
                .BuildAsync();
            LossScaler<float> scaler = (model.ActiveMixedPrecisionContext
                ?? throw new InvalidOperationException("Mixed precision is enabled but the model has no context.")).LossScaler;
            return (start, model.GetParameters(), scaler);
        }

        var unscaled = await TrainOneStepAsync(lossScale: 1.0);
        Assert.Equal(0, unscaled.Scaler.SkippedUpdates);
        Assert.True(MaxAbsDiff(unscaled.Start, unscaled.End) > 1e-4,
            $"At loss scale 1 the step must go through, or the scaled run below proves nothing. Moved {MaxAbsDiff(unscaled.Start, unscaled.End):R}.");

        var scaled = await TrainOneStepAsync(lossScale: largeScale);
        Assert.Equal(1, scaled.Scaler.SkippedUpdates);
        Assert.Equal(largeScale / 2.0, scaled.Scaler.Scale);
        Assert.True(MaxAbsDiff(scaled.Start, scaled.End) == 0.0,
            "The scaled loss overflowed, so the step had to be skipped and the FP32 masters left as they were.");
    }

    private static L2Regularization<float, Tensor<float>, Tensor<float>> CreateL2(double strength) =>
        new L2Regularization<float, Tensor<float>, Tensor<float>>(
            new RegularizationOptions { Type = RegularizationType.L2, Strength = strength });

    [Fact(Timeout = 90000)]
    public async Task Regularization_OnStreaming_OneSgdStepAddsThePenaltyGradientExactlyOnce()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 8, seed: 331);
        const double learningRate = 0.05;
        const double strength = 0.5;
        Vector<float>? start = null;

        async Task<Vector<float>> TrainOneStepAsync(IRegularization<float, Tensor<float>, Tensor<float>>? regularization)
        {
            var optimizer = CreateSgd(learningRate);
            var model = CreateMlp(optimizer);
            start = CreateInitialWeights(model.GetParameters().Length, seed: 332);
            model.SetParameters(start.Clone());
            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 8), StepOptions(1))
                .ConfigureGpuAcceleration(CpuOnlyConfig());
            if (regularization is not null)
            {
                builder = builder.ConfigureRegularization(regularization);
                await builder.BuildAsync();
                Assert.Same(regularization, optimizer.ActiveRegularization);
            }
            else
            {
                await builder.BuildAsync();
            }

            return model.GetParameters();
        }

        Vector<float> plain = await TrainOneStepAsync(regularization: null);
        Vector<float> regularized = await TrainOneStepAsync(CreateL2(strength));
        Vector<float> w0 = start ?? throw new InvalidOperationException("The training helper did not record the starting weights.");
        Assert.True(MaxAbsDiff(w0, plain) > 1e-4, "The run without regularization must have taken its step.");

        // Same start and same batch, so the two runs differ by the penalty term alone:
        // w_plain = w0 - lr * g and w_reg = w0 - lr * (g + strength * w0). Applied twice gives twice this; dropped
        // gives zero; a wrong strength scales it.
        double largestPenaltyStep = 0.0;
        for (int i = 0; i < w0.Length; i++)
        {
            double expected = -learningRate * strength * w0[i];
            largestPenaltyStep = Math.Max(largestPenaltyStep, Math.Abs(expected));
            double actual = (double)regularized[i] - plain[i];
            Assert.True(Math.Abs(actual - expected) < 2e-7,
                $"Weight {i}: the penalty moved it by {actual:R}, expected -lr * strength * w0 = {expected:R}.");
        }

        Assert.True(largestPenaltyStep > 1e-3, "The penalty step is too small for the 2e-7 bound to tell once from twice.");
    }

    [Fact(Timeout = 120000)]
    public async Task Regularization_OnStreaming_MatchesTheInMemoryPathOnTheSameData()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 8, seed: 371);
        const double learningRate = 0.05;
        const double strength = 0.5;
        Vector<float>? start = null;

        async Task<Vector<float>> TrainOneStepAsync(bool streaming, bool regularize)
        {
            var optimizer = CreateSgd(learningRate);
            var model = CreateMlp(optimizer);
            start = CreateInitialWeights(model.GetParameters().Length, seed: 372);
            model.SetParameters(start.Clone());
            IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureGpuAcceleration(CpuOnlyConfig());
            if (streaming)
            {
                builder = builder
                    .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 8), StepOptions(1));
            }
            else
            {
                // Every row in one batch, the same batch the streaming run steps on.
                var x = new Tensor<float>(new[] { inputs.Length, InDim });
                var y = new Tensor<float>(new[] { inputs.Length, OutDim });
                for (int i = 0; i < inputs.Length; i++)
                {
                    for (int d = 0; d < InDim; d++) x[i, d] = inputs[i][d];
                    for (int o = 0; o < OutDim; o++) y[i, o] = targets[i][o];
                }

                builder = builder.ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y));
            }

            // The run without the penalty says so explicitly. Left unsaid, the in-memory path falls back to the
            // optimizer options' own default L2 (strength 0.01) while the streaming path applies none, and the
            // comparison below would measure that default instead of the configured penalty.
            builder = builder.ConfigureRegularization(regularize
                ? CreateL2(strength)
                : new NoRegularization<float, Tensor<float>, Tensor<float>>());

            var result = await builder.BuildAsync();
            return ((result.OptimizationResult ?? throw new InvalidOperationException("The build returned no optimization result."))
                .BestSolution ?? throw new InvalidOperationException("The build returned no model.")).GetParameters();
        }

        Vector<float> streamPlain = await TrainOneStepAsync(streaming: true, regularize: false);
        Vector<float> streamRegularized = await TrainOneStepAsync(streaming: true, regularize: true);
        Vector<float> memoryPlain = await TrainOneStepAsync(streaming: false, regularize: false);
        Vector<float> memoryRegularized = await TrainOneStepAsync(streaming: false, regularize: true);
        Vector<float> w0 = start ?? throw new InvalidOperationException("The training helper did not record the starting weights.");

        // What the penalty did to each weight, per path. The in-memory path holds some rows out for validation, so
        // the two paths step on different rows and are compared on the effect of the penalty, which for one plain
        // SGD step does not depend on the rows: -learningRate * strength * weight.
        double largest = 0.0;
        for (int i = 0; i < w0.Length; i++)
        {
            double onStream = (double)streamRegularized[i] - streamPlain[i];
            double inMemory = (double)memoryRegularized[i] - memoryPlain[i];
            largest = Math.Max(largest, Math.Abs(onStream));
            Assert.True(Math.Abs(onStream - inMemory) < 2e-7,
                $"Weight {i}: the penalty moved it by {onStream:R} on the stream and {inMemory:R} in memory.");
        }

        Assert.True(largest > 1e-3, "The penalty changed nothing, so the comparison proves nothing.");
    }

    [Fact(Timeout = 90000)]
    public async Task Regularization_OnStreaming_WithNoBuilderOptimizer_TrainsThroughAdamCarryingThePenalty()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 8, seed: 341);

        // No ConfigureOptimizer call. The in-memory path promotes the default to Adam for a regularized build, and
        // so does the streaming path. With a penalty this strong, strength * w dominates the data gradient, and
        // Adam's first step moves every weight by about its learning rate against the sign of its gradient: toward
        // zero. Without the penalty the step follows the data gradient, whose signs do not line up with the weights.
        var model = CreateMlp(CreateAdam());
        Vector<float> start = CreateInitialWeights(model.GetParameters().Length, seed: 342);
        model.SetParameters(start.Clone());
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 8), StepOptions(1))
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigureRegularization(CreateL2(1000.0))
            .BuildAsync();

        Vector<float> end = model.GetParameters();
        int considered = 0;
        for (int i = 0; i < start.Length; i++)
        {
            if (Math.Abs(start[i]) < 0.05f)
            {
                continue;
            }

            considered++;
            Assert.True(Math.Abs(end[i]) < Math.Abs(start[i]),
                $"Weight {i} went from {start[i]:R} to {end[i]:R}: a strong L2 penalty must pull it toward zero.");
        }

        Assert.True(considered > start.Length / 2, "Too few weights are large enough to judge.");
    }

    [Fact(Timeout = 90000)]
    public async Task Regularization_OnStreaming_GradientModel_AddsThePenaltyToTheGradient()
    {
        // One sample and one step, so the update is p0 - lr * (g + strength * p0) whether the model steps per
        // sample or per batch. No optimizer is configured, so the learning rate is the path's 0.01.
        const double learningRate = 0.01;
        const double strength = 0.5;
        var rowInput = new Matrix<double>(1, 2);
        rowInput[0, 0] = 0.7;
        rowInput[0, 1] = -0.4;
        var rowTarget = new Vector<double>(new[] { 1.5 });
        var p0 = new Vector<double>(new[] { 0.3, -0.2, 0.1 });

        async Task<Vector<double>> TrainOneStepAsync(bool regularize)
        {
            var regression = new MultipleRegression<double>();
            regression.SetParameters(p0.Clone());
            IAiModelBuilder<double, Matrix<double>, Vector<double>> builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(regression)
                .ConfigureDataLoader(new StreamingDataLoader<double, Matrix<double>, Vector<double>>(
                    sampleCount: 1,
                    sampleReader: (idx, ct) => Task.FromResult((rowInput, rowTarget)),
                    batchSize: 1,
                    prefetchCount: 1,
                    numWorkers: 1), new StreamingTrainingOptions<double, Matrix<double>, Vector<double>> { Seed = 3, MaxSteps = 1 });
            if (regularize)
            {
                builder = builder.ConfigureRegularization(new L2Regularization<double, Matrix<double>, Vector<double>>(
                    new RegularizationOptions { Type = RegularizationType.L2, Strength = strength }));
            }

            await builder.BuildAsync();
            return regression.GetParameters();
        }

        Vector<double> plain = await TrainOneStepAsync(regularize: false);
        Vector<double> regularized = await TrainOneStepAsync(regularize: true);
        for (int i = 0; i < p0.Length; i++)
        {
            Assert.NotEqual(p0[i], plain[i]);
            Assert.Equal(-learningRate * strength * p0[i], regularized[i] - plain[i], 15);
        }
    }

    [Fact(Timeout = 90000)]
    public async Task Regularization_OnStreaming_IsRefusedWhenTheOptimizerCouldNotCarryIt()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 8, seed: 381);
        var model = CreateMlp(CreateAdam());
        Vector<float> before = model.GetParameters();

        // A network steps through the builder optimizer only when it is gradient-based; with this one it would
        // step through its own optimizer, which never sees the penalty.
        var refused = await Assert.ThrowsAsync<NotSupportedException>(() =>
            new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(new NormalOptimizer<float, Tensor<float>, Tensor<float>>(null))
                .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(1))
                .ConfigureGpuAcceleration(CpuOnlyConfig())
                .ConfigureRegularization(CreateL2(0.5))
                .BuildAsync());
        Assert.Contains(nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureRegularization), refused.Message, StringComparison.Ordinal);
        Assert.Contains("NormalOptimizer", refused.Message, StringComparison.Ordinal);
        Assert.True(MaxAbsDiff(before, model.GetParameters()) == 0.0, "The refused build still trained the model.");
    }

    /// <summary>A row operation that does nothing; configuring it is what the data-preparation guard reacts to.</summary>
    private sealed class PassThroughRowOperation : AiDotNet.Preprocessing.DataPreparation.IRowOperation<float>
    {
        public bool IsFitted { get; private set; }

        public string Description => nameof(PassThroughRowOperation);

        public (Matrix<float> X, Vector<float> y) FitResample(Matrix<float> X, Vector<float> y)
        {
            IsFitted = true;
            return (X, y);
        }

        public (Tensor<float> X, Tensor<float> y) FitResampleTensor(Tensor<float> X, Tensor<float> y)
        {
            IsFitted = true;
            return (X, y);
        }
    }

    private static IAiModelBuilder<float, Tensor<float>, Tensor<float>> ConfigureWholeSetOption(
        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder,
        string option)
    {
        var searchSpace = new HyperparameterSearchSpace();
        searchSpace.AddContinuous("learning_rate", 1e-4, 1e-2);
        return option switch
        {
            nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureFederatedLearning) =>
                builder.ConfigureFederatedLearning(new FederatedLearningOptions()),
            nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureContinualLearning) =>
                builder.ConfigureContinualLearning(),
            nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureCrossValidation) =>
                builder.ConfigureCrossValidation(
                    new KFoldCrossValidator<float, Tensor<float>, Tensor<float>>(new CrossValidationOptions { NumberOfFolds = 2 })),
            nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureHyperparameterOptimizer) =>
                builder.ConfigureHyperparameterOptimizer(
                    new RandomSearchOptimizer<float, Tensor<float>, Tensor<float>>(maximize: false, seed: 1), searchSpace, nTrials: 1),
            nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureDataPreparation) =>
                builder.ConfigureDataPreparation(preparation => preparation.Add(new PassThroughRowOperation())),
            nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureDataSplitter) =>
                builder.ConfigureDataSplitter(new AiDotNet.Preprocessing.DataPreparation.Splitting.Basic.TrainTestSplitter<float>()),
            _ => throw new ArgumentOutOfRangeException(nameof(option), option, "Unknown option."),
        };
    }

    public static IEnumerable<object[]> WholeSetOptions()
    {
        yield return new object[] { nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureFederatedLearning) };
        yield return new object[] { nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureContinualLearning) };
        yield return new object[] { nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureCrossValidation) };
        yield return new object[] { nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureHyperparameterOptimizer) };
        yield return new object[] { nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureDataPreparation) };
        yield return new object[] { nameof(IAiModelBuilder<float, Tensor<float>, Tensor<float>>.ConfigureDataSplitter) };
    }

    private IAiModelBuilder<float, Tensor<float>, Tensor<float>> StreamingBuilderFor(FeedForwardNeuralNetwork<float> model, AdamOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
    {
        var (inputs, targets) = CreateDataset(sampleCount: 8, seed: 351);
        return new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(2))
            .ConfigureGpuAcceleration(CpuOnlyConfig());
    }

    [Fact(Timeout = 90000)]
    public async Task SelfSupervisedPretraining_OnStreaming_RunsOnceBeforeTheFit()
    {
        var optimizer = CreateAdam();
        var model = CreateMlp(optimizer);
        Vector<float> before = model.GetParameters();
        using var source = new CancellationTokenSource();
        int runs = 0;
        bool untrained = false;
        CancellationToken received = default;

        await StreamingBuilderFor(model, optimizer)
            .ConfigureSelfSupervisedLearning(null, (pretrained, _, token) =>
            {
                runs++;
                received = token;
                untrained = MaxAbsDiff(before, model.GetParameters()) == 0.0;
                return Task.FromResult(pretrained);
            })
            .BuildAsync(source.Token);

        Assert.Equal(1, runs);
        Assert.True(untrained, "The fit had started before the pretraining.");
        Assert.Equal(source.Token, received);
        Assert.True(MaxAbsDiff(before, model.GetParameters()) > 0.0, "The model was not fitted after the pretraining.");
    }

    [Fact(Timeout = 90000)]
    public async Task SelfSupervisedPretraining_OnSeveralStreamingRanks_IsRefused()
    {
        string environment = Guid.NewGuid().ToString("N");
        async Task<NotSupportedException> RefusalOf(int rank)
        {
            var optimizer = CreateAdam();
            var builder = StreamingBuilderFor(CreateMlp(optimizer), optimizer)
                .ConfigureSelfSupervisedLearning(null, (pretrained, _, _) => Task.FromResult(pretrained))
                .ConfigureDistributedTraining(new InMemoryCommunicationBackend<float>(rank, 2, environment));
            return await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync());
        }

        // Both ranks run: a failing rank tells the others.
        var refusals = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(() => RefusalOf(rank))));
        Assert.All(refusals, refused =>
            Assert.Contains("ConfigureSelfSupervisedLearning", refused.Message, StringComparison.Ordinal));
    }

    [Theory(Timeout = 90000)]
    [MemberData(nameof(WholeSetOptions))]
    public async Task OptionThatNeedsTheWholeTrainingSet_OnStreaming_IsRefusedInsteadOfDropped(string option)
    {
        var optimizer = CreateAdam();
        var model = CreateMlp(optimizer);
        Vector<float> before = model.GetParameters();

        var builder = ConfigureWholeSetOption(StreamingBuilderFor(model, optimizer), option);

        var refused = await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync());
        Assert.Contains(option + ":", refused.Message, StringComparison.Ordinal);
        Assert.True(MaxAbsDiff(before, model.GetParameters()) == 0.0, "The refused build still trained the model.");
    }

    [Fact(Timeout = 90000)]
    public async Task OptionsThatNeedTheWholeTrainingSet_OnStreaming_AreAllNamedInOneError()
    {
        var optimizer = CreateAdam();
        var model = CreateMlp(optimizer);
        string[] options = WholeSetOptions().Select(row => (string)row[0]).ToArray();

        var builder = StreamingBuilderFor(model, optimizer);
        foreach (string option in options)
        {
            builder = ConfigureWholeSetOption(builder, option);
        }

        var refused = await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync());
        foreach (string option in options)
        {
            Assert.Contains(option + ":", refused.Message, StringComparison.Ordinal);
        }

        // Each option carries its own reason: no two lines of the message are the same after the option name.
        string[] reasons = refused.Message
            .Split(new[] { Environment.NewLine }, StringSplitOptions.RemoveEmptyEntries)
            .Where(line => line.StartsWith(" - ", StringComparison.Ordinal))
            .Select(line => line.Substring(line.IndexOf(':') + 1))
            .ToArray();
        Assert.Equal(options.Length, reasons.Length);
        Assert.Equal(reasons.Length, reasons.Distinct(StringComparer.Ordinal).Count());
    }
}
