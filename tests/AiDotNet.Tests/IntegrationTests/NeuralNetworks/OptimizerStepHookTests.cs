using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.NeuralNetworks.CreditAssignment;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// OnOptimizerStepStarting / OnOptimizerStepEnded run exactly once per optimizer step on every training path. The
/// accumulated paths (TrainWithGradientAccumulation, and the streaming builder with GradientAccumulationSteps &gt; 1) update
/// the parameters without calling Train, so a subclass that keeps per-update state in a Train override never saw them.
/// </summary>
[Collection("CpuOnly")]
public class OptimizerStepHookTests
{
    private const int InDim = 6;
    private const int OutDim = 3;

    private sealed class CountingNetwork : FeedForwardNeuralNetwork<float>
    {
        public CountingNetwork(NeuralNetworkArchitecture<float> architecture, IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
            : base(architecture, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>())
        {
        }

        public int Started { get; private set; }
        public List<bool> Outcomes { get; } = new();
        public IReadOnlyList<TrainingObjective<float>>? Objectives { get; set; }
        public int Open { get; private set; }
        public int MaxOpen { get; private set; }

        protected override IReadOnlyList<TrainingObjective<float>>? DefineTrainingObjectives(Tensor<float> input, Tensor<float> target)
            => Objectives;

        protected override void OnOptimizerStepStarting()
        {
            Started++;
            Open++;
            MaxOpen = Math.Max(MaxOpen, Open);
            base.OnOptimizerStepStarting();
        }

        protected override void OnOptimizerStepEnded(bool succeeded)
        {
            Outcomes.Add(succeeded);
            Open--;
            base.OnOptimizerStepEnded(succeeded);
        }
    }

    private sealed class ThrowingAdam : AdamOptimizer<float, Tensor<float>, Tensor<float>>, IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public ThrowingAdam() : base(null) { }

        void IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>.Step(TapeStepContext<float> context)
            => throw new InvalidOperationException("Optimizer failed");
    }

    private static CountingNetwork CreateNetwork(IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>? optimizer = null)
    {
        optimizer ??= new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
            });
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(InDim),
            new DenseLayer<float>(outputSize: 8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: OutDim, activationFunction: new IdentityActivation<float>()),
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: InDim,
            outputSize: OutDim,
            layers: layers);
        var network = new CountingNetwork(architecture, optimizer);
        _ = network.Predict(new Tensor<float>(new[] { 1, InDim }));
        return network;
    }

    private static (Tensor<float>[] Inputs, Tensor<float>[] Targets) CreateSamples(int count, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var inputs = new Tensor<float>[count];
        var targets = new Tensor<float>[count];
        for (int i = 0; i < count; i++)
        {
            var x = new float[InDim];
            for (int d = 0; d < InDim; d++) x[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            var y = new float[OutDim];
            for (int o = 0; o < OutDim; o++) y[o] = (float)(rng.NextDouble() * 2.0 - 1.0);
            inputs[i] = new Tensor<float>(new[] { InDim }, new Vector<float>(x));
            targets[i] = new Tensor<float>(new[] { OutDim }, new Vector<float>(y));
        }

        return (inputs, targets);
    }

    private static Tensor<float> Stack(Tensor<float>[] rows, int width)
    {
        var data = new float[rows.Length * width];
        for (int i = 0; i < rows.Length; i++) rows[i].AsSpan().CopyTo(data.AsSpan(i * width, width));
        return new Tensor<float>(new[] { rows.Length, width }, new Vector<float>(data));
    }

    private static GpuAccelerationConfig CpuOnly() => new GpuAccelerationConfig
    {
        DeviceType = GpuDeviceType.CPU,
        UsageLevel = GpuUsageLevel.AlwaysCpu,
    };

    [Fact(Timeout = 60000)]
    public async Task Train_RunsTheHooksOncePerCall()
    {
        await Task.Yield();
        var network = CreateNetwork();
        var (inputs, targets) = CreateSamples(4, seed: 5);
        var x = Stack(inputs, InDim);
        var y = Stack(targets, OutDim);

        for (int i = 0; i < 3; i++) network.Train(x, y);

        Assert.Equal(3, network.Started);
        Assert.Equal(new[] { true, true, true }, network.Outcomes);
        Assert.Equal(1, network.MaxOpen);
    }

    [Fact(Timeout = 60000)]
    public async Task TrainWithGradientAccumulation_RunsTheHooksOncePerAccumulatedStep()
    {
        await Task.Yield();
        var network = CreateNetwork();
        var (inputs, targets) = CreateSamples(12, seed: 7);

        // 12 rows in chunks of 4: three micro-batches, one optimizer step.
        network.TrainWithGradientAccumulation(Stack(inputs, InDim), Stack(targets, OutDim), batchSize: 4);

        Assert.Equal(1, network.Started);
        Assert.Equal(new[] { true }, network.Outcomes);
        Assert.Equal(1, network.MaxOpen);
    }

    [Fact]
    public void AccumulatedStep_ReportsOptimizerFailureAndRethrows()
    {
        var network = CreateNetwork(new ThrowingAdam());
        var (inputs, targets) = CreateSamples(4, seed: 9);
        var error = Assert.Throws<InvalidOperationException>(() =>
            network.TrainWithGradientAccumulation(Stack(inputs, InDim), Stack(targets, OutDim), batchSize: 2));
        Assert.Equal("Optimizer failed", error.Message);
        Assert.Equal(1, network.Started);
        Assert.Equal(new[] { false }, network.Outcomes);
        Assert.Equal(0, network.Open);
    }

    [Fact]
    public void Train_MicroBatchDelegationReusesTheStepHooks()
    {
        string? previous = Environment.GetEnvironmentVariable("AIDOTNET_MICROBATCH");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_MICROBATCH", "1");
            var network = CreateNetwork();
            var (inputs, targets) = CreateSamples(16, seed: 5);
            network.Train(Stack(inputs, InDim), Stack(targets, OutDim));
            Assert.Equal(1, network.Started);
            Assert.Equal(1, network.MaxOpen);
            Assert.Equal(new[] { true }, network.Outcomes);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_MICROBATCH", previous);
        }
    }

    [Fact]
    public void FacadeOptimizerStep_RunsOneHookPair()
    {
        var network = CreateNetwork();
        var (inputs, targets) = CreateSamples(4, seed: 6);
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null);
        Assert.True(network.TryTrainStepWithOptimizer(Stack(inputs, InDim), Stack(targets, OutDim), optimizer, out var reason), reason);
        Assert.Equal(1, network.Started);
        Assert.Equal(new[] { true }, network.Outcomes);
    }

    [Fact]
    public void DeclaredObjectives_ReportEachOwnersOutcome()
    {
        var parent = CreateNetwork();
        var child = CreateNetwork();
        var (inputs, targets) = CreateSamples(4, seed: 8);
        var x = Stack(inputs, InDim);
        var y = Stack(targets, OutDim);
        var mse = new MeanSquaredErrorLoss<float>();
        parent.Objectives = new[]
        {
            new TrainingObjective<float>(new[] { x, y }, views => mse.ComputeTapeLoss(child.ForwardForTraining(views[0]), views[1]))
            {
                Network = child,
            },
            new TrainingObjective<float>(() => throw new InvalidOperationException("Second objective failed"), views => views[0]),
        };

        var error = Assert.Throws<InvalidOperationException>(() => parent.Train(x, y));
        Assert.Equal("Second objective failed", error.Message);
        Assert.Equal(new[] { true }, child.Outcomes);
        Assert.Equal(new[] { false }, parent.Outcomes);
        Assert.Equal(0, child.Open);
        Assert.Equal(0, parent.Open);
    }

    [Theory(Timeout = 90000)]
    [InlineData(1)]
    [InlineData(3)]
    public async Task StreamingBuilder_RunsTheHooksOncePerOptimizerStep(int accumulationSteps)
    {
        var network = CreateNetwork();
        var (inputs, targets) = CreateSamples(24, seed: 11);
        const long steps = 4;
        var options = new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
        {
            Seed = 17,
            MaxSteps = steps,
            GradientAccumulationSteps = accumulationSteps,
        };
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: inputs.Length,
            sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
            batchSize: 2,
            prefetchCount: 1,
            numWorkers: 1);
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
            });

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(loader, options)
            .ConfigureGpuAcceleration(CpuOnly())
            .BuildAsync();

        Assert.Equal((int)steps, network.Started);
        Assert.Equal((int)steps, network.Outcomes.Count);
        Assert.All(network.Outcomes, outcome => Assert.True(outcome));
        Assert.Equal(1, network.MaxOpen);
    }

    /// <summary>
    /// Builder knowledge distillation trains through TrainDistillationBatch, which bypassed Train and so never opened the
    /// step hooks: a student keeping per-update state there (a step counter, deferred router-bias nudges) froze for the
    /// whole distillation run. Each distillation step must run exactly one hook pair, in memory and streaming, with
    /// back-propagation and with a non-backprop credit rule.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task FacadeKnowledgeDistillation_RunsTheHooksOncePerStep(bool streaming, bool creditRule)
    {
        var network = CreateNetwork();
        var (inputs, targets) = CreateSamples(12, seed: 13);
        // Each distillation step asks the teacher for its batch once, so the teacher's call count is the step count.
        int teacherCalls = 0;
        Tensor<float> Teacher(Tensor<float> input)
        {
            teacherCalls++;
            int rows = input.Rank > 1 ? input.Shape[0] : 1;
            var data = new float[rows * OutDim];
            for (int i = 0; i < data.Length; i++) data[i] = (i % OutDim) * 0.25f;
            return new Tensor<float>(new[] { rows, OutDim }, new Vector<float>(data));
        }

        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
            });
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(optimizer)
            .ConfigureGpuAcceleration(CpuOnly());
        if (creditRule) builder.ConfigureCreditRule(new FeedbackAlignmentCreditRule<float>(seed: 3));

        if (streaming)
        {
            const long steps = 4;
            builder.ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
            {
                TeacherForward = Teacher,
                Temperature = 2.0,
                Alpha = 0.5,
            });
            builder.ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                    sampleCount: inputs.Length,
                    sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
                    batchSize: 2,
                    prefetchCount: 1,
                    numWorkers: 1),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 17, MaxSteps = steps });
        }
        else
        {
            builder.ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
            {
                TeacherForward = Teacher,
                Temperature = 2.0,
                Alpha = 0.5,
                BatchSize = 4,
                Epochs = 2,
                ValidateAfterEpoch = false,
            });
            builder.ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(Stack(inputs, InDim), Stack(targets, OutDim)));
        }

        await builder.BuildAsync();

        int expectedSteps = teacherCalls;
        Assert.True(expectedSteps > 0, "distillation ran no steps");
        if (streaming) Assert.Equal(4, expectedSteps);

        Assert.Equal(expectedSteps, network.Started);
        Assert.Equal(expectedSteps, network.Outcomes.Count);
        Assert.All(network.Outcomes, outcome => Assert.True(outcome));
        Assert.Equal(1, network.MaxOpen);
        Assert.Equal(0, network.Open);
    }
}
