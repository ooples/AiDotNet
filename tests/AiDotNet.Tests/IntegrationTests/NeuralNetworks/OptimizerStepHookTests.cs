using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// OnOptimizerStepStarting / OnOptimizerStepEnded run exactly once per optimizer step on every training path. The
/// accumulated paths (TrainWithGradientAccumulation, and the streaming builder with GradientAccumulationSteps &gt; 1) update
/// the parameters without calling Train, so a subclass that keeps per-update state in a Train override never saw them.
/// </summary>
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
        public int Ended { get; private set; }
        public int Open { get; private set; }
        public int MaxOpen { get; private set; }

        protected override void OnOptimizerStepStarting()
        {
            Started++;
            Open++;
            MaxOpen = Math.Max(MaxOpen, Open);
            base.OnOptimizerStepStarting();
        }

        protected override void OnOptimizerStepEnded(bool succeeded)
        {
            Ended++;
            Open--;
            base.OnOptimizerStepEnded(succeeded);
        }
    }

    private static CountingNetwork CreateNetwork()
    {
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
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
        Assert.Equal(3, network.Ended);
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
        Assert.Equal(1, network.Ended);
        Assert.Equal(1, network.MaxOpen);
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
            .ConfigureDataLoader(loader)
            .ConfigureGpuAcceleration(CpuOnly())
            .ConfigureStreamingTraining(options)
            .BuildAsync();

        Assert.Equal((int)steps, network.Started);
        Assert.Equal((int)steps, network.Ended);
        Assert.Equal(1, network.MaxOpen);
    }
}
