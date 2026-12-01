using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Every training step the library owns frees each device-only forward intermediate at its last backward use
/// (<see cref="GradientTapeOptions.ReleaseDeviceActivationsAtLastUse"/>). The single-step path always did. The
/// gradient-accumulation micro-batches (TrainWithTapeAccumulated and TrainWithGradientAccumulation) used a plain tape,
/// so a step's intermediates stayed allocated after it returned. Measured on a 3080 with a small LM at batch 1 x
/// accumulation 4, 8 steps: 5,457 MiB was still allocated after the first step (1,961 MiB after each later one), and the
/// allocator peak was 9,025 MiB. With last-use freeing the same run peaks at 3,645 MiB with 58 MiB left after every
/// step, and its losses are bit-identical. A full garbage collection after each step did not change the first numbers.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class AccumulatedStepTapeReleaseTests
{
    private const int InDim = 8, OutDim = 4;

    /// <summary>Records, for every training forward, whether the tape recording it frees intermediates at last use.</summary>
    private sealed class TapeOptionsProbe : FeedForwardNeuralNetwork<float>
    {
        public TapeOptionsProbe(NeuralNetworkArchitecture<float> architecture)
            : base(architecture, optimizer: Adam(), lossFunction: new MeanSquaredErrorLoss<float>())
        {
        }

        public List<bool?> ReleaseAtLastUse { get; } = new();

        public override Tensor<float> ForwardForTraining(Tensor<float> input)
        {
            ReleaseAtLastUse.Add(GradientTape<float>.Current?.Options.ReleaseDeviceActivationsAtLastUse);
            return base.ForwardForTraining(input);
        }
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Adam() => new(
        null,
        new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
        });

    private static NeuralNetworkArchitecture<float> Architecture(int inDim, int hidden, int outDim) => new(
        inputType: InputType.OneDimensional,
        taskType: NeuralNetworkTaskType.Regression,
        inputSize: inDim,
        outputSize: outDim,
        layers: new List<ILayer<float>>
        {
            new InputLayer<float>(inDim),
            new DenseLayer<float>(outputSize: hidden, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: hidden, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(outputSize: outDim, activationFunction: new IdentityActivation<float>()),
        });

    private static Tensor<float> Random(int rows, int cols, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var data = new float[rows * cols];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return new Tensor<float>(new[] { rows, cols }, new Vector<float>(data));
    }

    private static TapeOptionsProbe Probe()
    {
        var network = new TapeOptionsProbe(Architecture(InDim, 16, OutDim));
        _ = network.Predict(new Tensor<float>(new[] { 1, InDim }));
        network.ReleaseAtLastUse.Clear();
        return network;
    }

    [Fact]
    public void TrainWithGradientAccumulation_RecordsEveryChunkUnderALastUseReleasingTape()
    {
        var network = Probe();
        // 12 rows in chunks of 4: three micro-batches, one optimizer step.
        network.TrainWithGradientAccumulation(Random(12, InDim, 3), Random(12, OutDim, 4), batchSize: 4);
        Assert.Equal(3, network.ReleaseAtLastUse.Count);
        Assert.All(network.ReleaseAtLastUse, r => Assert.True(r == true, "every accumulated chunk records on a last-use-releasing tape"));
    }

    [Fact]
    public void TrainWithTapeAccumulated_RecordsPriorAndLastMicroBatchUnderALastUseReleasingTape()
    {
        var network = Probe();
        var microBatches = new List<(Tensor<float> Input, Tensor<float> Target)>
        {
            (Random(2, InDim, 5), Random(2, OutDim, 6)),
            (Random(2, InDim, 7), Random(2, OutDim, 8)),
            (Random(2, InDim, 9), Random(2, OutDim, 10)),
        };
        network.TrainWithTapeAccumulated(microBatches);
        Assert.Equal(3, network.ReleaseAtLastUse.Count);
        Assert.All(network.ReleaseAtLastUse, r => Assert.True(r == true, "the prior and the last micro-batch record on a last-use-releasing tape"));
    }

    /// <summary>
    /// The regression guard on the device: an accumulated step leaves no forward activations allocated once it returns,
    /// without any garbage collection. Before the fix the step's intermediates stayed allocated until a GC finalized them.
    /// </summary>
    [SkippableFact]
    public void AccumulatedStep_LeavesNoDeviceActivationsBehindWithoutACollection()
    {
        using var gpu = new DirectGpuTensorEngine();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        Skip.If(!gpu.IsGpuAvailable, "No DirectGpuTensorEngine available.");
        const int rows = 256, width = 2048, inDim = 64, outDim = 64;
        // One micro-batch's hidden activations alone: two [rows, width] layers (2 x 2 MiB), before their ReLU copies.
        const long activationBytes = 2L * rows * width * sizeof(float);
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            var network = new FeedForwardNeuralNetwork<float>(Architecture(inDim, width, outDim), optimizer: Adam(),
                lossFunction: new MeanSquaredErrorLoss<float>());
            var microBatches = new List<(Tensor<float> Input, Tensor<float> Target)>();
            for (int m = 0; m < 4; m++) microBatches.Add((Random(rows, inDim, 20 + m), Random(rows, outDim, 40 + m)));

            // Warm: weights and optimizer state on the device, and each graph past its first (probing) backward run.
            for (int s = 0; s < 3; s++) network.TrainWithTapeAccumulated(microBatches);
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            network.TrainWithTapeAccumulated(microBatches); // runs the finalizers' queued frees at its first allocation
            long before = GpuMemoryStats.Snapshot().AllocatedBytes;

            network.TrainWithTapeAccumulated(microBatches);
            long grown = GpuMemoryStats.Snapshot().AllocatedBytes - before;

            Assert.True(grown < activationBytes,
                $"one accumulated step left {grown:N0} device bytes allocated without a collection " +
                $"(one micro-batch's hidden activations are {activationBytes:N0}).");
        }
        finally { AiDotNetEngine.Current = previous; }
    }
}
