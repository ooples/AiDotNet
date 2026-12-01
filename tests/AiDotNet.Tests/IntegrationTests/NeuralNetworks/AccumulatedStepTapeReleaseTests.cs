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
using Xunit.Abstractions;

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
    private readonly ITestOutputHelper _output;

    public AccumulatedStepTapeReleaseTests(ITestOutputHelper output) => _output = output;

    /// <summary>Records, for every training forward, whether the tape recording it frees intermediates at last use.</summary>
    private sealed class TapeOptionsProbe : FeedForwardNeuralNetwork<float>
    {
        public TapeOptionsProbe(NeuralNetworkArchitecture<float> architecture)
            : base(architecture, optimizer: Adam(), lossFunction: new MeanSquaredErrorLoss<float>())
        {
        }

        // These tests observe the eager tape; a compiled accumulation plan would not record a tape per micro-batch.
        protected override bool SupportsFusedCompiledTraining => false;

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

    /// <summary>Records every training forward's output so a test can check, after the step, what the tape released.</summary>
    private sealed class OutputCapture : FeedForwardNeuralNetwork<float>
    {
        public OutputCapture(NeuralNetworkArchitecture<float> architecture)
            : base(architecture, optimizer: Adam(), lossFunction: new MeanSquaredErrorLoss<float>())
        {
        }

        // These tests observe the eager tape; a compiled accumulation plan would not record a tape per micro-batch.
        protected override bool SupportsFusedCompiledTraining => false;

        public List<Tensor<float>> Outputs { get; } = new();

        public override Tensor<float> ForwardForTraining(Tensor<float> input)
        {
            var output = base.ForwardForTraining(input);
            Outputs.Add(output);
            return output;
        }
    }

    /// <summary>Whether the engine released this tensor's device data (a last-use release marks it; GC never does).</summary>
    /// <remarks>
    /// Depends on AiDotNet.Tensors' internal <c>AiDotNet.Tensors.Helpers.HostSync.IsReleased(object)</c>, read by
    /// reflection. If that type or method is renamed this throws, so the test fails loudly instead of silently passing.
    /// </remarks>
    private static bool IsReleased(Tensor<float> tensor)
    {
        var hostSync = typeof(GradientTape<float>).Assembly.GetType("AiDotNet.Tensors.Helpers.HostSync")
            ?? throw new InvalidOperationException("AiDotNet.Tensors.Helpers.HostSync not found.");
        var isReleased = hostSync.GetMethod("IsReleased", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic,
                null, new[] { typeof(object) }, null)
            ?? throw new InvalidOperationException("HostSync.IsReleased(object) not found.");
        bool Released(object? key) => key is not null && isReleased.Invoke(null, new[] { key }) is true;
        return Released(tensor.DataVector) || Released(tensor.GetBackingArrayForCacheLookupUnsafe());
    }

    /// <summary>
    /// The regression guard on the device, independent of garbage-collection timing: during an accumulated step each
    /// micro-batch's backward releases that micro-batch's forward output at its last use, so once the step returns the
    /// engine has marked every micro-batch's prediction released. Before the fix the accumulation tapes did not opt in,
    /// so nothing was released and every prediction stayed allocated until a collection.
    /// </summary>
    [SkippableFact]
    public void AccumulatedStep_ReleasesEachMicroBatchsForwardOutputAtItsLastUse()
    {
        using var gpu = new DirectGpuTensorEngine();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        Skip.If(!gpu.IsGpuAvailable, "No DirectGpuTensorEngine available.");
        const int rows = 64, width = 128, inDim = 32, outDim = 16;
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            var network = new OutputCapture(Architecture(inDim, width, outDim));
            var microBatches = new List<(Tensor<float> Input, Tensor<float> Target)>();
            for (int m = 0; m < 4; m++) microBatches.Add((Random(rows, inDim, 20 + m), Random(rows, outDim, 40 + m)));

            // The graph's first backward run is a probe that frees nothing; later runs free at last use.
            for (int s = 0; s < 3; s++) network.TrainWithTapeAccumulated(microBatches);
            network.Outputs.Clear();

            network.TrainWithTapeAccumulated(microBatches);

            Assert.Equal(microBatches.Count, network.Outputs.Count);
            int released = 0;
            foreach (var output in network.Outputs) if (IsReleased(output)) released++;
            _output.WriteLine($"{released} of {network.Outputs.Count} micro-batch outputs released at last use");
            Assert.True(released == network.Outputs.Count,
                $"{released} of {network.Outputs.Count} micro-batch forward outputs were released at their last use; " +
                "the rest stay allocated until a garbage collection.");
        }
        finally { AiDotNetEngine.Current = previous; }
    }
}
