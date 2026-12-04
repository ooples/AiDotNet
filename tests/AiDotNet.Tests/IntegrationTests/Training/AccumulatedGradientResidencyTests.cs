using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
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
using AiDotNet.Tensors.Engines.Diagnostics;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// An eager accumulated step on a GPU engine kept its running per-parameter sums in pinned host tensors, so every
/// later micro-batch's add, the final 1/tokens scale, the last micro-batch's add, and gradient clipping each
/// downloaded the sum, ran on the host, and uploaded it again. The sums must stay on the device, and the trained
/// weights must still match the CPU engine.
/// </summary>
[Collection("NonParallelIntegration")]
public class AccumulatedGradientResidencyTests
{
    private sealed class EagerNetwork : FeedForwardNeuralNetwork<float>
    {
        public EagerNetwork(NeuralNetworkArchitecture<float> architecture, IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
            : base(architecture, optimizer: optimizer, lossFunction: new MeanSquaredErrorLoss<float>(), options: new FeedForwardNeuralNetworkOptions { Seed = 17 })
        {
        }

        protected override bool SupportsFusedCompiledTraining => false;
    }

    private static EagerNetwork Model()
    {
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            MaxIterations = 1000,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            EnableGradientClipping = false,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
        });
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(4),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 1, layers: layers);
        return new EagerNetwork(arch, optimizer);
    }

    private static List<(Tensor<float> Input, Tensor<float> Target)> Group(int step)
    {
        var rng = new Random(1000 + step);
        var group = new List<(Tensor<float> Input, Tensor<float> Target)>();
        foreach (int r in new[] { 3, 3, 3, 2 })
        {
            var x = new Tensor<float>(new[] { r, 4 });
            var y = new Tensor<float>(new[] { r, 1 });
            for (int i = 0; i < r; i++)
            {
                double sum = 0;
                for (int j = 0; j < 4; j++)
                {
                    double v = rng.NextDouble() * 2 - 1;
                    x[i, j] = (float)v;
                    sum += (j + 1) * v;
                }
                y[i, 0] = (float)Math.Sin(sum);
            }
            group.Add((x, y));
        }
        return group;
    }

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Eager_accumulated_step_on_the_gpu_keeps_its_gradient_sums_on_the_device()
    {
        const int Steps = 4;
        var cpuPrevious = AiDotNetEngine.Current;
        Vector<float> expected;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            var cpu = Model();
            for (int s = 0; s < Steps; s++) cpu.TrainWithTapeAccumulated(Group(s));
            expected = cpu.GetParameters();
        }
        finally { AiDotNetEngine.Current = cpuPrevious; }

        using var gpu = new DirectGpuTensorEngine();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpuTensorEngine available.");
        var previous = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var model = Model();
            for (int s = 0; s < Steps - 1; s++) model.TrainWithTapeAccumulated(Group(s));

            using (var scope = GpuResidencyScope.Begin(captureOperations: true))
            {
                model.TrainWithTapeAccumulated(Group(Steps - 1));
                var inPlaceCrossings = scope.Events
                    .Where(e => e.Kind != GpuTransferKind.Synchronize
                        && e.Operation is not null && e.Operation.Contains("InPlace"))
                    .ToList();
                Assert.True(inPlaceCrossings.Count == 0,
                    $"The accumulated step moved its gradient sums across the bus {inPlaceCrossings.Count} time(s):\n"
                    + string.Join("\n", inPlaceCrossings));
            }

            var actual = model.GetParameters();
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4f * Math.Max(1f, Math.Abs(expected[i])),
                    $"weight[{i}]: gpu {actual[i]} vs cpu {expected[i]}");
        }
        finally { AiDotNetEngine.Current = previous; }
    }
}
