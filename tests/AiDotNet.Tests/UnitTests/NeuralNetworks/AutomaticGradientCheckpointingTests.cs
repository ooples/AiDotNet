using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training.Memory;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Gradient checkpointing is decided per training step unless it is set explicitly: a model whose training footprint
/// fits keeps the uncheckpointed step (bit-identical to checkpointing switched off), and one that would not fit
/// checkpoints in sqrt(layers) segments (bit-identical to asking for that explicitly). Available memory is stubbed
/// through <c>NeuralNetworkBase.AvailableTrainingMemoryOverride</c>, so the class runs serially.
/// </summary>
/// <remarks>Tolerance against the plain step: the checkpointed step replays the same float32 operations, and only the
/// order a parameter's gradient contributions are summed in can differ, so 1e-5 relative over four Adam steps.</remarks>
[Collection("NonParallelIntegration")]
public sealed class AutomaticGradientCheckpointingTests
{
    private const int Width = 8;
    private const int Batch = 4;
    private const int HiddenLayers = 8;

    private static FeedForwardNeuralNetwork<float> Network()
    {
        var layers = new List<ILayer<float>>();
        for (int i = 0; i < HiddenLayers; i++)
            layers.Add(new DenseLayer<float>(Width, activationFunction: new TanhActivation<float>()));
        layers.Add(new DenseLayer<float>(2, activationFunction: new IdentityActivation<float>()));
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: Width,
            outputSize: 2,
            layers: layers)
        {
            RandomSeed = 17,
        };
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-2 });
        return new FeedForwardNeuralNetwork<float>(architecture, optimizer, new MeanSquaredErrorLoss<float>());
    }

    private static (Tensor<float> Input, Tensor<float> Target) Data()
    {
        var rng = RandomHelper.CreateSeededRandom(5);
        var input = new Tensor<float>([Batch, Width]);
        var target = new Tensor<float>([Batch, 2]);
        for (int i = 0; i < input.Length; i++) input.SetFlat(i, (float)(rng.NextDouble() * 2 - 1));
        for (int i = 0; i < target.Length; i++) target.SetFlat(i, (float)(rng.NextDouble() * 2 - 1));
        return (input, target);
    }

    /// <summary>A model and a copy with the same parameters, both materialized.</summary>
    private static (FeedForwardNeuralNetwork<float> A, FeedForwardNeuralNetwork<float> B, Tensor<float> Input, Tensor<float> Target) Pair()
    {
        var (input, target) = Data();
        var a = Network();
        var b = Network();
        a.SetTrainingMode(false);
        b.SetTrainingMode(false);
        _ = a.Predict(input);
        _ = b.Predict(input);
        b.SetParameters(a.GetParameters());
        a.SetTrainingMode(true);
        b.SetTrainingMode(true);
        return (a, b, input, target);
    }

    private static float[] TrainFourSteps(FeedForwardNeuralNetwork<float> network, Tensor<float> input, Tensor<float> target)
    {
        for (int step = 0; step < 4; step++) network.Train(input, target);
        return network.GetParameters().ToArray();
    }

    private static void WithAvailableMemory(double bytes, Action body)
    {
        var previous = NeuralNetworkBase<float>.AvailableTrainingMemoryOverride;
        NeuralNetworkBase<float>.AvailableTrainingMemoryOverride = () => bytes;
        try { body(); }
        finally { NeuralNetworkBase<float>.AvailableTrainingMemoryOverride = previous; }
    }

    [Fact]
    public void AModelThatFits_TrainsUncheckpointed_BitIdenticalToCheckpointingOff()
    {
        var (automatic, off, input, target) = Pair();
        off.DisableGradientCheckpointing();
        WithAvailableMemory(1e15, () =>
        {
            var a = TrainFourSteps(automatic, input, target);
            Assert.False(automatic.IsGradientCheckpointingEnabled);
            Assert.Equal(TrainFourSteps(off, input, target), a);
        });
    }

    [Fact]
    public void AModelThatDoesNotFit_Checkpoints_BitIdenticalToExplicitSqrtSegments_AndCloseToPlain()
    {
        var (automatic, explicitCheckpointing, input, target) = Pair();
        var (_, plain, _, _) = Pair();
        plain.SetParameters(automatic.GetParameters());
        explicitCheckpointing.EnableGradientCheckpointing(segmentSize: 0);
        plain.DisableGradientCheckpointing();

        // One byte available: no model's footprint fits.
        WithAvailableMemory(1, () =>
        {
            var a = TrainFourSteps(automatic, input, target);
            Assert.True(automatic.IsGradientCheckpointingEnabled, "the step should have checkpointed");
            Assert.Equal(TrainFourSteps(explicitCheckpointing, input, target), a);
            var p = TrainFourSteps(plain, input, target);
            Assert.False(plain.IsGradientCheckpointingEnabled);
            for (int i = 0; i < p.Length; i++)
                Assert.True(Math.Abs(p[i] - a[i]) <= 1e-5f * Math.Max(1f, Math.Abs(p[i])),
                    $"parameter {i}: plain {p[i]:R}, automatic {a[i]:R}");
        });
    }

    [Fact]
    public void TheFootprintIncludesTheBatchActivations()
    {
        var (network, _, input, _) = Pair();
        double one = network.EstimateTrainingStepFootprintBytes(1);
        double many = network.EstimateTrainingStepFootprintBytes(1000);
        Assert.True(one >= network.ParameterCount * 4.0 * 4.0, $"weights, gradients and Adam moments: {one}");
        // Nine layers of per-sample outputs (eight of width 8, one of 2) in float32, for 999 more samples.
        Assert.Equal((HiddenLayers * Width + 2) * 4.0 * 999, many - one, 6);
        _ = input;
    }

    [Fact]
    public void ExplicitlyOff_StaysOffUnderMemoryPressure()
    {
        var (network, _, input, target) = Pair();
        network.DisableGradientCheckpointing();
        WithAvailableMemory(1, () =>
        {
            network.Train(input, target);
            Assert.False(network.IsGradientCheckpointingEnabled);
        });
    }

    [Theory]
    [InlineData(GradientCheckpointingMode.Never, false)]
    [InlineData(GradientCheckpointingMode.Always, true)]
    public void AMemoryManagerSetDirectly_IsExplicit_EvenWhenItSaysNever(GradientCheckpointingMode configured, bool checkpoints)
    {
        var (network, _, input, target) = Pair();
        network.EnableMemoryManagement(new TrainingMemoryConfig { CheckpointingMode = configured });
        WithAvailableMemory(1, () =>
        {
            network.Train(input, target);
            Assert.Equal(checkpoints, network.IsGradientCheckpointingEnabled);
        });
    }

    [Fact]
    public void AnAutomaticDecisionAfterAFusedPlanCommitted_KeepsThePlan_InsteadOfThrowing()
    {
        var (pressured, roomy, input, target) = Pair();
        float[] expected = Array.Empty<float>();
        WithAvailableMemory(1e15, () =>
        {
            pressured.Train(input, target);
            pressured.Train(input, target);
            expected = TrainFourSteps(roomy, input, target);
        });
        Assert.True(pressured.FusedSession.IsCommitted, "the precondition: the first steps committed a fused plan");

        // Memory pressure arrives after the commit. The automatic rule keeps the segmentation the plan was traced with
        // (none) rather than reporting its own choice as a configuration change, and the trajectory continues.
        WithAvailableMemory(1, () =>
        {
            pressured.Train(input, target);
            pressured.Train(input, target);
            Assert.False(pressured.IsGradientCheckpointingEnabled);
        });
        Assert.Equal(expected, pressured.GetParameters().ToArray());
    }

    [Theory]
    [InlineData(GradientCheckpointingMode.Automatic, true)]
    [InlineData(GradientCheckpointingMode.Never, false)]
    [InlineData(GradientCheckpointingMode.Always, true)]
    public async Task TheBuildersMemoryConfiguration_AutomaticByDefault_NeverAndAlwaysAreExplicit(GradientCheckpointingMode configured, bool checkpointsUnderPressure)
    {
        var (network, _, input, target) = Pair();
        var (x, y) = (input, target);
        await Task.Yield();
        var previous = NeuralNetworkBase<float>.AvailableTrainingMemoryOverride;
        NeuralNetworkBase<float>.AvailableTrainingMemoryOverride = () => 1;
        try
        {
            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(network)
                .ConfigureMemoryManagement(new TrainingMemoryConfig { CheckpointingMode = configured })
                .BuildAsync(x, y);
            Assert.Equal(checkpointsUnderPressure, network.IsGradientCheckpointingEnabled);
        }
        finally
        {
            NeuralNetworkBase<float>.AvailableTrainingMemoryOverride = previous;
        }
    }

    [Fact]
    public void TheShippedBooleanProperty_ReadsAlwaysAndSetsAlwaysOrNever()
    {
        var config = new TrainingMemoryConfig();
        Assert.Equal(GradientCheckpointingMode.Automatic, config.CheckpointingMode);
        Assert.False(config.UseGradientCheckpointing);
        config.UseGradientCheckpointing = true;
        Assert.Equal(GradientCheckpointingMode.Always, config.CheckpointingMode);
        Assert.True(config.UseGradientCheckpointing);
        config.UseGradientCheckpointing = false;
        Assert.Equal(GradientCheckpointingMode.Never, config.CheckpointingMode);
    }
}
