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
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// The memory-bounded streaming step with mixed precision walks the backward twice on one tape: a first pass that
/// checks for overflow and measures the global gradient norm, and a second that applies the unscaled, clipped
/// gradients. A second walk is only possible on a tape that keeps its graph after the first one.
/// </summary>
public class StreamingMixedPrecisionStepTests
{
    private const int InDim = 8, Hidden = 16, OutDim = 4;

    private static FeedForwardNeuralNetwork<float> Network() => new(
        new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: InDim,
            outputSize: OutDim,
            layers: new List<ILayer<float>>
            {
                new InputLayer<float>(InDim),
                new DenseLayer<float>(outputSize: Hidden, activationFunction: new ReLUActivation<float>()),
                new DenseLayer<float>(outputSize: OutDim, activationFunction: new IdentityActivation<float>()),
            }),
        optimizer: new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                UseAdaptiveLearningRate = false,
                UseEarlyStopping = false,
                FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
            }),
        lossFunction: new MeanSquaredErrorLoss<float>());

    private static Tensor<float> Random(int rows, int cols, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var data = new float[rows * cols];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return new Tensor<float>(new[] { rows, cols }, new Vector<float>(data));
    }

    private static (Vector<float> Before, Vector<float> After, string? Route) OneStreamingStep(bool mixedPrecision)
    {
        var network = Network();
        var input = Random(4, InDim, 1);
        var target = Random(4, OutDim, 2);
        _ = network.Predict(input);
        network.SetParameters(InitialWeights(network.GetParameters().Length));
        network.StreamingTraining = StreamingTrainingMode.ForceOn;
        if (mixedPrecision) network.EnableMixedPrecision();
        var before = network.GetParameters().Clone();
        network.Train(input, target);
        return (before, network.GetParameters(), network.LastTrainingRoute);
    }

    private static Vector<float> InitialWeights(int count)
    {
        var rng = RandomHelper.CreateSeededRandom(3);
        var data = new float[count];
        for (int i = 0; i < count; i++) data[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.3);
        return new Vector<float>(data);
    }

    private static double MaxAbsDiff(Vector<float> a, Vector<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0.0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs((double)a[i] - b[i]));
        return max;
    }

    [Fact]
    public void StreamingMixedPrecisionStep_RunsBothBackwardPassesAndTracksTheFullPrecisionStep()
    {
        var full = OneStreamingStep(mixedPrecision: false);
        var mixed = OneStreamingStep(mixedPrecision: true);

        Assert.Equal("memory-bounded streaming (optimizer-in-backward)", mixed.Route);
        Assert.Equal(0.0, MaxAbsDiff(full.Before, mixed.Before));
        double moved = MaxAbsDiff(full.Before, full.After);
        double mixedMoved = MaxAbsDiff(mixed.Before, mixed.After);
        double drift = MaxAbsDiff(full.After, mixed.After);
        Assert.True(moved > 0.0, "The full-precision streaming step left every weight unchanged.");
        Assert.True(mixedMoved > moved / 2.0, $"The mixed-precision step moved the weights {mixedMoved:R}, the full-precision one {moved:R}.");
        Assert.True(drift < moved / 10.0,
            $"The mixed-precision step landed {drift:R} away from the full-precision step, which moved the weights {moved:R}.");
    }
}
