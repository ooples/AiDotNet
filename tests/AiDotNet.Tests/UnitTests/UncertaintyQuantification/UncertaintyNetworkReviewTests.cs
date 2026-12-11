using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;
using AiDotNet.UncertaintyQuantification.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.UncertaintyQuantification;

/// <summary>
/// Review findings on the Monte Carlo networks (#2846): the encoder boundary over the architecture's own dropout
/// layers, the Bayesian encoder split after a mode change, a rejected EncoderLayerCount, and MC dropout's draw counter.
/// </summary>
public class UncertaintyNetworkReviewTests
{
    private static Tensor<double> Input()
    {
        var input = new Tensor<double>(new[] { 3, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i % 7) - 0.3;
        return input;
    }

    private static NeuralNetworkArchitecture<double> Architecture(List<ILayer<double>> layers) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2, layers: layers);

    [Fact]
    public void McDropout_EncoderBoundary_KeepsTheArchitecturesOwnEncoderDropoutDeterministic()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(8, (IActivationFunction<double>?)null),
            new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
            new MCDropoutLayer<double>(0.5, randomSeed: 3),
            new DenseLayer<double>(2, (IActivationFunction<double>?)null),
        };
        var model = new MCDropoutNeuralNetwork<double>(Architecture(layers),
            new MCDropoutNeuralNetworkOptions { EncoderLayerCount = 3, NumSamples = 8, Seed = 1 });

        // The only dropout layer sits inside the encoder, so every sample is the same pass.
        var result = model.PredictWithUncertainty(Input());
        Assert.All(result.Variance!.ToArray(), v => Assert.Equal(0.0, v, 12));
    }

    [Fact]
    public void Bayesian_RejectedEncoderLayerCount_LeavesTheArchitectureFreeForACorrectedModel()
    {
        var layers = new List<ILayer<double>>
        {
            new BayesianDenseLayer<double>(4, 8, randomSeed: 1),
            new BayesianDenseLayer<double>(8, 2, randomSeed: 2),
        };
        var architecture = Architecture(layers);

        Assert.Throws<ArgumentOutOfRangeException>(() => new BayesianNeuralNetwork<double>(architecture,
            new BayesianNeuralNetworkOptions { EncoderLayerCount = 3 }));
        var corrected = new BayesianNeuralNetwork<double>(architecture,
            new BayesianNeuralNetworkOptions { EncoderLayerCount = 1, NumSamples = 4, Seed = 1 });
        Assert.Equal(2, corrected.Layers.Count);
    }

    [Fact]
    public void Bayesian_EncoderSplit_IsReappliedToLayersInstalledLater()
    {
        var model = new BayesianNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 4, outputSize: 2),
            new BayesianNeuralNetworkOptions { EncoderLayerCount = 1, NumSamples = 4, Seed = 1 });
        var encoder = Assert.IsType<BayesianDenseLayer<double>>(model.Layers[0]);
        encoder.UsePosteriorMeanOnly = false; // as a freshly restored layer would be

        model.SetTrainingMode(false);

        Assert.True(encoder.UsePosteriorMeanOnly);
        Assert.All(model.Layers.Skip(1).OfType<BayesianDenseLayer<double>>(), l => Assert.False(l.UsePosteriorMeanOnly));
    }

    [Fact]
    public void McDropoutLayer_DrawCounter_IsCheckpointable()
    {
        var layer = new MCDropoutLayer<double>(0.5, randomSeed: 4);
        Assert.Equal(0L, layer.StochasticDrawCounter);
        layer.SetTrainingMode(true);
        var x = new Tensor<double>(new[] { 2, 6 });
        for (int i = 0; i < x.Length; i++) x[i] = 1.0;
        var first = layer.Forward(x).ToArray();
        Assert.Equal(1L, layer.StochasticDrawCounter);

        // Restoring the counter replays the mask the run drew at that point.
        layer.StochasticDrawCounter = 0L;
        Assert.Equal(first, layer.Forward(x).ToArray());
    }
}
