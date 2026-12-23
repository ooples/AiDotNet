using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// The deep Q-network's options do not limit the gradient's norm by default (Mnih et al., 2015): their
/// <c>MaxGradNorm</c> is 0, which has to mean "no limit" on every path that reads the inherited property.
/// </summary>
public class DeepQNetworkGradientLimitTests
{
    private const int Inputs = 4, Actions = 2, Rows = 3;

    private static NeuralNetworkArchitecture<double> Architecture()
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: Actions) { RandomSeed = 7 };

    private static double[] Weights(double limit, bool compile, int steps)
    {
        var optimizer = new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1e-5, UseAdaptiveLearningRate = false, EnableGradientClipping = false,
                RegularizationOptions = new RegularizationOptions { Type = RegularizationType.None },
            });
        using var network = new DeepQNetwork<double>(
            Architecture(), new MeanSquaredErrorLoss<double>(), new DeepQNetworkOptions { MaxGradNorm = limit, Seed = 7 }, optimizer);
        var states = new Tensor<double>([Rows, Inputs], new Vector<double>(Enumerable.Range(0, Rows * Inputs).Select(i => Math.Sin(i + 1.0)).ToArray()));
        var targets = new Tensor<double>([Rows, Actions], new Vector<double>(Enumerable.Range(0, Rows * Actions).Select(i => 50.0 * Math.Cos(i)).ToArray()));
        _ = network.Predict(states);

        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            for (int i = 0; i < steps; i++) network.Train(states, targets);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }

        return network.GetParameters().ToArray();
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AZeroLimit_TrainsLikeALimitNoGradientReaches(bool compile)
    {
        var start = Weights(0.0, compile, steps: 0);
        var none = Weights(new DeepQNetworkOptions().MaxGradNorm, compile, steps: 4);

        Assert.NotEqual(start, none);
        Assert.Equal(Weights(1e12, compile, steps: 4), none);
        Assert.NotEqual(Weights(1.0, compile, steps: 4), none);
    }

    /// <summary>The clipping helpers derived networks call leave the gradient alone too.</summary>
    [Theory]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    public void ClippingHelper_WithoutALimit_KeepsTheGradient(double limit)
    {
        using var network = new HelperNetwork(limit);
        double[] gradient = [3.0, -4.0];

        Assert.Equal(gradient, network.Clip(gradient));
    }

    [Fact]
    public void ClippingHelper_WithALimit_ScalesTheGradientToIt()
    {
        using var network = new HelperNetwork(1.0);
        var clipped = network.Clip([3.0, -4.0]);

        Assert.Equal(0.6, clipped[0], 12);
        Assert.Equal(-0.8, clipped[1], 12);
    }

    [Fact]
    public void Options_DoNotLimitTheNormByDefault_AndCopiesKeepTheLimit()
    {
        Assert.Equal(0.0, new DeepQNetworkOptions().MaxGradNorm);
        Assert.Equal(2.5, new DeepQNetworkOptions(new DeepQNetworkOptions { MaxGradNorm = 2.5 }).MaxGradNorm);
    }

    private sealed class HelperNetwork(double limit) : NeuralNetwork<double>(
        Architecture(), options: new NeuralNetworkDefaultOptions { MaxGradNorm = limit })
    {
        internal double[] Clip(double[] gradient) => ClipGradient(new Vector<double>(gradient)).ToArray();
    }
}
