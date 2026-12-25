using System;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// An optimizer handed to a network's constructor clips as its options say when the network trains through
/// <c>Train</c>. The network clips at norm 1 unless told otherwise, and that default used to override every looser
/// setting: <c>MaxGradientNorm</c> 5 and clipping switched off both trained at norm 1. One plain SGD step moves the
/// weights by the learning rate times the gradient it was given, so the move shows the norm that was applied.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class ConstructorOptimizerClippingTests
{
    private const double LearningRate = 1e-6;
    private const double Tolerance = 1e-4;

    [Theory]
    [InlineData("feed-forward", true, StreamingTrainingMode.ForceOff)]
    [InlineData("feed-forward", false, StreamingTrainingMode.ForceOff)]
    [InlineData("feed-forward", false, StreamingTrainingMode.ForceOn)]
    [InlineData("MOMENT", true, StreamingTrainingMode.ForceOff)]
    [InlineData("MOMENT", false, StreamingTrainingMode.ForceOff)]
    public void Train_ClipsAtTheNormTheOptimizerStates(string model, bool compile, StreamingTrainingMode streaming)
    {
        double Applied(Action<StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>> configure)
            => AppliedNorm(model, configure, compile, streaming);

        double unclipped = Applied(o => o.EnableGradientClipping = false);
        Assert.True(unclipped > 10.0, $"The gradient's norm {unclipped:R} is too small for a clip at 5 to act.");
        AssertClose(unclipped, Applied(o => o.MaxGradientNorm = 1e9));

        // Looser than the network's default, equal to it, and tighter.
        AssertClose(5.0, Applied(o => o.MaxGradientNorm = 5.0));
        AssertClose(1.0, Applied(o => o.MaxGradientNorm = 1.0));
        AssertClose(0.1, Applied(o => o.MaxGradientNorm = 0.1));

        // Options that say nothing about clipping keep clipping at 1.
        AssertClose(1.0, Applied(_ => { }));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Train_KeepsATighterNormTheNetworkStates(bool compile)
    {
        // Both limits were chosen, so the smaller one holds.
        AssertClose(0.5, AppliedNorm("feed-forward", o => o.MaxGradientNorm = 5.0, compile,
            StreamingTrainingMode.ForceOff, networkNorm: 0.5));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Train_KeepsTheOptimizersNorm_AfterTheOptimizerIsAttachedToTheNetwork(bool compile)
    {
        AssertClose(5.0, AppliedNorm("feed-forward", o => o.MaxGradientNorm = 5.0, compile,
            StreamingTrainingMode.ForceOff, attach: true));
    }

    private static void AssertClose(double expected, double actual)
        => Assert.True(Math.Abs(actual - expected) <= Tolerance * expected, $"expected norm {expected:R}, applied {actual:R}");

    private static double AppliedNorm(
        string model,
        Action<StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>> configure,
        bool compile, StreamingTrainingMode streaming, double? networkNorm = null, bool attach = false)
    {
        var originalOptions = TensorCodecOptions.Current;
        var originalEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });

            var options = new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = LearningRate,
                UseAdaptiveLearningRate = false,
            };
            configure(options);
            var optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 12, outputSize: 1);

            bool forecaster = model == "MOMENT";
            var networkOptions = new FeedForwardNeuralNetworkOptions { Seed = 7 };
            if (networkNorm is { } norm) networkOptions.MaxGradNorm = norm;
            using NeuralNetworkBase<double> network = forecaster
                ? new MOMENT<double>(architecture, optimizer: optimizer, options: new MOMENTOptions<double>
                {
                    ContextLength = 12, ForecastHorizon = 1, PatchLength = 4, HiddenDimension = 16, NumLayers = 1,
                    NumHeads = 2, IntermediateSize = 32, DropoutRate = 0.0, NumFeatures = 1, Seed = 7,
                })
                : new FeedForwardNeuralNetwork<double>(architecture, optimizer: optimizer, options: networkOptions);
            network.StreamingTraining = streaming;
            if (attach) optimizer.SetModel(network);

            const int rows = 8;
            var input = new Tensor<double>(forecaster ? new[] { rows, 12, 1 } : new[] { rows, 12 });
            var target = new Tensor<double>(new[] { rows, 1 });
            for (int i = 0; i < input.Length; i++) input.SetFlat(i, 50.0 + 20.0 * Math.Sin(1.7 * i));
            for (int i = 0; i < rows; i++) target.SetFlat(i, 300.0 + 10.0 * i);

            network.Predict(input);
            var before = network.GetParameters().ToArray();
            network.Train(input, target);
            var after = network.GetParameters().ToArray();

            double squared = 0.0;
            for (int i = 0; i < before.Length; i++)
                squared += (after[i] - before[i]) * (after[i] - before[i]);
            return Math.Sqrt(squared) / LearningRate;
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
            AiDotNetEngine.Current = originalEngine;
        }
    }
}
