using System;
using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.PointCloud.Models;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// A network and its optimizer each have a gradient clip that is on by default at norm 1. The setting that was made
/// decides; a default on one side must not override it. Before, an optimizer with clipping switched off still trained
/// clipped at the network's default, and a norm of 5 on either side was cut to the other side's 1.
/// </summary>
[Collection("FusedTrainingSerial")]
public class GradientClipPrecedenceTests
{
    private const double LearningRate = 1e-6;

    // The network's setting, the optimizer's setting ("off" or a norm, null when left alone) and the norm the step's
    // gradient must have. A null result stands for the unclipped gradient. A norm of 1 in the network's options counts as
    // its default.
    [Theory]
    [InlineData(null, null, 1.0)]
    [InlineData(null, "off", null)]
    [InlineData(null, "5", 5.0)]
    [InlineData(5.0, null, 5.0)]
    [InlineData(0.0, null, null)]
    [InlineData(1.0, "off", null)]
    [InlineData(5.0, "3", 3.0)]
    [InlineData(3.0, "5", 3.0)]
    [InlineData(0.0, "5", 5.0)]
    [InlineData(5.0, "off", 5.0)]
    [InlineData(0.0, "off", null)]
    public void Train_ClipsAtTheNormThatWasSet(double? network, string? optimizer, double? expected)
    {
        foreach (bool compiled in new[] { false, true })
        {
            double unclipped = StepNorm(0.0, "off", compiled);
            Assert.True(unclipped > 50.0, $"the raw gradient norm {unclipped} is too small for the clips to bind");

            double actual = StepNorm(network, optimizer, compiled);

            double wanted = expected ?? unclipped;
            Assert.True(Math.Abs(actual - wanted) <= 1e-5 * wanted,
                $"compiled={compiled}: the step's gradient norm is {actual}, expected {wanted}");
        }
    }

    [Fact]
    public void Train_AppliesAStatedNetworkNormBeforeAValueClip()
    {
        var options = Sgd(null);
        options.GradientClippingMethod = GradientClippingMethod.ByValue;
        options.MaxGradientValue = 1e6;

        Assert.Equal(5.0, StepNorm(5.0, options, compiled: false), 4);
    }

    [Fact]
    public void Train_LeavesClippingToAValueClip_WhenTheNetworkStatesNone()
    {
        double unclipped = StepNorm(0.0, "off", compiled: false);
        var options = Sgd(null);
        options.GradientClippingMethod = GradientClippingMethod.ByValue;
        options.MaxGradientValue = 1e6;

        Assert.Equal(unclipped, StepNorm(null, options, compiled: false), 4);
    }

    // A text conditioner once marked its options' default of 1 as a norm that was set, which overrode the optimizer's clip.
    [Theory]
    [InlineData(null, null)]
    [InlineData(5.0, 5.0)]
    [InlineData(0.0, 0.0)]
    public void TextConditioner_StatesOnlyANormThatWasSet(double? norm, double? stated)
    {
        var options = new CLIPTextConditionerOptions { HiddenSize = 8, NumLayers = 1, NumHeads = 2 };
        if (norm is { } value) options.MaxGradNorm = value;

        using var conditioner = new CLIPTextConditioner<double>(ClipTokenizerFactory.CreateSimple(), options: options);

        Assert.Equal(norm ?? 1.0, conditioner.MaxGradNormValue);
        Assert.Equal(stated, conditioner.StatedMaxGradNorm);
    }

    [Fact]
    public void OptimizerOptions_CopiesAndSavedFilesKeepWhetherClippingWasSet()
    {
        var untouched = new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>();
        var chosen = new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxGradientNorm = 1.0 };

        Assert.False(untouched.GradientClippingStated);
        Assert.True(chosen.GradientClippingStated);
        Assert.False(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>(untouched).GradientClippingStated);
        Assert.True(new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>(chosen).GradientClippingStated);
        Assert.False(RoundTrip(untouched).GradientClippingStated);
        Assert.True(RoundTrip(chosen).GradientClippingStated);
    }

    [Fact]
    public void ARecipeThatStatesNoClipping_SwitchesItOff()
    {
        using var model = new PointNet<double>();

        var optimizer = Assert.IsType<AdamOptimizer<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model));

        var options = Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
        Assert.False(options.EnableGradientClipping);
        Assert.Equal(1e-3, options.InitialLearningRate, 12);
    }

    private static TOptions RoundTrip<TOptions>(TOptions options) where TOptions : class
    {
        return JsonConvert.DeserializeObject<TOptions>(JsonConvert.SerializeObject(options))
            ?? throw new InvalidOperationException("The options were not read back.");
    }

    private static StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> Sgd(string? clip)
    {
        var options = new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = LearningRate,
        };
        if (clip == "off") options.EnableGradientClipping = false;
        else if (clip is not null) options.MaxGradientNorm = double.Parse(clip, System.Globalization.CultureInfo.InvariantCulture);
        return options;
    }

    private static double StepNorm(double? network, string? optimizer, bool compiled) => StepNorm(network, Sgd(optimizer), compiled);

    /// <summary>The norm of the gradient one SGD step applied: the parameters' change divided by the learning rate.</summary>
    private static double StepNorm(
        double? network, StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> options, bool compiled)
    {
        var codec = TensorCodecOptions.Current;
        bool previous = codec.EnableCompilation;
        try
        {
            codec.EnableCompilation = compiled;
            var modelOptions = new FeedForwardNeuralNetworkOptions { Seed = 11 };
            if (network is { } norm) modelOptions.MaxGradNorm = norm;
            var architecture = new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1,
                layers: new List<ILayer<double>>
                {
                    new InputLayer<double>(3),
                    new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
                });
            using var model = new FeedForwardNeuralNetwork<double>(
                architecture,
                optimizer: new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null, options),
                lossFunction: new MeanSquaredErrorLoss<double>(), options: modelOptions);
            var x = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 1.0, 2.0, -1.0, 0.5, -3.0, 2.0 }));
            var y = new Tensor<double>(new[] { 2, 1 }, new Vector<double>(new[] { 100.0, -100.0 }));
            model.Predict(x);
            var before = model.GetParameters();

            model.Train(x, y);

            var after = model.GetParameters();
            double sum = 0.0;
            for (int i = 0; i < before.Length; i++)
            {
                double change = (before[i] - after[i]) / LearningRate;
                sum += change * change;
            }

            return Math.Sqrt(sum);
        }
        finally
        {
            codec.EnableCompilation = previous;
        }
    }
}
