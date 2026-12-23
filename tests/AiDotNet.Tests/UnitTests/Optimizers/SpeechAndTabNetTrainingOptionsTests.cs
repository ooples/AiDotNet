using System;
using AiDotNet.Enums;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.Classic;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// The speech models and TabNet, given no optimizer, train with the rate, decay and schedule set in their options.
/// </summary>
public class SpeechAndTabNetTrainingOptionsTests
{
    [Fact]
    public void SpeechOptions_KnowWhetherARateWasSet_AlsoInACopy()
    {
        var unset = new FastSpeechOptions(new FastSpeechOptions());
        Assert.Null(unset.SetLearningRate);
        Assert.Null(unset.SetWeightDecay);
        Assert.Null(unset.SetNoamSchedule(4000));
        Assert.Equal(1e-4, unset.LearningRate);
        Assert.Equal(0.01, unset.WeightDecay);

        // Also a value equal to the default counts as set.
        var set = new FastSpeechOptions(new FastSpeechOptions { LearningRate = 1e-4, WeightDecay = 0.01 });
        Assert.Equal(1e-4, set.SetLearningRate);
        Assert.Equal(0.01, set.SetWeightDecay);
    }

    [Fact]
    public void ARateSetUnderANoamSchedule_IsItsPeak()
    {
        const int Warmup = 40;
        var schedule = new FastSpeechOptions { LearningRate = 3e-3 }.SetNoamSchedule(Warmup)
            ?? throw new InvalidOperationException("No schedule was built.");
        double peak = 0.0;
        for (int step = 0; step < 3 * Warmup; step++) peak = Math.Max(peak, schedule.Step());
        Assert.Equal(3e-3, peak, 12);
    }

    [Fact]
    public void TabNet_TrainsWithTheRateAndDecayOfItsOptions()
    {
        TabNetNetwork<double> Build(TabNetOptions<double>? options) => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 1), options);
        GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>> Options(TabNetNetwork<double> model)
            => Assert.IsAssignableFrom<GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
                model.ResolveTrainingOptimizer().GetOptions());

        Assert.Equal(0.02, Options(Build(null)).InitialLearningRate);

        var set = Options(Build(new TabNetOptions<double> { LearningRate = 0.005, LearningRateDecayRate = 0.5, LearningRateDecaySteps = 2 }));
        Assert.Equal(0.005, set.InitialLearningRate);
        var schedule = Assert.IsType<ExponentialLRScheduler>(set.LearningRateScheduler);
        // Halved over two steps, smoothly: 0.005 * 0.5^(step / 2), as the authors' tf.train.exponential_decay.
        foreach (double expected in new[] { 0.0035355339059327377, 0.0025, 0.0017677669529663688, 0.00125 })
            Assert.Equal(expected, schedule.Step(), 12);
    }
}
