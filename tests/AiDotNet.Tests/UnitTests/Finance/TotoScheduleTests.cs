using System;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>Toto trains with a warmup, a long steady phase and a decay (Cohen et al. 2025, Table 6).</summary>
public class TotoScheduleTests
{
    private static TOTOOptions<double> Small(Action<TOTOOptions<double>>? change = null)
    {
        var options = new TOTOOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 4, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
            IntermediateSize = 16, DropoutRate = 0, Seed = 3,
        };
        change?.Invoke(options);
        return options;
    }

    private static ILearningRateScheduler Schedule(TOTOOptions<double> options)
    {
        var model = new TOTO<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 4), options);
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(model.TrainingOptimizer);
        return optimizer.LearningRateScheduler ?? throw new InvalidOperationException("Toto's optimizer has no schedule.");
    }

    // The rate of batch k (from 0) by the definition in the official code, whose step count is k + 1.
    private static double Published(int k, int warmup, int stable, int decay, double peak, double floor)
    {
        int step = k + 1;
        if (step < warmup) return floor + ((double)step / warmup * (peak - floor));
        if (step < warmup + stable) return peak;
        if (step >= warmup + stable + decay) return floor;
        double progress = (double)(step - warmup - stable) / decay;
        return floor + ((1 - Math.Sqrt(progress)) * (peak - floor));
    }

    [Theory]
    [InlineData(5, 7, 6)]
    [InlineData(2, 1, 4)]
    [InlineData(1, 3, 4)]
    [InlineData(4, 0, 3)]
    [InlineData(4, 3, 0)]
    public void EveryBatch_TrainsAtThePublishedRate(int warmup, int stable, int decay)
    {
        var schedule = Schedule(Small(o =>
        {
            o.WarmupSteps = warmup;
            o.StableSteps = stable;
            o.DecaySteps = decay;
            o.LearningRate = 0.01;
            o.MinLearningRate = 0.001;
        }));

        for (int k = 0; k < warmup + stable + decay + 3; k++)
        {
            Assert.Equal(Published(k, warmup, stable, decay, 0.01, 0.001), schedule.CurrentLearningRate, 12);
            schedule.Step();
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3000)]
    [InlineData(6783)]
    [InlineData(60000)]
    [InlineData(119037)]
    [InlineData(119038)]
    [InlineData(119039)]
    [InlineData(127000)]
    [InlineData(135000)]
    public void Defaults_FollowThePapersLengths(int k) =>
        Assert.Equal(Published(k, 6784, 112255, 15962, 0.0005, 1e-5), Schedule(Small()).GetLearningRateAtStep(k), 12);

    [Theory]
    [InlineData("LearningRate", 0.0)]
    [InlineData("LearningRate", double.NaN)]
    [InlineData("MinLearningRate", -1.0)]
    [InlineData("MinLearningRate", 1.0)]
    [InlineData("Beta1", 1.0)]
    [InlineData("Beta2", double.NaN)]
    [InlineData("WeightDecay", -0.1)]
    [InlineData("WarmupSteps", -1.0)]
    [InlineData("StableSteps", -1.0)]
    [InlineData("DecaySteps", -1.0)]
    [InlineData("StableSteps", 2147483647.0)]
    public void Validate_NamesTheSettingOutOfRange(string name, double value)
    {
        var options = Small();
        var property = typeof(TOTOOptions<double>).GetProperty(name) ?? throw new InvalidOperationException(name);
        property.SetValue(options, Convert.ChangeType(value, property.PropertyType));

        Assert.Equal(name, Assert.Throws<ArgumentOutOfRangeException>(options.Validate).ParamName);
    }
}
