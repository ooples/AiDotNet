using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Training;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

public class RmsPropTapeUpdateTests
{
    [Fact]
    public async Task CenteredMomentumStep_MatchesGravesEquationsForTwoSteps()
    {
        await Task.Yield();

        var options = new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            // The expected values are the update rule on the raw gradient; the default norm clip is not part of it.
            EnableGradientClipping = false,
            InitialLearningRate = 0.1,
            Decay = 0.5,
            InitialMomentum = 0.9,
            UseAdaptiveMomentum = false,
            UseAdaptiveLearningRate = false,
            Epsilon = 0.01,
            Centered = true
        };
        var optimizer = new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        var parameter = Tensor(1.0);

        Step(optimizer, parameter, 2.0);
        Assert.Equal(0.8009925619580022, parameter[0], 12);

        Step(optimizer, parameter, 4.0);
        Assert.Equal(0.3811141615486657, parameter[0], 12);
    }

    [Fact]
    public async Task Reset_ClearsCenteredAveragesAndVelocity()
    {
        await Task.Yield();

        var options = new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            // The expected values are the update rule on the raw gradient; the default norm clip is not part of it.
            EnableGradientClipping = false,
            InitialLearningRate = 0.1,
            Decay = 0.5,
            InitialMomentum = 0.9,
            UseAdaptiveMomentum = false,
            UseAdaptiveLearningRate = false,
            Epsilon = 0.01,
            Centered = true
        };
        var optimizer = new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        var parameter = Tensor(1.0);

        Step(optimizer, parameter, 2.0);
        Step(optimizer, parameter, 4.0);
        optimizer.Reset();
        parameter[0] = 1.0;
        Step(optimizer, parameter, 2.0);

        Assert.Equal(0.8009925619580022, parameter[0], 12);
    }

    [Fact]
    public async Task UncenteredTapeStep_PreservesLegacyMomentumFreeBehavior()
    {
        await Task.Yield();

        var options = new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            // The expected values are the update rule on the raw gradient; the default norm clip is not part of it.
            EnableGradientClipping = false,
            InitialLearningRate = 0.1,
            Decay = 0.5,
            Epsilon = 0.01,
            Centered = false
        };
        var optimizer = new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        var parameter = Tensor(1.0);

        Step(optimizer, parameter, 2.0);
        Assert.Equal(0.8595716223438077, parameter[0], 12);

        Step(optimizer, parameter, 4.0);
        Assert.Equal(0.7266812568953027, parameter[0], 12);

        Assert.Equal(0.0, options.InitialMomentum);
        Assert.False(options.UseAdaptiveMomentum);
        Assert.False(options.Centered);
    }

    /// <summary>
    /// Expected values from torch 2.16.0, torch.optim.RMSprop(lr=.1, alpha=.5, eps=.01) on float64 parameters [1, -2]:
    /// gradients [2, .3], [4, -.1], [-1, .2] at learning rates .1, .05, .025.
    /// </summary>
    [Theory]
    [InlineData(false, 0.0, 0.8042570021183041, -2.1324300036798878)]
    [InlineData(false, 0.9, 0.682727153471725, -2.2077569071919183)]
    [InlineData(true, 0.0, 0.6939103183181041, -2.1909626304341705)]
    [InlineData(true, 0.9, 0.5107556665299913, -2.300370585215048)]
    public async Task PyTorchFormula_MatchesTorchWhileTheLearningRateChanges(
        bool centered, double momentum, double first, double second)
    {
        await Task.Yield();
        var optimizer = new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                EnableGradientClipping = false,
                UseAdaptiveLearningRate = false,
                InitialLearningRate = 0.1,
                LearningRateScheduler = new ExponentialLRScheduler(0.1, 0.5),
                SchedulerStepMode = SchedulerStepMode.StepPerEpoch,   // stepped by hand below
                Decay = 0.5,
                Epsilon = 0.01,
                Centered = centered,
                Momentum = momentum,
                UsePyTorchFormula = true,
            });
        var parameter = new Tensor<double>(new[] { 1.0, -2.0 }, new[] { 2 });
        foreach (var gradient in new[] { new[] { 2.0, 0.3 }, new[] { 4.0, -0.1 }, new[] { -1.0, 0.2 } })
        {
            optimizer.Step(new TapeStepContext<double>(
                [parameter],
                new Dictionary<Tensor<double>, Tensor<double>> { [parameter] = new Tensor<double>(gradient, new[] { 2 }) },
                0.0));
            optimizer.StepScheduler();
        }

        Assert.Equal(first, parameter[0], 12);
        Assert.Equal(second, parameter[1], 12);
    }

    [Theory]
    [InlineData(true, 0.0, false, "EpsilonInsideRoot")]
    [InlineData(false, 0.9, false, "InitialMomentum")]
    [InlineData(false, 0.0, true, "VelocityIncludesLearningRate")]
    public async Task PyTorchFormula_RefusesSettingsPyTorchDoesNotHave(bool insideRoot, double initialMomentum, bool classic, string setting)
    {
        await Task.Yield();
        var error = Assert.Throws<ArgumentException>(() =>
            new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    UsePyTorchFormula = true, EpsilonInsideRoot = insideRoot, InitialMomentum = initialMomentum,
                    VelocityIncludesLearningRate = classic,
                }));
        Assert.Contains("UsePyTorchFormula", error.Message);
        Assert.Contains(setting, error.Message);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StreamingRmsProp_UsesTheConfiguredMomentumAndVelocityForm(bool classic)
    {
        var optimizer = new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.1, Decay = 0.5, Epsilon = 0.01, Momentum = 0.9,
                UsePyTorchFormula = !classic, VelocityIncludesLearningRate = classic, EpsilonInsideRoot = classic,
            });
        var actual = StreamingOptimizerResolver<double>.Create(optimizer, false, 0.1, 0.0);
        var expected = new StreamingRmsProp8Bit<double>(0.1, 0.5, 0.01, 0.9, classic, classic);
        var a = Tensor(1.0);
        var b = Tensor(1.0);
        foreach (double rate in new[] { 0.1, 0.05, 0.025 })
        {
            ((IStreamingOptimizerLearningRate)actual).SetLearningRate(rate);
            ((IStreamingOptimizerLearningRate)expected).SetLearningRate(rate);
            actual.BeginStep();
            expected.BeginStep();
            actual.Apply(a, Tensor(2.0));
            expected.Apply(b, Tensor(2.0));
            Assert.Equal(b[0], a[0], 12);
        }
    }

    private static void Step(
        RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>> optimizer,
        Tensor<double> parameter,
        double gradientValue)
    {
        var gradient = Tensor(gradientValue);
        optimizer.Step(new TapeStepContext<double>(
            [parameter],
            new Dictionary<Tensor<double>, Tensor<double>> { [parameter] = gradient },
            0.0));
    }

    private static Tensor<double> Tensor(double value)
    {
        var tensor = new Tensor<double>([1]);
        tensor[0] = value;
        return tensor;
    }
}
