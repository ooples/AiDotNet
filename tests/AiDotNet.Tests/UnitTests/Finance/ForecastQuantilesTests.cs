using System;
using System.Linq;
using AiDotNet.Distributions;
using AiDotNet.Finance.Forecasting;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>The parts shared by the forecasters with a published probabilistic method, against hand-computed values.</summary>
public class ForecastQuantilesTests
{
    private static Tensor<double> Of(int[] shape, params double[] values) => new(shape, new Vector<double>(values));

    [Fact]
    public void EvenLevels_NineAreTheDeciles()
    {
        var levels = ForecastQuantiles<double>.EvenLevels(9);
        for (int k = 0; k < 9; k++) Assert.Equal(0.1 * (k + 1), levels[k], 12);
    }

    [Fact]
    public void PinballLoss_MatchesTheHandComputation()
    {
        // Targets 3 and 0; the levels 0.1 and 0.9 predict (1, 5) and (2, -4).
        var loss = ForecastQuantiles<double>.PinballLoss(
            Of(new[] { 1, 2, 2 }, 1, 5, 2, -4), Of(new[] { 1, 2 }, 3, 0), new[] { 0.1, 0.9 });
        Assert.Equal(new[] { 1, 2, 2 }, loss.Shape.ToArray());
        var expected = new[] { 0.1 * 2, 0.1 * 2, 0.9 * 2, 0.9 * 4 };
        for (int i = 0; i < 4; i++) Assert.Equal(expected[i], loss.ToArray()[i], 12);
    }

    [Fact]
    public void PinballLoss_RejectsMismatchedShapes()
        => Assert.Throws<ArgumentException>(() => ForecastQuantiles<double>.PinballLoss(
            Of(new[] { 1, 3 }, 1, 2, 3), Of(new[] { 2 }, 1, 2), new[] { 0.1, 0.5, 0.9 }));

    [Fact]
    public void StudentTLogDensity_MatchesTheDistributionAndIsDifferentiable()
    {
        double[] values = { -1.5, 0.2, 4 }, df = { 2.5, 5, 30 }, location = { 0, 1, 2 }, scale = { 1, 0.5, 3 };
        int[] shape = { 3 };
        var parameters = new[] { Of(shape, location), Of(shape, scale), Of(shape, df) };
        using var tape = new GradientTape<double>();
        var density = ForecastQuantiles<double>.StudentTLogDensity(Of(shape, values), parameters[2], parameters[0], parameters[1]);
        var gradients = tape.ComputeGradients(AiDotNetEngine.Current.ReduceSum(density, null, keepDims: false), parameters);

        for (int i = 0; i < 3; i++)
        {
            var reference = new StudentTDistribution<double>(location[i], scale[i], df[i]);
            Assert.Equal(reference.LogPdf(values[i]), density.ToArray()[i], 8);
            var expected = reference.GradLogPdf(values[i]);
            for (int p = 0; p < 3; p++) Assert.Equal(expected[p], gradients[parameters[p]].ToArray()[i], 7);
        }
    }

    [Fact]
    public void LogDensities_MatchTheDistributions()
    {
        int[] shape = { 1 };
        Tensor<double> One(double x) => Of(shape, x);
        Assert.Equal(new NormalDistribution<double>(1, 4).LogPdf(2.5),
            ForecastQuantiles<double>.NormalLogDensity(One(2.5), One(1), One(2)).ToArray()[0], 10);
        Assert.Equal(new LogNormalDistribution<double>(0.3, 0.7).LogPdf(2.5),
            ForecastQuantiles<double>.LogNormalLogDensity(One(2.5), One(0.3), One(0.7)).ToArray()[0], 10);

        // Three successes with r = 2 and p = 0.25: (4 choose 3) x 0.75^2 x 0.25^3.
        double logit = Math.Log(0.25 / 0.75);
        Assert.Equal(Math.Log(4 * 0.75 * 0.75 * Math.Pow(0.25, 3)),
            ForecastQuantiles<double>.NegativeBinomialLogProbability(One(3), One(2), One(logit)).ToArray()[0], 8);
        Assert.Equal(2 * Math.Log(0.75),
            ForecastQuantiles<double>.NegativeBinomialLogProbability(One(0), One(2), One(logit)).ToArray()[0], 8);
    }

    [Fact]
    public void Mixture_MatchesTheHandComputationAndItsWeights()
    {
        // Weights 1/4 and 3/4, component densities 0.2 and 0.6, in two rows with the components swapped.
        double low = Math.Log(1), high = Math.Log(3);
        var density = ForecastQuantiles<double>.MixtureLogDensity(
            Of(new[] { 2, 2 }, low, high, high, low), Of(new[] { 2, 2 }, Math.Log(0.2), Math.Log(0.6), Math.Log(0.6), Math.Log(0.2)));
        Assert.Equal(new[] { 2 }, density.Shape.ToArray());
        foreach (double value in density.ToArray()) Assert.Equal(Math.Log(0.25 * 0.2 + 0.75 * 0.6), value, 10);

        var random = new Random(11);
        const int draws = 20000;
        double second = Enumerable.Range(0, draws)
            .Sum(_ => ForecastQuantiles<double>.SampleMixture(new[] { low, high }, (component, source) => component, random)) / draws;
        Assert.InRange(second, 0.735, 0.765); // five standard errors around 3/4
    }

    [Fact]
    public void OfSamples_InterpolatesLinearlyAlongTheLastAxis()
    {
        var quantiles = ForecastQuantiles<double>.OfSamples(
            Of(new[] { 2, 5 }, 4, 0, 3, 1, 2, 10, 50, 30, 20, 40), new[] { 0.1, 0.5, 0.9 });
        Assert.Equal(new[] { 2, 3 }, quantiles.Shape.ToArray());
        var expected = new[] { 0.4, 2, 3.6, 14, 30, 46 };
        for (int i = 0; i < 6; i++) Assert.Equal(expected[i], quantiles.ToArray()[i], 10);
    }

    [Fact]
    public void TrainedLevels_AreSelectedOrInterpolated()
    {
        var head = Of(new[] { 1, 3 }, 1, 2, 6); // trained on 0.25, 0.5, 0.75
        var trained = new[] { 0.25, 0.5, 0.75 };
        Assert.Equal(new double[] { 6, 1 }, ForecastQuantiles<double>.SelectTrained(head, trained, new[] { 0.75, 0.25 }).ToArray());
        var error = Assert.Throws<ArgumentException>(() => ForecastQuantiles<double>.SelectTrained(head, trained, new[] { 0.6 }));
        Assert.Contains("0.6", error.Message, StringComparison.Ordinal);

        var between = ForecastQuantiles<double>.InterpolateTrained(head, new[] { 0.1, 0.25, 0.625, 0.95 }).ToArray();
        Assert.Equal(1, between[0], 10);
        Assert.Equal(1, between[1], 10);
        Assert.Equal(4, between[2], 10);
        Assert.Equal(6, between[3], 10);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void ValidateLevels_RejectsLevelsOutsideTheOpenInterval(double level)
        => Assert.Throws<ArgumentOutOfRangeException>(() => ForecastQuantiles<double>.ValidateLevels(new[] { 0.5, level }));
}
