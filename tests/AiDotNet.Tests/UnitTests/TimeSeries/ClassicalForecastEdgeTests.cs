using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

public class ClassicalForecastEdgeTests
{
    [Theory]
    [InlineData(1e-18)]
    [InlineData(-1e-18)]
    [InlineData(0.0)]
    public void BoxCoxApproachesTheLogarithm(double lambda)
    {
        double value = BoxCoxTransform.Forward(2.0, lambda);
        Assert.Equal(Math.Log(2.0), value, 12);
        Assert.Equal(2.0, BoxCoxTransform.Inverse(value, lambda), 12);
    }

    [Fact]
    public void BoxCoxRoundTripsANonzeroPower()
    {
        Assert.Equal(2.0, BoxCoxTransform.Inverse(BoxCoxTransform.Forward(2.0, 0.3), 0.3), 12);
    }

    [Fact]
    public void ProphetCopyPreservesTheInputWidthAndOrderChoice()
    {
        var original = new ProphetOptions<double, double[], double> { NumFeatures = 3, YearlyFourierOrder = 10 };
        var copy = new ProphetOptions<double, double[], double>(original);
        Assert.Equal(3, copy.NumFeatures);
        Assert.Equal(10, copy.YearlyFourierOrder);
    }

    [Fact]
    public void SeasonalDifferenceCanEstimateVarianceWithOneEntirePhaseMissing()
    {
        const double gap = double.NaN;
        double[] series = { gap, 1, gap, 4, gap, 2, gap, 8, gap, 5, gap, 9 };
        var form = new SarimaxForm(0, 0, 0, 0, 1, 0, 2);
        var fit = SarimaxEstimation.Fit(form, series, Array.Empty<double[]>(), Array.Empty<int>(), 10, 1e-8);
        // The five observed innovations are 3, -2, 6, -3, 4.
        Assert.Equal(74.0 / 5.0, fit.Variance, 10);
        Assert.True(fit.LogLikelihood < 0 && !double.IsInfinity(fit.LogLikelihood));
    }

    [Fact]
    public void RandomWalkAcrossAGapUsesTheElapsedInnovationVariance()
    {
        var form = new SarimaxForm(0, 1, 0, 0, 0, 0, 0);
        var likelihood = new SarimaxLikelihood(form, new[] { 1.0, double.NaN, 5.0, 6.0 },
            Array.Empty<double[]>(), Array.Empty<int>());
        var point = likelihood.Evaluate(new[] { 0.0 }, Array.Empty<double>());
        Assert.Equal(2, likelihood.Observed);
        Assert.Equal((16.0 / 2 + 1) / 2, point.Variance, 10);
        Assert.Equal(-Math.Log(2 * Math.PI * 4.5) - 1 - Math.Log(2) / 2, point.LogLikelihood, 10);
    }

    [Fact]
    public void ProphetHonoursAnExplicitYearlyOrderAndRejectsAnUnresolvableRequest()
    {
        var settings = new ProphetSettings { Yearly = true, YearlyOrder = 10 };
        double[] values = Enumerable.Range(1, 36).Select(i => (double)i).ToArray();
        double[][] months = { values.Select(i => i * 28).ToArray() };
        Assert.Equal(20, ProphetDesign.Learn(settings, months, values).Design.FeatureCount);
        settings.YearlyOrder = null;
        Assert.Equal(12, ProphetDesign.Learn(settings, months, values).Design.FeatureCount);
        double[][] years = { values.Select(i => i * 365).ToArray() };
        Assert.Throws<ArgumentException>(() => ProphetDesign.Learn(settings, years, values));
    }

    [Fact]
    public void ProphetReportsTheOriginalRowAfterFilteringAndSorting()
    {
        var settings = new ProphetSettings { Regressors = new[] { new ProphetRegressor() } };
        double[][] input = { new[] { 0.0, 3.0, 2.0, 1.0 }, new[] { 1.0, 2.0, 3.0, double.NaN } };
        double[] values = { double.NaN, 1, 2, 3 };
        var error = Assert.Throws<ArgumentException>(() => ProphetDesign.Learn(settings, input, values));
        Assert.Contains("row 3", error.Message);
    }

    [Fact]
    public void DampedMultiplicativeSimulationKeepsFiniteBoundsUnderLargeShocks()
    {
        var form = new HoltWintersForm(TrendComponent.Multiplicative, true, 0, true);
        var state = new HoltWintersPoint { Alpha = 0.9, Beta = 0.8, Level = 1, Trend = 1, Phi = 0.9 };
        var bounds = HoltWintersEstimation.SimulateIntervals(form, state, 10, 6, 10, 0.95, 42);
        Assert.All(bounds.Lower.Concat(bounds.Upper), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }
}
