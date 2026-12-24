using System;
using System.Linq;
using AiDotNet.Distributions;
using AiDotNet.Evaluation.Enums;
using AiDotNet.Evaluation.Metrics.Probabilistic;
using AiDotNet.Evaluation.Statistics;
using AiDotNet.Interpretability.Explainers;
using AiDotNet.LinkFunctions;
using AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;
using AiDotNet.Scoring;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Evaluation;

/// <summary>
/// Classes that used rough approximations of the normal, t or gamma functions now agree with SciPy. The values come
/// from scripts/reference-fixtures/normal_functions.py.
/// </summary>
public class NormalFunctionReferenceTests
{
    [Fact]
    public void LogNormalAft_EarlyDecimalSurvivalRoundsToOneWithoutOverflow()
    {
        var model = new LogNormalAFT<decimal>();
        var x = new Matrix<decimal>(new decimal[,] { { -1 }, { -1 }, { 1 }, { 1 } });
        var times = new Vector<decimal>(new[] { 0.375m, 2.666666666666667m, 0.375m, 2.666666666666667m });
        model.FitSurvival(x, times, new Vector<int>(new[] { 1, 1, 1, 1 }));

        var early = new Vector<decimal>(new[] { 0.000000001m });
        Assert.Equal(1m, model.GetBaselineSurvival(early)[0]);
        Assert.Equal(1m, model.PredictSurvivalProbability(new Matrix<decimal>(1, 1), early)[0, 0]);
    }

    private static void AssertRelative(double expected, double actual) =>
        Assert.True(Math.Abs(expected - actual) <= 1e-12 * Math.Abs(expected), $"Expected {expected:R}, got {actual:R}.");

    private static double[] Series(int n, Func<double, double> value) =>
        Enumerable.Range(0, n).Select(i => value(i)).ToArray();

    [Theory]
    [InlineData(1e-9, -5.9978070150076865)]
    [InlineData(0.01, -2.3263478740408408)]
    [InlineData(0.3, -0.5244005127080409)]
    [InlineData(0.975, 1.959963984540054)]
    public void ProbitLink_IsTheNormalQuantile(double mean, double expected) =>
        AssertRelative(expected, new ProbitLink<double>().Link(mean));

    [Theory]
    [InlineData(-8.0, 6.22096057427174e-16)]
    [InlineData(-1.3, 0.09680048458561036)]
    [InlineData(0.4, 0.6554217416103242)]
    [InlineData(2.5, 0.9937903346742238)]
    public void ProbitLink_InvertsWithTheNormalDistribution(double eta, double expected) =>
        AssertRelative(expected, new ProbitLink<double>().InverseLink(eta));

    [Theory]
    [InlineData(12, 0.38309041407480393)]
    [InlineData(150, 0.007435324158956824)] // The normal distribution stood in for t above 100 degrees of freedom.
    public void PairedTTest_UsesStudentsDistribution(int n, double expected)
    {
        var result = new PairedTTest<double>().Test(
            Series(n, Math.Sin), Series(n, i => Math.Sin(i) + 0.2 * Math.Cos(3.0 * i) + 0.03));
        Assert.Equal(expected, result.PValue, 11);
    }

    /// <summary>The normal distribution with a population standard deviation gave 0.0008 here.</summary>
    [Fact]
    public void Tcav_ComparesTheScoresWithChanceByStudentsTest() =>
        AssertRelative(0.03994196807171891, TCAVExplainer<double>.PValueAgainstChance(new[] { 0.6, 0.7, 0.5, 0.8, 0.65 }));

    /// <summary>The quantile below one half came from the wrong branch: -2.0369 instead of -2.3263 at 0.01.</summary>
    [Theory]
    [InlineData(0.99, 38.368260629795796)] // 50 + 5 * norm.ppf(0.01)
    [InlineData(0.05, 58.224268134757361)] // 50 + 5 * norm.ppf(0.95)
    public void Boruta_UsesTheNormalQuantileOnBothSides(double alpha, double expected) =>
        AssertRelative(expected, Boruta<double>.BinomialThreshold(100, alpha));

    /// <summary>
    /// The normal distribution inside the interval was 0 instead of 0.5 at 0 and 0.038 instead of 0.025 at -1.96. SciPy's
    /// interval uses 200,000 resamples; the tolerance is 0.08 standard errors of the mean, about four times the noise of
    /// 20,000 resamples.
    /// </summary>
    [Fact]
    public void EnergyScore_BCaInterval_MatchesSciPy()
    {
        double[] errors = Series(40, i => Math.Exp(1.2 * Math.Sin(7.0 * i)));
        var result = new EnergyScoreMetric<double>().ComputeWithCI(
            errors, new double[40], ConfidenceIntervalMethod.BCaBootstrap, 0.95, 20000, 5);
        double tolerance = 0.08 * 0.16698825902603742;
        Assert.InRange(result.LowerBound, 1.1749795368583718 - tolerance, 1.1749795368583718 + tolerance);
        Assert.InRange(result.UpperBound, 1.8277893670735577 - tolerance, 1.8277893670735577 + tolerance);
    }

    [Fact]
    public void FriedmanTest_MatchesTheFDistribution()
    {
        var result = new FriedmanTest<double>().Test(new[]
        {
            Series(20, Math.Sin), Series(20, i => Math.Sin(i) + 0.4 * Math.Cos(3.0 * i)), Series(20, i => 0.3 + Math.Sin(2.0 * i)),
        });
        Assert.Equal(0.396674883265563, result.PValue, 9);
    }

    [Theory]
    [InlineData(-3.0, 2.4365747250863397)]
    [InlineData(0.7, 0.42156917007346395)]
    public void CrpsOfANormalForecast_HasItsClosedForm(double observation, double expected) =>
        AssertRelative(expected, new CRPSScore<double>().Score(new NormalDistribution<double>(0.0, 1.0), observation));
}
