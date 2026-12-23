using System;
using System.Linq;
using AiDotNet.Distributions;
using AiDotNet.Evaluation.Statistics;
using AiDotNet.LinkFunctions;
using AiDotNet.Scoring;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Evaluation;

/// <summary>
/// Classes that used rough approximations of the normal, t or gamma functions now agree with SciPy. The values come
/// from scripts/reference-fixtures/normal_functions.py.
/// </summary>
public class NormalFunctionReferenceTests
{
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
