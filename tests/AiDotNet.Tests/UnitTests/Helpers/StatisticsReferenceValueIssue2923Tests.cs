using AiDotNet.Distributions;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Issue #2923: statistics helpers and distribution quantiles checked against SciPy reference values.
/// </summary>
public class StatisticsReferenceValueIssue2923Tests
{
    private static readonly double[] GroupA = { 2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 6.1, 3.9 };
    private static readonly double[] GroupB = { 4.5, 5.1, 6.3, 5.9, 7.2, 4.8, 6.6, 5.5, 8.9, 6.0, 7.7, 5.2, 9.4 };

    private static void AssertRelative(double expected, double actual, double tolerance)
    {
        Assert.True(Math.Abs(actual - expected) <= tolerance * Math.Abs(expected),
            $"expected {expected:R}, got {actual:R} (relative tolerance {tolerance})");
    }

    [Fact]
    public void WeibullFit_OfValuesWithoutSpread_IsThatValue()
    {
        var constant = new Vector<double>(new[] { 2.0, 2.0, 2.0 });
        Assert.Equal((double.PositiveInfinity, 2.0), StatisticsHelper<double>.EstimateWeibullParameters(constant));
        Assert.Equal((2.0, 2.0), StatisticsHelper<double>.CalculateWeibullCredibleIntervals(constant, 0.025, 0.975));
        Assert.Equal((2.0, 2.0), StatisticsHelper<double>.CalculateWeibullConfidenceIntervals(constant, 0.95));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(-10.0)]
    public void WeibullFit_OfValuesNoWeibullHas_IsNaN(double value)
    {
        var invalid = new Vector<double>(new[] { 1.0, 2.0, value });
        Assert.Equal((double.NaN, double.NaN), StatisticsHelper<double>.EstimateWeibullParameters(invalid));
        Assert.Equal((double.NaN, double.NaN), StatisticsHelper<double>.CalculateWeibullCredibleIntervals(invalid, 0.025, 0.975));
        Assert.Equal((double.NaN, double.NaN), StatisticsHelper<double>.CalculateWeibullConfidenceIntervals(invalid, 0.95));
    }

    [Fact]
    public void WeibullFit_InATypeWithoutNaNOrInfinity_DoesNotThrow()
    {
        var constant = new Vector<decimal>(new[] { 0.1m, 0.1m, 0.1m });
        Assert.Equal((decimal.MaxValue, 0.1m), StatisticsHelper<decimal>.EstimateWeibullParameters(constant));
        Assert.Equal((0.1m, 0.1m), StatisticsHelper<decimal>.CalculateWeibullCredibleIntervals(constant, 0.025m, 0.975m));
        Assert.Equal((0.1m, 0.1m), StatisticsHelper<decimal>.CalculateWeibullConfidenceIntervals(constant, 0.95m));

        var invalid = new Vector<decimal>(new[] { 1m, 2m, -10m });
        Assert.Equal((0m, 0m), StatisticsHelper<decimal>.EstimateWeibullParameters(invalid));
        Assert.Equal((0m, 0m), StatisticsHelper<decimal>.CalculateWeibullCredibleIntervals(invalid, 0.025m, 0.975m));
        Assert.Equal((0m, 0m), StatisticsHelper<decimal>.CalculateWeibullConfidenceIntervals(invalid, 0.95m));
    }

    [Fact]
    public void Skewness_IsAdjustedFisherPearson()
    {
        var s = new[] { 2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 6.1, 3.9, 12.0, 0.5 };
        double mean = s.Average();
        double sd = Math.Sqrt(s.Sum(x => (x - mean) * (x - mean)) / (s.Length - 1));
        var (skew, _) = StatisticsHelper<double>.CalculateSkewnessAndKurtosis(new Vector<double>(s), mean, sd, s.Length);
        AssertRelative(1.770897105153133, skew, 1e-12); // scipy.stats.skew(s, bias=False)
    }

    [Fact]
    public void TTest_IsStudentPooledTest()
    {
        var r = StatisticsHelper<double>.TTest(new Vector<double>(GroupA), new Vector<double>(GroupB));
        AssertRelative(-4.109371784342917, r.TStatistic, 1e-12); // scipy ttest_ind(equal_var=True)
        AssertRelative(0.00054475264884947, r.PValue, 1e-9);
        Assert.Equal(20, r.DegreesOfFreedom);
    }

    [Fact]
    public void FTest_PValueIsTwoSided()
    {
        var r = StatisticsHelper<double>.FTest(new Vector<double>(GroupA), new Vector<double>(GroupB));
        AssertRelative(0.8990366608901872, r.PValue, 1e-9); // 2 * min(F.cdf, F.sf)
    }

    [Fact]
    public void MannWhitney_AppliesTieAndContinuityCorrections()
    {
        var x = new double[] { 1, 2, 2, 3, 3, 3, 4, 5, 5, 7 };
        var y = new double[] { 3, 3, 4, 5, 5, 6, 6, 6, 8, 9, 9 };
        var r = StatisticsHelper<double>.MannWhitneyUTest(new Vector<double>(x), new Vector<double>(y));
        AssertRelative(0.018661784986012855, r.PValue, 1e-9); // scipy mannwhitneyu(method='asymptotic')
    }

    [Fact]
    public void KendallTau_IsTauB()
    {
        var x = new double[] { 1, 2, 2, 3, 5, 4, 4 };
        var y = new double[] { 2, 1, 3, 3, 6, 5, 5 };
        AssertRelative(0.8421052631578946,
            StatisticsHelper<double>.CalculateKendallTau(new Vector<double>(x), new Vector<double>(y)), 1e-12);

        var tied = new double[] { 1, 1, 2, 2, 3 };
        Assert.Equal(1.0, StatisticsHelper<double>.CalculateKendallTau(new Vector<double>(tied), new Vector<double>(tied)), 12);
    }

    [Fact]
    public void StudentPdf_DividesByScale()
    {
        AssertRelative(0.1349410411658897, StatisticsHelper<double>.CalculateStudentPDF(1.5, 0, 2, 4), 1e-9);
    }

    [Theory]
    [InlineData(1, 0.975, 12.706204736174694)]
    [InlineData(2, 0.995, 9.924843200918287)]
    [InlineData(3, 0.995, 5.840909309733355)]
    [InlineData(5, 0.975, 2.5705818356363146)]
    [InlineData(10, 0.975, 2.2281388519862744)]
    [InlineData(30, 1e-6, -5.871117120418882)]
    [InlineData(4, 0.3, -0.5686490630497053)]
    public void InverseStudentT_MatchesScipy(int df, double p, double expected)
    {
        AssertRelative(expected, StatisticsHelper<double>.CalculateInverseStudentTCDF(df, p), 1e-10);
    }

    [Fact]
    public void TValue_UsesExactQuantile()
    {
        AssertRelative(2.2281388519862744, StatisticsHelper<double>.CalculateTValue(10, 0.95), 1e-10);
    }

    [Theory]
    [InlineData(0.975, 1.959963984540054)]
    [InlineData(0.3, -0.5244005127080409)]
    [InlineData(1e-6, -4.753424308822899)]
    public void InverseNormal_IsFullPrecision(double p, double expected)
    {
        AssertRelative(expected, StatisticsHelper<double>.CalculateInverseNormalCDF(p), 1e-12);
    }

    [Fact]
    public void NormalDistribution_QuantileAndTail_MatchScipy()
    {
        var normal = new NormalDistribution<double>(1, 4); // variance 4
        AssertRelative(1.0 + 2.0 * 1.959963984540054, normal.InverseCdf(0.975), 1e-12); // scipy norm(1, 2).ppf
        var standard = new NormalDistribution<double>(0, 1);
        AssertRelative(2.866515718791933e-07, standard.Cdf(-5), 1e-10);
    }

    [Theory]
    [InlineData(0.5, 1.0, 1e-6, 7.853981633978593e-13)]
    [InlineData(2.5, 1.5, 1e-10, 0.00010778523820832321)]
    [InlineData(3.0, 2.0, 0.999, 5.614436121206331)]
    public void GammaInverseCdf_ConvergesInRelativeTerms(double shape, double rate, double p, double expected)
    {
        AssertRelative(expected, new GammaDistribution<double>(shape, rate).InverseCdf(p), 1e-8);
    }

    [Theory]
    [InlineData(0.5, 3.0, 1e-6, 2.844444444445522e-13)]
    [InlineData(4.0, 2.0, 1e-10, 0.0021156382806760024)]
    [InlineData(2.0, 5.0, 0.9999, 0.8870314439320781)]
    public void BetaInverseCdf_ConvergesInRelativeTerms(double a, double b, double p, double expected)
    {
        AssertRelative(expected, new BetaDistribution<double>(a, b).InverseCdf(p), 1e-8);
    }
}
