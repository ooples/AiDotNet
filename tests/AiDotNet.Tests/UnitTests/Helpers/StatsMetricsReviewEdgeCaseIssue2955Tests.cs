using AiDotNet.Distributions;
using AiDotNet.Evaluation.Metrics.Classification;
using AiDotNet.Helpers;
using AiDotNet.Kernels;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.WaveletFunctions;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Edge cases raised in review of the statistics/metrics reference-value fixes (issues #2920-#2931): far tails,
/// extreme shapes, bootstrap confidence intervals and input validation. References from SciPy and mpmath.
/// </summary>
public class StatsMetricsReviewEdgeCaseIssue2955Tests
{
    private static void AssertRelative(double expected, double actual, double tolerance)
    {
        Assert.True(Math.Abs(actual - expected) <= tolerance * Math.Abs(expected),
            $"expected {expected:R}, got {actual:R} (relative tolerance {tolerance})");
    }

    private static readonly double[] Probabilities =
    {
        0.7, 0.2, 0.1, 0.3, 0.3, 0.4, 0.2, 0.2, 0.6, 0.1, 0.5, 0.4, 0.3, 0.4, 0.3, 0.4, 0.4, 0.2
    };

    private static readonly double[] LabelsOutsideRange = { 3, 5, 7, 7, 5, 3 };

    [Fact]
    public void InverseStudentT_CauchyTail_KeepsTheProbability()
    {
        AssertRelative(-3.183098861837907e19, StatisticsHelper<double>.CalculateInverseStudentTCDF(1, 1e-20), 1e-12);
    }

    [Fact]
    public void GammaInverseCdf_TinyRate_AppliesRateBeforeUnderflow()
    {
        AssertRelative(5.6607381470618812e-301, new GammaDistribution<double>(0.01, 1e-100).InverseCdf(1e-4), 1e-9);
    }

    [Fact]
    public void GammaCdf_HugeShape_ConvergesAtTheBranchBoundary()
    {
        AssertRelative(0.500005319230405, new GammaDistribution<double>(1e10, 1.0).Cdf(1e10 + 1), 1e-8); // scipy gammainc
    }

    [Fact]
    public void BetaCdfAndMedian_HugeSecondShape_KeepNormalizationAndComplement()
    {
        var beta = new BetaDistribution<double>(1.0, 18014398509481984.0);
        AssertRelative(0.63212055882855769, beta.Cdf(Math.Pow(2, -54)), 1e-10);
        AssertRelative(3.8477397965583099e-17, beta.InverseCdf(0.5), 1e-9);
    }

    [Fact]
    public void DistributionInverseCdf_NaN_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new BetaDistribution<double>(2, 3).InverseCdf(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GammaDistribution<double>(2, 3).InverseCdf(double.NaN));
        Assert.True(double.IsNaN(new BetaDistribution<double>(2, 3).Cdf(double.NaN)));
    }

    [Fact]
    public void StudentPdf_NonpositiveScale_IsZero()
    {
        Assert.Equal(0.0, StatisticsHelper<double>.CalculateStudentPDF(0, 0, -2, 4));
    }

    [Fact]
    public void Matern_SmallNu_TinyDistance_IsNotTheZeroDistanceLimit()
    {
        var origin = new Vector<double>(new[] { 0.0 });
        double k = new MaternKernel<double>(0.01, 100.0, 1.0).Calculate(origin, new Vector<double>(new[] { 7.0710678e-9 }));
        AssertRelative(0.39883542664373274, k, 1e-9);
    }

    [Fact]
    public void Matern_LargeNu_StaysFiniteNearAndFar()
    {
        // nu = 100 with unit length scale: z = sqrt(200) r.
        var origin = new Vector<double>(new[] { 0.0 });
        var kernel = new MaternKernel<double>(100.0, 1.0, 1.0);
        double near = kernel.Calculate(origin, new Vector<double>(new[] { 0.001 / Math.Sqrt(200.0) }));
        double far = kernel.Calculate(origin, new Vector<double>(new[] { 746.0 / Math.Sqrt(200.0) }));
        AssertRelative(0.99999999747474748, near, 1e-12);
        AssertRelative(1.214502722663145e-221, far, 1e-8);
    }

    [Fact]
    public void MulticlassConfidenceIntervals_KeepTheLabelMappingAcrossDraws()
    {
        var auc = new AUCROCMetric<double>().ComputeWithCI(Probabilities, LabelsOutsideRange, 3, bootstrapSamples: 200, randomSeed: 7);
        Assert.Equal(0.8333333333333334, auc.Value, 10);
        var loss = new LogLossMetric<double>().ComputeWithCI(Probabilities, LabelsOutsideRange, 3, bootstrapSamples: 200, randomSeed: 7);
        Assert.Equal(0.8034, loss.Value, 4);
        var brier = new BrierScoreMetric<double>().ComputeWithCI(Probabilities, LabelsOutsideRange, 3, bootstrapSamples: 200, randomSeed: 7);
        Assert.Equal(new BrierScoreMetric<double>().Compute(Probabilities, new double[] { 0, 1, 2, 2, 1, 0 }, 3), brier.Value, 12);
    }

    [Fact]
    public void Mcc_ExplicitPositiveLabel_BootstrapDrawsMissingItDoNotThrow()
    {
        double[] labels = { 0, 1, 2, 0, 1, 2 };
        var result = new MatthewsCorrelationCoefficientMetric<double>(1.0)
            .ComputeWithCI(labels, labels, bootstrapSamples: 200, randomSeed: 3);
        Assert.Equal(1.0, result.Value, 12);
    }

    [Fact]
    public void Coiflet_Reconstruct_RejectsUnequalBands()
    {
        var c = new CoifletWavelet<double>(1);
        Assert.Throws<ArgumentException>(() =>
            c.Reconstruct(new Vector<double>(new[] { 1.0, 2.0 }), new Vector<double>(new[] { 3.0 })));
    }
}
