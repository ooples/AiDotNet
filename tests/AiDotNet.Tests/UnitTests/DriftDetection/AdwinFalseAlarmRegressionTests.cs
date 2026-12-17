using System;
using AiDotNet.DriftDetection;
using AiDotNet.Interfaces;
using AiDotNet.OnlineLearning;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.DriftDetection;

/// <summary>
/// Regression tests for issue #2932: both ADWIN implementations raised drift on almost every stationary stream
/// (cut threshold about 2.5x too small, single-sample sub-windows, broken running variance). With the
/// variance-aware Bifet &amp; Gavaldà bound used by MOA and river (delta = 0.002) a stationary stream must not
/// alarm, while a real change must still be detected shortly after it happens.
/// </summary>
public class AdwinFalseAlarmRegressionTests
{
    private const int StreamLength = 5000;

    private static double Bernoulli(Random rng, double p) => rng.NextDouble() < p ? 1.0 : 0.0;

    private static double Gaussian(Random rng, double mean)
    {
        double u1 = 1.0 - rng.NextDouble();
        double u2 = rng.NextDouble();
        return mean + Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private static (int AdwinDrifts, int DetectorDrifts) CountDrifts(Func<Random, int, double> sample, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var adwin = new ADWIN<double>();
        var detector = new ADWINDriftDetector<double>();
        int a = 0, b = 0;
        for (int i = 0; i < StreamLength; i++)
        {
            double x = sample(rng, i);
            if (adwin.AddObservation(x)) a++;
            if (detector.Update(x) == DriftStatus.Drift) b++;
        }

        return (a, b);
    }

    [Fact]
    public void StationaryBernoulliStreams_RaiseNoDrift()
    {
        for (int seed = 0; seed < 10; seed++)
        {
            var (a, b) = CountDrifts((rng, _) => Bernoulli(rng, 0.1), seed);
            Assert.True(a == 0, $"ADWIN raised {a} drifts on stationary Bernoulli(0.1), seed {seed}.");
            Assert.True(b == 0, $"ADWINDriftDetector raised {b} drifts on stationary Bernoulli(0.1), seed {seed}.");
        }
    }

    [Fact]
    public void StationaryGaussianStreams_RaiseNoDrift()
    {
        for (int seed = 0; seed < 10; seed++)
        {
            var (a, b) = CountDrifts((rng, _) => Gaussian(rng, 0.0), seed);
            Assert.True(a == 0, $"ADWIN raised {a} drifts on stationary N(0,1), seed {seed}.");
            Assert.True(b == 0, $"ADWINDriftDetector raised {b} drifts on stationary N(0,1), seed {seed}.");
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void ErrorRateChange_IsDetectedAfterTheChangeOnly(int seed)
    {
        // p = 0.1 -> 0.4 at sample 1000 (river's ADWIN fires once, at sample 1055, on the issue's stream).
        var rng = RandomHelper.CreateSeededRandom(seed);
        var adwin = new ADWIN<double>();
        var detector = new ADWINDriftDetector<double>();
        int firstA = -1, firstB = -1;
        for (int i = 0; i < 2000; i++)
        {
            double x = Bernoulli(rng, i < 1000 ? 0.1 : 0.4);
            if (adwin.AddObservation(x) && firstA < 0) firstA = i;
            if (detector.Update(x) == DriftStatus.Drift && firstB < 0) firstB = i;
        }

        Assert.InRange(firstA, 1000, 1300);
        Assert.InRange(firstB, 1000, 1300);
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(-1.0)]
    public void GaussianMeanShift_IsDetectedAfterTheChangeOnly(double shift)
    {
        var rng = RandomHelper.CreateSeededRandom(11);
        var adwin = new ADWIN<double>();
        var detector = new ADWINDriftDetector<double>();
        int firstA = -1, firstB = -1;
        for (int i = 0; i < 2000; i++)
        {
            double x = Gaussian(rng, i < 1000 ? 0.0 : shift);
            if (adwin.AddObservation(x) && firstA < 0) firstA = i;
            if (detector.Update(x) == DriftStatus.Drift && firstB < 0) firstB = i;
        }

        Assert.InRange(firstA, 1000, 1200);
        Assert.InRange(firstB, 1000, 1200);
    }

    [Fact]
    public void Detector_WindowVariance_MatchesTheWindowSampleVariance()
    {
        // The old running variance (x - newMean)^2 was not a valid sum of squares.
        var detector = new ADWINDriftDetector<double>();
        double[] values = { 1, 4, 2, 8, 5, 7 };
        foreach (var v in values) detector.Update(v);

        double mean = 0;
        foreach (var v in values) mean += v;
        mean /= values.Length;
        double ss = 0;
        foreach (var v in values) ss += (v - mean) * (v - mean);

        Assert.Equal(mean, detector.GetWindowMean(), 12);
        Assert.Equal(ss / (values.Length - 1), detector.GetWindowVariance(), 12);
    }

    [Fact]
    public void Detector_VarianceAfterACut_IsRebuiltFromTheRetainedData()
    {
        // 128 zeros, then 1e9 -/+ 1 alternating: the cut drops the zeros, and downdating M2 by subtraction leaves a
        // large rounding remainder. The retained window's sample variance must stay close to the exact value.
        var detector = new ADWINDriftDetector<double>();
        var stream = new System.Collections.Generic.List<double>();
        for (int i = 0; i < 128; i++) stream.Add(0.0);
        for (int i = 0; i < 32; i++) stream.Add(i % 2 == 0 ? 1e9 - 1 : 1e9 + 1);

        bool drift = false;
        foreach (var x in stream) drift |= detector.Update(x) == DriftStatus.Drift;
        Assert.True(drift);

        // The window is the most recent GetWindowSize() observations; compare with a two-pass sample variance.
        int width = (int)detector.GetWindowSize();
        Assert.InRange(width, 2, 128);
        var window = stream.GetRange(stream.Count - width, width);
        double mean = 0;
        foreach (var v in window) mean += v;
        mean /= width;
        double ss = 0;
        foreach (var v in window) ss += (v - mean) * (v - mean);
        double expected = ss / (width - 1);

        Assert.Equal(expected, detector.GetWindowVariance(), Math.Max(1e-3, 1e-9 * expected));
    }

    [Fact]
    public void Detector_AcceptsOneBucketPerLevel()
    {
        var detector = new ADWINDriftDetector<double>(maxBucketsPerLevel: 1);
        for (int i = 0; i < 4; i++) Assert.Equal(DriftStatus.NoDrift, detector.Update(0.0));
        Assert.Equal(4, detector.GetWindowSize());
        Assert.Throws<ArgumentOutOfRangeException>(() => new ADWIN<double>(maxBuckets: 1));
    }

    [Fact]
    public void Detector_SampleCountAndChangePoint_AreOneBased()
    {
        var detector = new ADWINDriftDetector<double>();
        long changePoint = -1;
        for (int i = 0; i < 400; i++)
        {
            if (detector.Update(i < 200 ? 0.0 : 5.0) == DriftStatus.Drift && changePoint < 0)
            {
                changePoint = detector.GetChangePoint();
                Assert.Equal(i + 1, changePoint);
            }
        }

        Assert.True(changePoint > 200);
        Assert.Equal(400.0, detector.GetStatistics()["SampleCount"]);
    }
}
