using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// The spectral-residual saliency map (Ren et al. 2019, as Microsoft's msanomalydetector computes it) evaluated here
/// from its definition with a direct O(n^2) DFT: F = DFT(x), A = |F| (at most 1e-8: A = 1e-8, log A = 0, and the bin
/// is zeroed), L = log A, AL the trailing mean of L over the last min(k + 1, q) frequencies, S = |IDFT(F exp(L - AL) /
/// A)|. Tolerance 1e-12: a few transcendental functions and sums of ten terms of order 10.
/// </summary>
public class SpectralResidualDetectorExactAnswerTests
{
    private static double[] Saliency(double[] x, int q)
    {
        int n = x.Length;
        var re = new double[n];
        var im = new double[n];
        for (int k = 0; k < n; k++)
        {
            for (int t = 0; t < n; t++)
            {
                double angle = -2 * Math.PI * k * t / n;
                re[k] += x[t] * Math.Cos(angle);
                im[k] += x[t] * Math.Sin(angle);
            }
        }

        var a = new double[n];
        var l = new double[n];
        var tiny = new bool[n];
        for (int k = 0; k < n; k++)
        {
            a[k] = Math.Sqrt(re[k] * re[k] + im[k] * im[k]);
            tiny[k] = a[k] <= 1e-8;
            if (tiny[k]) a[k] = 1e-8;
            l[k] = tiny[k] ? 0 : Math.Log(a[k]);
        }

        q = Math.Min(q, n);
        var zr = new double[n];
        var zi = new double[n];
        for (int k = 0; k < n; k++)
        {
            int from = Math.Max(0, k - q + 1);
            double average = 0;
            for (int j = from; j <= k; j++) average += l[j];
            average /= k - from + 1;
            if (tiny[k]) continue;
            double factor = Math.Exp(l[k] - average) / a[k];
            zr[k] = re[k] * factor;
            zi[k] = im[k] * factor;
        }

        var s = new double[n];
        for (int t = 0; t < n; t++)
        {
            double wr = 0, wi = 0;
            for (int k = 0; k < n; k++)
            {
                double angle = 2 * Math.PI * k * t / n;
                wr += zr[k] * Math.Cos(angle) - zi[k] * Math.Sin(angle);
                wi += zr[k] * Math.Sin(angle) + zi[k] * Math.Cos(angle);
            }

            s[t] = Math.Sqrt(wr * wr + wi * wi) / n;
        }

        return s;
    }

    private static double[] Scores(double[] x, int window)
    {
        var detector = new SpectralResidualDetector<double>(windowSize: window);
        var m = new Matrix<double>(x.Length, 1);
        for (int i = 0; i < x.Length; i++) m[i, 0] = x[i];
        detector.Fit(m);
        return detector.ScoreAnomalies(m).ToArray();
    }

    [Theory]
    [InlineData(new[] { 1.0, 2.0, 10.0, 2.0, 1.0 }, 3)]
    [InlineData(new[] { 3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0 }, 3)]
    [InlineData(new[] { 0.5, -1.5, 2.0, 7.0, -0.25, 1.0, 1.0 }, 2)]
    public void Saliency_MatchesTheDefinitionEvaluatedWithADirectDft(double[] series, int window)
    {
        double[] expected = Saliency(series, window);
        double[] actual = Scores(series, window);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-12, $"saliency[{i}] = {actual[i]:R}, expected {expected[i]:R}");
    }

    [Fact]
    public void ConstantSeries_HasZeroSaliencyBesideTheMean()
    {
        // A constant c: F_0 = n c, every other bin 0 (zeroed). With q = 1 the residual at bin 0 is 0, so the spectrum
        // becomes F_0 / |F_0| = 1 at bin 0 and the inverse transform is 1 / n at every time.
        double[] actual = Scores(new[] { 4.0, 4.0, 4.0, 4.0, 4.0, 4.0 }, 1);
        Assert.Equal(6, actual.Length);
        foreach (double s in actual) Assert.True(Math.Abs(s - 1.0 / 6) <= 1e-12, $"saliency {s:R}, expected 1/6");
    }
}
