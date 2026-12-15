using AiDotNet.Interpolation;
using AiDotNet.Kernels;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.WaveletFunctions;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Issue #2924: Matern kernel (scikit-learn), Daubechies and Coiflet wavelets (PyWavelets) and the not-a-knot
/// spline (SciPy) checked against reference values.
/// </summary>
public class KernelWaveletInterpolationReferenceValueIssue2924Tests
{
    [Theory]
    [InlineData(0.8, 0.26445084734928614)]
    [InlineData(3.5, 0.321675942292939)]
    public void Matern_GeneralNu_MatchesScikitLearn(double nu, double expected)
    {
        var a = new Vector<double>(new[] { 0.3, -1.2, 2.0 });
        var b = new Vector<double>(new[] { 1.1, 0.4, 1.5 });
        double k = new MaternKernel<double>(nu, 1.3, 1.0).Calculate(a, b);
        Assert.True(Math.Abs(k - expected) <= 1e-10 * expected, $"nu={nu}: {k:R} vs {expected:R}");
    }

    [Fact]
    public void Matern_GeneralNu_NearAndFar()
    {
        var origin = new Vector<double>(new[] { 0.0 });
        double near = new MaternKernel<double>(0.3, 1.0, 1.0).Calculate(origin, new Vector<double>(new[] { 0.01 }));
        double far = new MaternKernel<double>(7.3, 1.0, 1.0).Calculate(origin, new Vector<double>(new[] { 5.0 }));
        Assert.True(Math.Abs(near - 0.9483672670149466) <= 1e-10, $"{near:R}");
        Assert.True(Math.Abs(far - 0.00012406655166954884) <= 1e-10 * 0.00012406655166954884, $"{far:R}");
    }

    [Fact]
    public void Daubechies_OrderSelectsTheFilter()
    {
        var expected = new[]
        {
            0.2303778133088965, 0.71484657055291565, 0.63088076792985891, -0.027983769416859854,
            -0.18703481171909308, 0.030841381835560764, 0.0328830116668852, -0.010597401785069032
        }; // pywt.Wavelet('db4').rec_lo
        var h = new DaubechiesWavelet<double>(8).GetScalingCoefficients();
        Assert.Equal(expected.Length, h.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], h[i], 14);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => new DaubechiesWavelet<double>(5));
    }

    [Theory]
    [InlineData(6)]
    [InlineData(8)]
    [InlineData(20)]
    public void Daubechies_HigherOrders_ReconstructPerfectly(int order)
    {
        var x = Signal(32);
        var w = new DaubechiesWavelet<double>(order);
        var (a, d) = w.Decompose(x);
        var r = w.Reconstruct(a, d);
        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(x[i], r[i], 10);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Coiflet_DecomposeReconstruct_IsPerfect(int order)
    {
        var x = Signal(16);
        var c = new CoifletWavelet<double>(order);
        var (a, d) = c.Decompose(x);
        var r = c.Reconstruct(a, d);
        Assert.Equal(x.Length, r.Length);
        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(x[i], r[i], 10);
        }
    }

    [Fact]
    public void NotAKnotSpline_MatchesScipy()
    {
        var x = new Vector<double>(new[] { 0.0, 1.0, 2.5, 3.0, 4.5, 6.0, 7.0 });
        var y = new Vector<double>(new[] { 1.0, 2.2, 1.7, 3.5, 2.0, 2.5, 0.5 });
        var s = new NotAKnotSplineInterpolation<double>(x, y);
        double[] at = { 0.4, 1.8, 5.2, 6.6 };
        double[] expected = { 2.2074942397137747, 1.1162115205724512, 1.9688704114490159, 1.9175647942754928 };
        for (int i = 0; i < at.Length; i++)
        {
            Assert.Equal(expected[i], s.Interpolate(at[i]), 10); // scipy CubicSpline(bc_type='not-a-knot')
        }
    }

    private static Vector<double> Signal(int n)
    {
        var values = new double[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = Math.Sin(0.7 * i) + 0.05 * i * i - (i == 5 ? 2 : 0);
        }

        return new Vector<double>(values);
    }
}
