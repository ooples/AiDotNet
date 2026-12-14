using System;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class StateSpaceModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new StateSpaceModel<double>();

    // EM's fixed point is the maximum of the likelihood, which the reference computes directly.
    public override string? Reference => "statsmodels MLEModel(x_t = a x_{t-1} + w, y_t - mean = h x_t + v, x_0 ~ N(0, 1))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new StateSpaceModel<double>(new StateSpaceModelOptions<double>
        {
            StateSize = 1,
            ObservationSize = 1,
            // The reference removes the training mean (the constant baseline) before the state-space fit.
            Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
            SeasonalPeriod = 0,
            // EM converges linearly; run it to the reference's stopping point instead of the default 1e-6.
            MaxIterations = 200000,
            Tolerance = 1e-10,
        });
    private static double[][] Rows(int n, double first, double second)
    {
        var rows = new double[n][];
        for (int t = 0; t < n; t++) rows[t] = new[] { first, second };
        return rows;
    }

    [Fact]
    [Trait("category", "unit")]
    public void Em_keeps_the_last_matrices_that_smooth_when_an_m_step_breaks_the_filter()
    {
        // One state, two all-zero observation columns: the first M-step gives H = 0 and R = 0, which the filter
        // cannot use. The fit must stay at the starting matrices with their own likelihood and states.
        const int n = 5;
        var fit = LinearGaussianStateSpaceEm.Estimate(
            Rows(n, 0.0, 0.0), new[] { 0.0 }, new double[,] { { 0.5 } }, new double[,] { { 1.0 }, { 1.0 } },
            new double[,] { { 1.0 } }, new double[,] { { 1.0, 0.0 }, { 0.0, 1.0 } }, 50, 1e-10);

        // Innovations are all zero; F_t = P_t h h' + I has determinant 1 + 2 P_t, with P_t = a^2 P_{t-1|t-1} + q
        // and P_{t|t} = P_t / (1 + 2 P_t).
        double expected = 0.0, filtered = 1.0;
        for (int t = 0; t < n; t++)
        {
            double predicted = (0.25 * filtered) + 1.0;
            expected -= 0.5 * ((2.0 * Math.Log(2.0 * Math.PI)) + Math.Log(1.0 + (2.0 * predicted)));
            filtered = predicted / (1.0 + (2.0 * predicted));
        }

        Assert.Equal(0.5, fit.A[0, 0]);
        Assert.Equal(1.0, fit.H[0, 0]);
        Assert.Equal(1.0, fit.H[1, 0]);
        Assert.Equal(1.0, fit.R[0, 0]);
        Assert.Equal(0.0, fit.R[0, 1]);
        Assert.Equal(1.0, fit.R[1, 1]);
        Assert.Equal(expected, fit.LogLikelihood, 1e-12);
        Assert.Equal(n, fit.Smoothed.Length);
        foreach (var state in fit.Smoothed) Assert.Equal(0.0, state[0]);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Em_fails_when_the_starting_matrices_cannot_be_filtered()
    {
        Assert.Throws<InvalidOperationException>(() => LinearGaussianStateSpaceEm.Estimate(
            Rows(4, 1.0, 2.0), new[] { 0.0 }, new double[,] { { 0.5 } }, new double[,] { { 0.0 }, { 0.0 } },
            new double[,] { { 1.0 } }, new double[,] { { 0.0, 0.0 }, { 0.0, 0.0 } }, 10, 1e-10));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Em_likelihood_is_finite_for_a_tiny_positive_definite_innovation_covariance()
    {
        // F = diag(1e-170, 1e-170): its determinant (1e-340) underflows to zero, which used to reject the covariance.
        // With H = 0 the innovation is y_t = (1e-85, -1e-85), so each row contributes
        // -0.5 (2 log 2 pi + 2 log 1e-170 + 2). The M-step then gives a singular R, so the fit stays at the start.
        const int n = 3;
        var fit = LinearGaussianStateSpaceEm.Estimate(
            Rows(n, 1e-85, -1e-85), new[] { 0.0 }, new double[,] { { 0.0 } }, new double[,] { { 0.0 }, { 0.0 } },
            new double[,] { { 1.0 } }, new double[,] { { 1e-170, 0.0 }, { 0.0, 1e-170 } }, 10, 1e-10);

        double expected = -n * (Math.Log(2.0 * Math.PI) + Math.Log(1e-170) + 1.0);
        Assert.Equal(expected, fit.LogLikelihood, 1e-9);

        var inverse = LinearGaussianStateSpaceEm.PositiveDefiniteInverse(
            new double[,] { { 1e-170, 0.0 }, { 0.0, 1e-170 } }, out double logDeterminant);
        Assert.NotNull(inverse);
        Assert.Equal(2.0 * Math.Log(1e-170), logDeterminant, 1e-10);
        Assert.Equal(1.0, inverse![0, 0] / 1e170, 1e-12);
        Assert.Equal(0.0, inverse[0, 1]);
        Assert.Null(LinearGaussianStateSpaceEm.PositiveDefiniteInverse(new double[,] { { 1.0, 1.0 }, { 1.0, 1.0 } }, out _));
    }
}
