using System;
using System.Threading;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class VARMAModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new VARMAModel<double>();

    // Fitted by exact maximum likelihood with stationarity enforced (as statsmodels VARMAX does), a VARMA model
    // reverts to its mean and cannot continue a trend. Reference_MatchesAStandardEstimator checks its forecasts.
    protected override bool CanCaptureTrend => false;

    public override string? Reference => "statsmodels.tsa.statespace.varmax.VARMAX(order=(1,1), trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new VARMAModel<double>(new VARMAModelOptions<double> { Lag = 1, MaLag = 1, OutputDimension = 2 });
    // A deterministic two-series VAR(1)-like path with pseudo-random shocks.
    private static (Matrix<double> X, Vector<double> Y) Series(int n)
    {
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        double a = 0.0, b = 0.0;
        for (int t = 0; t < n; t++)
        {
            double shockA = Math.Sin(12.9898 * (t + 1)) * 0.8;
            double shockB = Math.Cos(78.233 * (t + 1)) * 0.6;
            (a, b) = ((0.5 * a) + (0.1 * b) + shockA, (0.2 * a) + (0.3 * b) + shockB);
            x[t, 0] = a;
            x[t, 1] = b;
            y[t] = a;
        }

        return (x, y);
    }

    private static VARMAModel<double> NewModel()
        => new VARMAModel<double>(new VARMAModelOptions<double> { Lag = 1, MaLag = 1, OutputDimension = 2 });

    private static VarmaMaximumLikelihood.Fit ThreeSeriesMa(double[] firstRow, double[] secondRow, double[] thirdRow)
    {
        var covariance = new double[3, 3];
        for (int i = 0; i < 3; i++) covariance[i, i] = 1.0;
        return new VarmaMaximumLikelihood.Fit
        {
            Intercepts = new double[3],
            Ar = new[] { Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>() },
            Ma = new[] { firstRow, secondRow, thirdRow },
            Covariance = covariance,
        };
    }

    [Fact]
    [Trait("category", "unit")]
    public void Short_retrain_matches_a_fresh_fit()
    {
        // A short retrain skips the exact fit; it used to keep the previous fit's innovation covariance and so
        // predict through the exact filter with the new VAR coefficients and zero MA coefficients.
        var (longX, longY) = Series(200);
        var (shortX, shortY) = Series(8);
        var retrained = NewModel();
        retrained.Train(longX, longY);
        retrained.Train(shortX, shortY);
        var fresh = NewModel();
        fresh.Train(shortX, shortY);

        var expected = fresh.Predict(shortX);
        var actual = retrained.Predict(shortX);
        Assert.Equal(expected.Length, actual.Length);
        for (int t = 0; t < expected.Length; t++) Assert.Equal(expected[t], actual[t]);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Checkpoint_without_a_covariance_loads_the_same_into_fitted_and_fresh_models()
    {
        // The checkpoint of a short fit has no innovation covariance. A fitted model used to keep its own covariance
        // when loading it, and predict differently from a fresh model loading the same bytes.
        var (longX, longY) = Series(200);
        var (shortX, shortY) = Series(8);
        var source = NewModel();
        source.Train(shortX, shortY);
        byte[] checkpoint = source.Serialize();

        var fitted = NewModel();
        fitted.Train(longX, longY);
        fitted.Deserialize(checkpoint);
        var fresh = NewModel();
        fresh.Deserialize(checkpoint);

        var expected = fresh.Predict(shortX);
        var actual = fitted.Predict(shortX);
        for (int t = 0; t < expected.Length; t++) Assert.Equal(expected[t], actual[t]);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Exact_fit_returns_no_estimate_when_cancelled()
    {
        var (x, _) = Series(60);
        var rows = new double[x.Rows][];
        for (int t = 0; t < rows.Length; t++) rows[t] = new[] { x[t, 0], x[t, 1] };
        var start = new VarmaMaximumLikelihood.Fit
        {
            Intercepts = new double[2],
            Ar = new[] { new double[2], new double[2] },
            Ma = new[] { new double[2], new double[2] },
            Covariance = new double[,] { { 1.0, 0.0 }, { 0.0, 1.0 } },
        };

        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Null(VarmaMaximumLikelihood.Estimate(rows, 1, 1, new[] { start }, 50, 1e-8, cancelled.Token));
        Assert.NotNull(VarmaMaximumLikelihood.Estimate(rows, 1, 1, new[] { start }, 50, 1e-8, CancellationToken.None));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Exact_fit_budget_rejects_wide_models_before_the_optimizer()
    {
        // 100 series, p = q = 1: 25,150 parameters (a 4.7 GiB dense Hessian), so Hannan-Rissanen stands.
        Assert.Equal(25150L, VarmaMaximumLikelihood.ParameterCount(100, 1, 1));
        Assert.False(VarmaMaximumLikelihood.WithinExactBudget(100, 1, 1, 1000));
        Assert.True(VarmaMaximumLikelihood.WithinExactBudget(2, 1, 1, 200));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Exact_predictions_that_overflow_are_rejected()
    {
        // MA row (0, 2, -2): the companion is nilpotent, so the model is invertible. For the history row
        // (0, 1e308, 1e308) the filtered state adds opposite infinities; the result was returned with NaN.
        var fit = ThreeSeriesMa(new[] { 0.0, 2.0, -2.0 }, new double[3], new double[3]);
        Assert.Null(VarmaMaximumLikelihood.Predict(fit, new[] { new[] { 0.0, 1e308, 1e308 } }, 1));

        // The nearby finite row keeps its exact result: E[e_1 | y_1] = (I + M M')^-1 y_1 = (0, 1, 1), and the
        // forecast M E[e_1 | y_1] = (2 - 2, 0, 0) = 0.
        var predictions = VarmaMaximumLikelihood.Predict(fit, new[] { new[] { 0.0, 1.0, 1.0 } }, 1);
        Assert.NotNull(predictions);
        foreach (var row in predictions!)
        {
            foreach (double value in row) Assert.Equal(0.0, value, 1e-12);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Nilpotent_moving_average_is_invertible_at_any_scale()
    {
        // The MA companion -M_1 has 1e7 on its superdiagonal: nilpotent, so invertible, but its first square has
        // entries of 1e14, which an absolute cutoff of 1e12 rejected. With a zero history the predictions are the
        // mean, zero.
        foreach (double scale in new[] { 1.0, 1e7 })
        {
            var fit = ThreeSeriesMa(new[] { 0.0, -scale, 0.0 }, new[] { 0.0, 0.0, -scale }, new double[3]);
            var predictions = VarmaMaximumLikelihood.Predict(fit, new[] { new double[3] }, 1);
            Assert.NotNull(predictions);
            Assert.Equal(2, predictions!.Length);
            foreach (var row in predictions)
            {
                foreach (double value in row) Assert.Equal(0.0, value);
            }
        }
    }
}
